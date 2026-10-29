"""Static-KV decoding of the latent predictor, with each one-latent step
replayed from a CUDA graph.

A free rollout feeds one latent per step through ``LatentModel.predict``
with growing key/value caches. Eagerly, each step concatenates every
layer's cache (a copy of the whole cache per step) and launches some sixty
small kernels, so the rollout is bound by the host's launch rate rather
than by the device. ``StaticDecoder`` keeps the caches in fixed buffers
(``length`` key columns: the model's window, or more when a left-padded
batch needs more columns than that, see ``static_decoder``) and

- runs a multi-latent chunk (the prompt's tail after the thinking slots)
  eagerly into the buffers;
- runs a one-latent step that writes column ``n`` as one replay of the
  graph captured for column ``n``: it writes the new key and value at
  column ``n``, marks the column valid, and attends to columns ``0..n``.

Either way the attention reads exactly the keys written so far under the
caller's validity mask, a view of the buffers with the dict caches' shape
and values, so every kernel is the eager one at the eager shapes and
values and the result is the eager result (``tests/test_latent_jepa_decode.py``
holds it to a tolerance; the in-run measurement is bitwise). A graph per
column costs one capture per column the run reaches; the graphs share one
memory pool, and are replayed one at a time.

A graph reads the model's parameters by address: the graphs are kept per
(model, rows, length) and, checked at each ``load`` (once per rollout),
dropped when any parameter or buffer has moved (an optimizer that replaces
rather than updates a tensor). In-place updates (every optimizer step,
``load_state_dict``) are read by the next replay.
"""

from __future__ import annotations

import weakref

import torch
from torch import Tensor

# The rollout's execution contract: recorded with the run, so a change of
# decode path is a contract change, never silent.
DECODE_SCHEMA = "static_kv_cuda_graph_per_column/v2"


class StaticKV:
    """One layer's view of a ``StaticDecoder``'s buffers (``Block``'s cache)."""

    def __init__(self, owner: "StaticDecoder", layer: int):
        self.owner, self.layer = owner, layer

    def append(self, k: Tensor, v: Tensor) -> tuple[Tensor, Tensor]:
        """Write the new keys/values at the next columns; return every key
        and value written so far (the dict caches' tensors, as views)."""
        o = self.owner
        kb, vb = o.k[self.layer], o.v[self.layer]
        end = o.filled + k.shape[2]
        if end > kb.shape[2]:
            raise ValueError("the rollout ran past the decoder's columns")
        kb[:, :, o.filled:end] = k
        vb[:, :, o.filled:end] = v
        return kb[:, :, :end], vb[:, :, :end]


class StaticDecoder:
    """Static caches of ``length`` key columns and the captured one-latent
    steps for ``model`` at ``rows`` rows (see the module docstring).
    ``load`` fills the buffers from a prefilled rollout's dict caches;
    ``chunk`` and ``step`` then continue it."""

    def __init__(self, model, rows: int, length: int | None = None):
        cfg = model.cfg
        length = cfg.max_len if length is None else length
        blocks = model.predictor.blocks
        p = next(model.parameters())
        heads = blocks[0].heads
        shape = (rows, heads, length, cfg.dim // heads)
        self.model_ref = weakref.ref(model)
        self.rows, self.length, self.device = rows, length, p.device
        self.k = [torch.zeros(shape, dtype=p.dtype, device=p.device) for _ in blocks]
        self.v = [torch.zeros(shape, dtype=p.dtype, device=p.device) for _ in blocks]
        self.mask = torch.zeros(rows, length, dtype=torch.bool, device=p.device)
        self.layers = [StaticKV(self, i) for i in range(len(blocks))]
        self.filled = 0
        self.fed = torch.zeros(rows, 1, cfg.latent_dim, dtype=p.dtype, device=p.device)
        self.positions = torch.zeros(rows, 1, dtype=torch.long, device=p.device)
        self.graphs: dict[int, tuple[torch.cuda.CUDAGraph, tuple[Tensor, Tensor]]] = {}
        self.pool = self.addresses = None

    # -- state -------------------------------------------------------------
    def load(self, caches: list[dict], key_valid: Tensor):
        """Continue a rollout whose dict ``caches`` hold its first
        ``key_valid.shape[1]`` keys, ``key_valid`` (rows, n) their validity."""
        n = key_valid.shape[1]
        if key_valid.shape[0] != self.rows or n > self.length:
            raise ValueError("the caches do not fit this decoder")
        for kb, vb, cache in zip(self.k, self.v, caches):
            if cache["k"].shape[2] != n:
                raise ValueError("every layer caches the same keys")
            kb[:, :, :n] = cache["k"]
            vb[:, :, :n] = cache["v"]
        self.mask[:, :n] = key_valid
        self.filled = n
        if self.graphs and self.addresses != self._addresses(self.model_ref()):
            self.graphs = {}  # a tensor the graphs read has moved: capture again

    def chunk(self, latents: Tensor, positions: Tensor, mask: Tensor, key_valid: Tensor) -> tuple[Tensor, Tensor]:
        """Eager ``predict`` of several latents at the next columns, the
        dict caches' computation; ``key_valid`` (rows, t) their validity."""
        model = self.model_ref()
        t = latents.shape[1]
        mu, h = model.predict(latents, caches=self.layers, positions=positions, mask=mask)
        self.mask[:, self.filled:self.filled + t] = key_valid
        self.filled += t
        return mu, h

    # -- the captured steps --------------------------------------------------
    def _body(self, n: int) -> tuple[Tensor, Tensor]:
        """The step writing column ``n`` (``filled == n`` on entry)."""
        self.mask[:, n] = True
        return self.model_ref().predict(self.fed, caches=self.layers, positions=self.positions,
                                        mask=self.mask[:, None, None, :n + 1])

    def _addresses(self, model) -> tuple[int, ...]:
        return tuple(t.data_ptr() for t in (*model.parameters(), *model.buffers()))

    def _capture(self, n: int):
        if not self.graphs:
            self.pool, self.addresses = torch.cuda.graph_pool_handle(), self._addresses(self.model_ref())
        side = torch.cuda.Stream(self.device)
        side.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(side):
            self._body(n)  # warm up the kernels' workspaces off the graph (writes column n, as the replay will)
        torch.cuda.current_stream(self.device).wait_stream(side)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, pool=self.pool):
            out = self._body(n)
        self.graphs[n] = (graph, out)

    def step(self, fed: Tensor, positions: Tensor) -> tuple[Tensor, Tensor]:
        """``predict`` of one latent (rows, 1, k) at ``positions`` (rows, 1),
        attending to every key so far and itself: (mu, h), each (rows, 1,
        ...). On CUDA a graph replay; its outputs are the graph's buffers,
        overwritten when this column's graph replays again (copy what must
        outlive the rollout's step)."""
        n = self.filled
        if n >= self.length:
            raise ValueError("the rollout ran past the decoder's columns")
        self.fed.copy_(fed)
        self.positions.copy_(positions)
        if self.device.type != "cuda":
            out = self._body(n)
        else:
            if n not in self.graphs:
                self._capture(n)
            graph, out = self.graphs[n]
            graph.replay()
        self.filled = n + 1
        return out


COLUMN_BUCKET = 32


def static_decoder(model, rows: int, columns: int) -> StaticDecoder:
    """The model's ``StaticDecoder`` for ``rows`` rows and a rollout that
    writes up to ``columns`` key columns, kept with the model. Rows are
    left-padded to the batch's longest prompt and each row stops at its
    own window end, so a batch can write more columns than the window
    (``cfg.max_len``) holds positions: the buffers hold the window, or
    ``columns`` rounded up to ``COLUMN_BUCKET`` past it. Captures are kept
    per (rows, length): the training batch, the bench's, and rare long
    batches."""
    length = max(model.cfg.max_len, -(-columns // COLUMN_BUCKET) * COLUMN_BUCKET)
    per = _DECODERS.setdefault(model, {})
    if (rows, length) not in per:
        per[rows, length] = StaticDecoder(model, rows, length)
    return per[rows, length]


_DECODERS: "weakref.WeakKeyDictionary" = weakref.WeakKeyDictionary()
