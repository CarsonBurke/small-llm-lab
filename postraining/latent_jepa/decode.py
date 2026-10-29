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
  eagerly into the buffers, attending to exactly the keys written so far
  under the caller's mask, as the dict caches do;
- runs a one-latent step as one replay of a captured graph: the new key and
  value are written at the device-side column ``at``, that column joins the
  key mask, and the query attends to the whole buffer under that mask
  (unwritten columns are masked out).

Every kernel of a step is the eager one at the eager shapes, except the
step's attention: it reads all ``length`` keys with the unwritten ones
masked, as two batched products and a masked softmax (``StaticKV.attend``)
instead of SDPA's memory-efficient kernel over exactly the written keys.
A masked key's softmax weight is exactly zero, so the step's output
differs from the eager one by fp32 rounding (the products' and softmax's
summation order); ``tests/test_latent_jepa_decode.py`` bounds it. The buffers
start zeroed, so a masked column never holds a non-finite value.

A graph reads the model's parameters by address: it is captured per
(model, rows) and, checked at each ``load`` (once per rollout), recaptured
when any parameter or buffer has moved (an optimizer that replaces rather
than updates a tensor). In-place updates
(every optimizer step, ``load_state_dict``) are read by the next replay.
"""

from __future__ import annotations

import weakref

import torch
from torch import Tensor

# The rollout's execution contract: recorded with the run, so a change of
# decode path is a contract change, never silent.
DECODE_SCHEMA = "static_kv_cuda_graph_step/v1"


class StaticKV:
    """One layer's view of a ``StaticDecoder``'s buffers (``Block``'s cache)."""

    def __init__(self, owner: "StaticDecoder", layer: int):
        self.owner, self.layer = owner, layer

    def append(self, k: Tensor, v: Tensor) -> tuple[Tensor, Tensor]:
        """Write the new keys/values; return those to attend to: for a
        one-latent step the whole buffer (``owner.mask`` masks it), for a
        chunk exactly the keys written so far."""
        o = self.owner
        kb, vb = o.k[self.layer], o.v[self.layer]
        t = k.shape[2]
        if o.stepping:
            if t != 1:
                raise ValueError("a captured step feeds one latent")
            kb.index_copy_(2, o.at, k)
            vb.index_copy_(2, o.at, v)
            return kb, vb
        end = o.filled + t
        if end > kb.shape[2]:
            raise ValueError("the rollout ran past the decoder's columns")
        kb[:, :, o.filled:end] = k
        vb[:, :, o.filled:end] = v
        return kb[:, :, :end], vb[:, :, :end]


    @staticmethod
    def attend(q: Tensor, k: Tensor, v: Tensor, mask: Tensor) -> Tensor:
        """A step's attention: one query per row over the whole buffer under
        ``mask`` (rows, 1, 1, L), as two batched products and a masked
        softmax. SDPA's memory-efficient kernel tiles 64 queries, so a single
        query wastes nearly all of each tile; inside the graph the extra
        launches cost nothing."""
        att = (q * q.shape[-1] ** -0.5) @ k.transpose(-1, -2)
        return att.masked_fill(~mask, float("-inf")).softmax(-1) @ v


class StaticDecoder:
    """Static caches of ``length`` key columns and the captured one-latent
    step for ``model`` at ``rows`` rows (see the module docstring). ``load``
    fills the buffers from a prefilled rollout's dict caches; ``chunk`` and
    ``step`` then continue it."""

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
        self.at = torch.zeros(1, dtype=torch.long, device=p.device)
        self.layers = [StaticKV(self, i) for i in range(len(blocks))]
        self.filled, self.stepping = 0, False
        self.fed = torch.zeros(rows, 1, cfg.latent_dim, dtype=p.dtype, device=p.device)
        self.positions = torch.zeros(rows, 1, dtype=torch.long, device=p.device)
        self.graph = self.out = self.addresses = None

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
            kb[:, :, n:] = 0
            vb[:, :, n:] = 0
        self.mask[:, :n] = key_valid
        self.mask[:, n:] = False
        self.at.fill_(n)
        self.filled = n
        model = self.model_ref()
        if self.graph is not None and self.addresses != self._addresses(model):
            self.graph = self.out = None  # a tensor the graph reads has moved: capture again

    def chunk(self, latents: Tensor, positions: Tensor, mask: Tensor, key_valid: Tensor) -> tuple[Tensor, Tensor]:
        """Eager ``predict`` of several latents at the next columns, the
        dict caches' computation; ``key_valid`` (rows, t) their validity."""
        model = self.model_ref()
        t = latents.shape[1]
        mu, h = model.predict(latents, caches=self.layers, positions=positions, mask=mask)
        self.mask[:, self.filled:self.filled + t] = key_valid
        self.filled += t
        self.at.fill_(self.filled)
        return mu, h

    # -- the captured step ---------------------------------------------------
    def _body(self) -> tuple[Tensor, Tensor]:
        model = self.model_ref()
        self.mask.index_fill_(1, self.at, True)
        mu, h = model.predict(self.fed, caches=self.layers, positions=self.positions,
                              mask=self.mask[:, None, None, :])
        self.at.add_(1)
        return mu, h

    def _addresses(self, model) -> tuple[int, ...]:
        return tuple(t.data_ptr() for t in (*model.parameters(), *model.buffers()))

    def _capture(self, model):
        k = [x.clone() for x in self.k]
        v = [x.clone() for x in self.v]
        mask, at = self.mask.clone(), self.at.clone()
        self.stepping = True
        try:
            side = torch.cuda.Stream(self.device)
            side.wait_stream(torch.cuda.current_stream(self.device))
            with torch.cuda.stream(side):
                for _ in range(2):  # warm up the kernels' workspaces off the graph
                    self._body()
            torch.cuda.current_stream(self.device).wait_stream(side)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                out = self._body()
        finally:
            self.stepping = False
        # The warm-up wrote a column: restore the rollout's state.
        for dst, src in zip(self.k + self.v, k + v):
            dst.copy_(src)
        self.mask.copy_(mask)
        self.at.copy_(at)
        self.graph, self.out, self.addresses = graph, out, self._addresses(model)

    def step(self, fed: Tensor, positions: Tensor) -> tuple[Tensor, Tensor]:
        """``predict`` of one latent (rows, 1, k) at ``positions`` (rows, 1),
        attending to every key so far and itself: (mu, h), each (rows, 1,
        ...). On CUDA a graph replay; its outputs are the graph's buffers,
        overwritten by the next step (copy what must outlive it)."""
        if self.filled >= self.length:
            raise ValueError("the rollout ran past the decoder's columns")
        model = self.model_ref()
        self.fed.copy_(fed)
        self.positions.copy_(positions)
        self.filled += 1
        if self.device.type != "cuda":
            self.stepping = True
            try:
                return self._body()
            finally:
                self.stepping = False
        if self.graph is None:
            self._capture(model)
        self.graph.replay()
        return self.out


_DECODERS: "weakref.WeakKeyDictionary" = weakref.WeakKeyDictionary()


COLUMN_BUCKET = 32


def static_decoder(model, rows: int, columns: int) -> StaticDecoder:
    """The model's ``StaticDecoder`` for ``rows`` rows and a rollout that
    writes up to ``columns`` key columns, kept with the model. Rows are
    left-padded to the batch's longest prompt and each row stops at its
    own window end, so a batch can write more columns than the window
    (``cfg.max_len``) holds positions: the buffers hold the window, or
    ``columns`` rounded up to ``COLUMN_BUCKET`` past it. One capture per
    (rows, length): the training batch, the bench's, and rare long batches."""
    length = max(model.cfg.max_len, -(-columns // COLUMN_BUCKET) * COLUMN_BUCKET)
    per = _DECODERS.setdefault(model, {})
    if (rows, length) not in per:
        per[rows, length] = StaticDecoder(model, rows, length)
    return per[rows, length]
