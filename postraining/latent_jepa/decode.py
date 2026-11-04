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

A graph freezes what its capture read on the host. Checked at each
``load`` (once per rollout), the graphs are dropped and captured again
when any parameter or buffer has moved (an optimizer that replaces rather
than updates a tensor) or the matmul precision or determinism setting has
changed; in-place updates (every optimizer step, ``load_state_dict``) are
read by the next replay. What a graph cannot honour is refused: autocast
(its weight-cast cache lives outside the graph) and module hooks (they
would run once, at capture).

The path is opt-in (``episode_rollout(static_kv=True)``, which ``rl.py``
selects through ``TextEnv.static_kv`` and records as ``DECODE_SCHEMA``):
every other caller keeps the dict-cache path its results were made with.
"""

from __future__ import annotations

import gc
import weakref
from collections import OrderedDict

import torch
import torch.utils.deterministic
from torch import Tensor

# The rollout's execution contract: recorded with the run, so a change of
# decode path is a contract change, never silent.
DECODE_SCHEMA = "static_kv_cuda_graph_per_column/v2"
EAGER_DECODE_SCHEMA = "dict_kv_eager/v1"


class StaticKV:
    """One layer's view of a ``StaticDecoder``'s buffers (``Block``'s cache).
    It holds its decoder weakly: a decoder must be freed by reference count
    the moment it is dropped, never later by the cycle collector, which
    could run mid-capture and destroy graphs there."""

    def __init__(self, owner: "StaticDecoder", layer: int):
        self.owner_ref, self.layer = weakref.ref(owner), layer

    def append(self, k: Tensor, v: Tensor) -> tuple[Tensor, Tensor]:
        """Write the new keys/values at the next columns; return every key
        and value written so far (the dict caches' tensors, as views)."""
        o = self.owner_ref()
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
        self.earlier = torch.zeros(length, dtype=torch.bool, device=p.device)  # a gated step's earlier blocks
        self.earlier_span, self.stepping = (0, 0), False
        self.graphs: dict[int, tuple[torch.cuda.CUDAGraph, tuple[Tensor, Tensor]]] = {}
        self.pool = self.signature = self.side = None

    # -- state -------------------------------------------------------------
    def load(self, caches: list[dict], key_valid: Tensor):
        """Continue a rollout whose dict ``caches`` hold its first
        ``key_valid.shape[1]`` keys, ``key_valid`` (rows, n) their validity."""
        n = key_valid.shape[1]
        if key_valid.shape[0] != self.rows or n > self.length:
            raise ValueError("the caches do not fit this decoder")
        model = self.model_ref()
        if torch.is_autocast_enabled(self.device.type):
            raise ValueError("static decoding runs outside autocast (a graph cannot read its weight-cast cache)")
        if _hooked(model):
            raise ValueError("static decoding runs without module hooks (a graph would run them once, at capture)")
        for kb, vb, cache in zip(self.k, self.v, caches):
            if cache["k"].shape[2] != n:
                raise ValueError("every layer caches the same keys")
            kb[:, :, :n] = cache["k"]
            vb[:, :, :n] = cache["v"]
        self.mask[:, :n] = key_valid
        self.filled = n
        if self.graphs and self.signature != _signature(model):
            self.release()  # something the graphs froze has changed: capture again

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
        self.stepping = True
        try:
            return self.model_ref().predict(self.fed, caches=self.layers, positions=self.positions,
                                            mask=self.mask[:, None, None, :n + 1])
        finally:
            self.stepping = False

    def _set_earlier(self, n: int):
        """The thought columns the query at column ``n`` reads through its gate: ``Block.gated_attention``'s rule."""
        block = self.model_ref().predictor.blocks[0]
        cols, span = getattr(block, "reads_after", None), (0, 0)
        if cols is not None and n >= cols.start:
            period = block.gate_period or cols.stop - cols.start
            span = cols.start, min(cols.start + (n - cols.start) // period * period, cols.stop)
        if span != self.earlier_span:
            self.earlier[self.earlier_span[0]:self.earlier_span[1]] = False
            self.earlier[span[0]:span[1]] = True
            self.earlier_span = span

    def release(self):
        """Destroy the graphs now (outside any capture) and free their pool."""
        self.graphs.clear()
        self.pool = self.signature = None

    def _capture(self, n: int):
        with torch.cuda.device(self.device):
            if not self.graphs:
                self.pool, self.signature = torch.cuda.graph_pool_handle(), _signature(self.model_ref())
            if self.side is None:
                self.side = torch.cuda.Stream(self.device)
            current = torch.cuda.current_stream(self.device)
            self.side.wait_stream(current)
            try:
                with torch.cuda.stream(self.side):
                    self._body(n)  # warm up the kernels off the graph (writes column n, as the replay will)
            finally:
                current.wait_stream(self.side)
            graph = torch.cuda.CUDAGraph()
            # cuBLAS keeps one workspace per (handle, stream), allocated by the
            # first GEMM on that stream: inside a capture, in that capture's
            # pool, where every later capture on the stream would find it and
            # record its address, and destroying any graph frees it (``reset``
            # clears the capture stream's workspaces). Cleared before and
            # after, each capture allocates its own workspace in its own pool,
            # which lives exactly as long as the graphs that use it (inductor's
            # ``clear_cublas_manager``). No collection during the capture
            # either: one that freed another graph would destroy it there.
            collecting = gc.isenabled()
            gc.disable()
            torch._C._cuda_clearCublasWorkspaces()
            try:
                with torch.cuda.graph(graph, pool=self.pool):
                    out = self._body(n)
            finally:
                torch._C._cuda_clearCublasWorkspaces()
                if collecting:
                    gc.enable()
        self.graphs[n] = (graph, out)

    def step(self, fed: Tensor, positions: Tensor) -> tuple[Tensor, Tensor]:
        """``predict`` of one latent (rows, 1, k) at ``positions`` (rows, 1),
        attending to every key so far and itself: (mu, h), each (rows, 1,
        ...). On CUDA a graph replay; its outputs are the graph's buffers in
        the decoder's shared pool, which the next step's replay (any
        column's) may overwrite: consume or copy them before the next step."""
        n = self.filled
        if n >= self.length:
            raise ValueError("the rollout ran past the decoder's columns")
        self.fed.copy_(fed)
        self.positions.copy_(positions)
        self._set_earlier(n)
        if self.device.type != "cuda":
            out = self._body(n)
        else:
            if n not in self.graphs:
                self._capture(n)
            graph, out = self.graphs[n]
            graph.replay()
        self.filled = n + 1
        return out


def _signature(model) -> tuple:
    """What a capture freezes from the host: every tensor address the graph
    reads, and the settings that choose its kernels (matmul precision and
    reductions, BLAS library, SDPA backends, determinism)."""
    m, b = torch.backends.cuda.matmul, torch.backends.cuda
    return (tuple(t.data_ptr() for t in (*model.parameters(), *model.buffers())),
            m.allow_tf32, m.allow_fp16_reduced_precision_reduction, m.allow_bf16_reduced_precision_reduction,
            torch.backends.cudnn.allow_tf32, torch.get_float32_matmul_precision(), str(b.preferred_blas_library()),
            b.flash_sdp_enabled(), b.mem_efficient_sdp_enabled(), b.math_sdp_enabled(), b.cudnn_sdp_enabled(),
            torch.are_deterministic_algorithms_enabled(), torch.is_deterministic_algorithms_warn_only_enabled(),
            torch.utils.deterministic.fill_uninitialized_memory)


def _hooked(model) -> bool:
    """Whether a forward hook (global or on any of the model's modules)
    would run inside the captured forward."""
    from torch.nn.modules import module as M
    if M._global_forward_hooks or M._global_forward_pre_hooks:
        return True
    return any(m._forward_hooks or m._forward_pre_hooks for m in model.modules())


COLUMN_BUCKET = 32
# Decoders kept per model: only the latest. Each holds its buffers (512 KB
# per row at the current config: 0.5 GB for the training batch, 2.4 GB for
# the largest bench chunk) through the update that follows, where the dict
# caches' memory would have been free for reuse; a second kept decoder
# would hold a bench's through every training iteration until the next
# bench. A bench costs a recapture on each change of row count instead
# (one capture per column; a few per bench).
KEPT_DECODERS = 1


def static_decoder(model, rows: int, columns: int, kept: int = KEPT_DECODERS) -> StaticDecoder:
    """The model's ``StaticDecoder`` for ``rows`` rows and a rollout that
    writes up to ``columns`` key columns, kept with the model. Rows are
    left-padded to the batch's longest prompt and each row stops at its
    own window end, so a batch can write more columns than the window
    (``cfg.max_len``) holds positions: the buffers hold the window, or
    ``columns`` rounded up to ``COLUMN_BUCKET`` past it. The
    ``KEPT_DECODERS`` most recently used (rows, length) decoders are kept
    with their captures; an older one is dropped."""
    length = max(model.cfg.max_len, -(-columns // COLUMN_BUCKET) * COLUMN_BUCKET)
    per = _DECODERS.setdefault(model, OrderedDict())
    key = rows, length
    if key not in per:
        per[key] = StaticDecoder(model, rows, length)
    per.move_to_end(key)
    while len(per) > kept:  # 2 for a rollout with shared thoughts: a per-prompt and a per-row decoder
        per.popitem(last=False)[1].release()
    return per[key]


_DECODERS: "weakref.WeakKeyDictionary" = weakref.WeakKeyDictionary()
