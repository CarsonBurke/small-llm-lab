"""The `hbyte` pretraining family: BLT-style byte models and the GPT-2 control.

The matched token reference is `nanogpt_latest_mathglm_v6_matched_2k_v7`. Its
NextLat auxiliary is not used here (it cost +0.0225 BPB and 2.2x wall-clock on
the v7 factorial), so the token control in this family is the clean comparand.
"""

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass
from functools import cache

import torch
from torch import Tensor, nn

from pretraining.engine import data as hdata
from pretraining.engine.bytes import BYTE_CLASSES, CONTEXT_BINS, byte_classes, render_patches
from pretraining.engine.family import DataPlan, Partition
from pretraining.hbyte.model import (
    BYTE_EOT,
    ByteLM,
    HashConfig,
    LocalConfig,
    ModelConfig,
    TokenLM,
    TrunkConfig,
    build_model,
    capped_ends,
    flops_per_atom,
    initialize,
    lookup_tables,
    parameter_report,
    spacelike_ends,
)

LN2 = math.log(2)
# ---------------------------------------------------------------------------
# Evaluation and diagnostics
# ---------------------------------------------------------------------------

# Gate-score bins for calibration against the model's own loss: the entropy
# patcher's predicted entropy (bits), or the learned router's end probability.
GATE_BINS = {"entropy": (0.0, 0.25, 0.5, 1.0, 2.0, 3.0, 4.0, 6.0), "learned": tuple(i / 10 for i in range(10))}
SAMPLE_BYTES = 600


def length_bins(cap: int) -> tuple[int, ...]:
    """Lower edges for offsets (0 .. cap-1) and patch lengths (1 .. cap):
    exact up to 4, then octaves."""
    edges = [0, 1, 2, 3, 4]
    while edges[-1] * 2 <= cap:
        edges.append(edges[-1] * 2)
    return tuple(e for e in edges if e <= cap)


def bin_names(edges: tuple[int, ...], top: int) -> list[str]:
    """``3`` for a one-value bin, ``8-15`` for a range (``top`` inclusive)."""
    his = [e - 1 for e in edges[1:]] + [top]
    return [str(lo) if lo == hi else f"{lo}-{hi}" for lo, hi in zip(edges, his)]


def patch_lengths(ends: Tensor) -> Tensor:
    """Length of the patch each position is decoded in: position ``t``
    (target ``t+1``) reads the patch that ended at ``last_end(t)``, and the
    bytes it predicts form the next patch, of length ``next_end - last_end``
    where ``next_end`` is the first end strictly after ``last_end``. Zero
    before a row's first end and after its last (incomplete patches)."""
    T = ends.size(1)
    t = torch.arange(T, device=ends.device)
    last_end = torch.where(ends, t, -1).cummax(1).values
    upcoming = torch.where(ends, t, T).flip(1).cummin(1).values.flip(1)
    after = torch.cat([upcoming[:, 1:], torch.full_like(upcoming[:, :1], T)], 1)
    next_end = torch.where(ends, after, upcoming)
    return torch.where((last_end >= 0) & (next_end < T), next_end - last_end, 0)


def matched_bernoulli_rate(target: float, cap: int, valid: Tensor, seed: int = 0) -> float:
    """Bernoulli end probability whose realized rate, after the cap's forced
    ends, is ``target`` on these positions (bisection)."""
    gen = torch.Generator(device=valid.device).manual_seed(seed)
    u = torch.rand(valid.shape, device=valid.device, generator=gen)
    lo, hi = 0.0, target
    for _ in range(30):
        mid = (lo + hi) / 2
        realized = float((capped_ends(u < mid, cap) & valid).sum() / valid.sum())
        lo, hi = (mid, hi) if realized < target else (lo, mid)
    return (lo + hi) / 2


@torch.no_grad()
def evaluate(model, eval_set: hdata.EvalSet, microbatch: int, diagnostics=False, **kwargs) -> dict:
    """Exact codelength over ``eval_set``; optional byte-level breakdowns
    (byte class, context position, offset within patch, length of the
    patch, gate calibration, boundary samples). ``model`` is a ByteLM (its
    parts compiled) or a compiled TokenLM; ``kwargs`` go to its forward."""
    byte = isinstance(model, ByteLM)
    gated = byte and model.patcher is not None
    spaced = byte and model.config.patcher == "space"
    gate_kind = model.config.patcher if gated else "entropy"
    gate_bins = GATE_BINS[gate_kind]
    gate_name = {"entropy": "gate_entropy", "learned": "gate_p"}[gate_kind]
    cap = model.config.patch_cap if byte else 1
    edges = length_bins(cap)  # patch lengths 1 .. cap
    off_edges = tuple(e for e in edges if e < cap)  # offsets 0 .. cap-1
    patches = torch.zeros((), device="cuda", dtype=torch.float64)
    aux_total = torch.zeros((), device="cuda", dtype=torch.float64)
    total = torch.zeros((), device="cuda", dtype=torch.float64)
    forced = torch.zeros((), device="cuda", dtype=torch.float64)
    dropped = torch.zeros((), device="cuda", dtype=torch.float64)

    def sums(n: int) -> tuple[Tensor, Tensor]:
        return torch.zeros(n, device="cuda", dtype=torch.float64), torch.zeros(n, device="cuda", dtype=torch.float64)

    cls_nll, cls_n = sums(len(BYTE_CLASSES))
    ctx_nll, ctx_n = sums(len(CONTEXT_BINS))
    off_nll, off_n = sums(len(off_edges))
    len_nll, len_n = sums(len(edges))
    ent_nll, ent_n = sums(len(gate_bins))
    ent_bits = torch.zeros(len(gate_bins), device="cuda", dtype=torch.float64)
    moments = torch.zeros(5, device="cuda", dtype=torch.float64)  # sum x, y, xx, yy, xy
    ctx_edges = torch.tensor(CONTEXT_BINS, device="cuda")
    len_edges = torch.tensor(edges, device="cuda")
    off_edges_t = torch.tensor(off_edges, device="cuda")
    bits_edges = torch.tensor(gate_bins, device="cuda", dtype=torch.float64)
    sample_rows = {0, eval_set.rows // 3, 2 * eval_set.rows // 3}
    samples = []
    for start in range(0, eval_set.rows, microbatch):
        inputs = eval_set.inputs[start : start + microbatch].cuda(non_blocking=True)
        targets = eval_set.targets[start : start + microbatch].cuda(non_blocking=True)
        rows = inputs.size(0)
        if rows < microbatch:  # keep compiled shapes static
            pad = microbatch - rows
            inputs = torch.cat([inputs, inputs[:1].expand(pad, -1)])
            targets = torch.cat([targets, torch.full_like(targets[:1], -100).expand(pad, -1)])
        with torch.autocast("cuda", dtype=torch.bfloat16):
            nll, aux = model(inputs, targets, **kwargs)
        valid = targets >= 0
        nll = nll.double() * valid
        total += nll.sum()
        if byte:
            ends = model.last_layout.offset == 0
            # Offset 0 marks a patch end: this counts patches over scored bytes.
            patches += (ends & valid).sum()
            if aux is not None:
                aux_total += (aux.double() * valid).sum()
        if not diagnostics:
            continue
        v = nll[valid]
        cls = byte_classes(inputs, targets)[valid]
        cls_nll += torch.bincount(cls, weights=v, minlength=len(BYTE_CLASSES))
        cls_n += torch.bincount(cls, minlength=len(BYTE_CLASSES)).double()
        pos = torch.arange(1, inputs.size(1) + 1, device="cuda").expand_as(targets)[valid]
        ctx = torch.bucketize(pos, ctx_edges, right=True) - 1
        ctx_nll += torch.bincount(ctx, weights=v, minlength=len(CONTEXT_BINS))
        ctx_n += torch.bincount(ctx, minlength=len(CONTEXT_BINS)).double()
        if not byte:
            continue
        off = torch.bucketize(model.last_layout.offset[valid], off_edges_t, right=True) - 1
        off_nll += torch.bincount(off, weights=v, minlength=len(off_edges))
        off_n += torch.bincount(off, minlength=len(off_edges)).double()
        length = patch_lengths(ends)
        inside = valid & (length > 0)
        lb = torch.bucketize(length[inside], len_edges, right=True) - 1
        len_nll += torch.bincount(lb, weights=nll[inside], minlength=len(edges))
        len_n += torch.bincount(lb, minlength=len(edges)).double()
        # Ends the patcher did not choose were forced by the cap; chosen ends
        # past the row's chunk budget were dropped. Counted over scored bytes.
        if gated:
            natural = model.patcher.natural_ends(model.last_gate)
        elif spaced:
            natural = spacelike_ends(inputs)
        if gated or spaced:
            forced += (ends & ~natural & valid).sum()
            dropped += (natural & ~ends & valid).sum()
        if gated:
            x = model.last_gate[valid].double()  # gate score: entropy (bits) or p
            if gate_kind == "entropy":
                x = x / LN2
            y = v / LN2  # realized codelength, bits
            eb = torch.bucketize(x, bits_edges, right=True) - 1
            ent_nll += torch.bincount(eb, weights=v, minlength=len(gate_bins))
            ent_n += torch.bincount(eb, minlength=len(gate_bins)).double()
            ent_bits += torch.bincount(eb, weights=x, minlength=len(gate_bins))
            moments += torch.stack([x.sum(), y.sum(), (x * x).sum(), (y * y).sum(), (x * y).sum()])
        for r in range(rows):
            if start + r in sample_rows:
                idx = valid[r].nonzero().flatten()
                keep = torch.zeros_like(valid[r])
                keep[idx[len(idx) // 4 : len(idx) // 4 + SAMPLE_BYTES]] = True
                samples.append(render_patches(inputs[r].cpu(), ends[r].cpu(), keep.cpu()))
    out = {"bpb": total.item() / LN2 / eval_set.scored_bytes}
    if byte:
        out["bytes_per_patch"] = eval_set.scored_bytes / patches.item()
        if gated and gate_kind == "entropy":
            out["aux_bpb"] = aux_total.item() / LN2 / eval_set.scored_bytes
    if not diagnostics:
        return out

    def ratio(num: Tensor, den: Tensor, i: int) -> float | None:
        return (num[i] / den[i]).item() / LN2 if den[i] > 0 else None

    for i, name in enumerate(BYTE_CLASSES):
        out[f"class_{name}_bpb"] = ratio(cls_nll, cls_n, i)
        out[f"class_{name}_share"] = (cls_nll[i] / total).item()  # of codelength
    for i, lo in enumerate(CONTEXT_BINS):
        out[f"ctx_{lo}_bpb"] = ratio(ctx_nll, ctx_n, i)
    if not byte:
        return out
    for i, name in enumerate(bin_names(off_edges, cap - 1)):
        if off_n[i] > 0:
            out[f"offset_{name}_bpb"] = ratio(off_nll, off_n, i)
            out[f"offset_{name}_share"] = (off_n[i] / off_n.sum()).item()  # of bytes
    for i, name in enumerate(bin_names(edges, cap)):
        if len_n[i] > 0:
            out[f"patchlen_{name}_bpb"] = ratio(len_nll, len_n, i)
            out[f"patchlen_{name}_share"] = (len_n[i] / len_n.sum()).item()  # of bytes
    if gated or spaced:
        out["forced_end_fraction"] = (forced / patches).item()
        out["dropped_end_fraction"] = (dropped / (patches - forced + dropped)).item()  # of chosen ends
    if gated:
        n = ent_n.sum()
        sx, sy, sxx, syy, sxy = (moments / n).tolist()
        var = (sxx - sx * sx) * (syy - sy * sy)
        out[f"{gate_name}_nll_corr"] = (sxy - sx * sy) / math.sqrt(var) if var > 0 else None
        for i, lo in enumerate(gate_bins):
            if ent_n[i] > 0:
                out[f"{gate_name}_{lo:g}_bpb"] = ratio(ent_nll, ent_n, i)
                out[f"{gate_name}_{lo:g}_mean"] = (ent_bits[i] / ent_n[i]).item()
                out[f"{gate_name}_{lo:g}_share"] = (ent_n[i] / n).item()
    out["samples"] = "\n\n".join(samples)
    return out


SWEEP = (0.6, 0.8, 0.9, 1.1, 1.25, 1.5)


def boundary_counterfactuals(model: ByteLM, eval_set: hdata.EvalSet, microbatch: int, gate: dict, sweep: bool) -> dict:
    """Is the gate placing ends well? The same weights scored with random
    ends at the gate's realized rate and with static ends at the nearest
    stride (both causal: independent of the data), and optionally with the
    gate's threshold scaled (BPB against bytes/patch around the operating
    point). Only run at diagnostic evals."""
    cap = model.config.patch_cap
    rate = matched_bernoulli_rate(1 / gate["bytes_per_patch"], cap, (eval_set.targets >= 0).cuda())
    gen = torch.Generator(device="cuda")

    def random_ends(entropy: Tensor) -> Tensor:
        return capped_ends(torch.rand(entropy.shape, device=entropy.device, generator=gen) < rate, cap)

    stride = max(1, min(cap, round(gate["bytes_per_patch"])))

    def static_ends(entropy: Tensor) -> Tensor:
        return ((torch.arange(entropy.size(1), device=entropy.device) + 1) % stride == 0).expand_as(entropy)

    out = {"static_stride": stride}
    gen.manual_seed(0)
    for name, fn in (("random", random_ends), ("static", static_ends)):
        r = evaluate(model, eval_set, microbatch, boundaries=fn)
        out[f"{name}_bpb"] = r["bpb"]
        out[f"{name}_bytes_per_patch"] = r["bytes_per_patch"]
        out[f"{name}_minus_gate_bpb"] = r["bpb"] - gate["bpb"]
    if sweep:
        threshold = model.patcher.threshold.clone()
        try:
            for m in SWEEP:
                model.patcher.threshold.copy_(threshold * m)
                r = evaluate(model, eval_set, microbatch)
                out[f"sweep_{m:g}_bpb"] = r["bpb"]
                out[f"sweep_{m:g}_bytes_per_patch"] = r["bytes_per_patch"]
        finally:
            model.patcher.threshold.copy_(threshold)
    return out


def component_timing(model: nn.Module, inputs: Tensor, targets: Tensor, repeats: int = 5) -> dict:
    """Forward+backward milliseconds of each byte-model component (the
    compiled parts the training step runs) on a real microbatch."""
    if isinstance(model, TokenLM):
        return {}
    mask, enc_mask = model.block_masks[inputs.size(1)], model.encoder_masks[inputs.size(1)]
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        model(inputs, targets)
        layout = model.last_layout
        trunk_extra, confidence = model.last_trunk_args, model.last_confidence
        h = model.part("encoder")(inputs, enc_mask)
        ends = model.gather_ends(h, layout)
        z = model.part("trunk")(ends, *trunk_extra)

    def timed(fn) -> float:
        for _ in range(2):
            fn()
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(repeats):
            fn()
        end.record()
        torch.cuda.synchronize()
        return start.elapsed_time(end) / repeats

    def enc_step():
        with torch.autocast("cuda", dtype=torch.bfloat16):
            model.part("encoder")(inputs, enc_mask).float().square().mean().backward()

    def trunk_step():
        x = ends.clone().requires_grad_()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            model.part("trunk")(x, *trunk_extra).float().square().mean().backward()

    def dec_step():
        hh = h.clone().requires_grad_()
        zz = z.clone().requires_grad_()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            model.decode(hh, zz, layout, targets, mask, confidence=confidence).mean().backward()

    out = {"ms_encoder": timed(enc_step), "ms_trunk": timed(trunk_step), "ms_decoder": timed(dec_step)}
    if model.patcher is not None:

        def patch_step():
            hh = h.clone().requires_grad_()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                if model.config.patcher == "entropy":
                    model.part("patcher")(hh, targets)[1].mean().backward()
                else:
                    model.part("patcher")(hh).mean().backward()

        out["ms_patcher"] = timed(patch_step)
    model.zero_grad(set_to_none=True)
    return out


def model_config(args) -> ModelConfig:
    return ModelConfig(
        atom=args.atom,
        seq_len=args.seq_len,
        trunk=TrunkConfig(),
        local=LocalConfig(
            dim=args.local_dim,
            encoder_layers=args.encoder_layers,
            decoder_layers=args.decoder_layers,
            window=args.local_window,
            encoder_window=args.encoder_window,
            encoder_mixers=args.encoder_mixers,
            decoder_mixers=args.decoder_mixers,
            kda_heads=args.local_kda_heads,
        ),
        hashing=HashConfig(
            orders=tuple(int(o) for o in args.ngram_orders.split(",") if o),
            buckets=args.ngram_buckets,
        ),
        patch_size=args.patch_size,
        patcher=args.patcher,
        threshold_mode=args.threshold_mode,
        target_patch=args.target_patch,
        max_patch=args.max_patch,
        chunk_slack=args.chunk_slack,
        aux_weight=args.aux_weight,
        ratio_weight=args.ratio_weight,
        aux_detach=args.aux_detach,
        decoder=args.decoder,
        nextlat_proj_factor=args.nextlat_proj_factor,
        nextlat_local_reset=args.nextlat_local_reset,
        patch_pool=args.patch_pool,
        trunk_logits=args.trunk_logits,
        prefix_bits=args.prefix_bits,
        block_ngram=args.block_ngram,
        prefix_context=args.prefix_context,
        memory_gate=args.memory_gate,
        prefix_local=args.prefix_local,
    )


def partition(model: nn.Module) -> Partition:
    if isinstance(model, TokenLM):
        return Partition([model.embed.weight], [model.head.weight])
    lookup = [t.weight for t in lookup_tables(model)]
    head = [model.decoder.head.weight]
    for extra in ("trunk_head", "prefix_head"):
        if getattr(model.decoder, extra, None) is not None:
            head.append(getattr(model.decoder, extra).weight)
    if model.patcher is not None:  # entropy head, or router projections
        head += [p for p in model.patcher.parameters() if p.ndim == 2]
    return Partition(lookup, head)


@cache
def _reference_validation(atom: str, seq_len: int) -> tuple[hdata.EvalSet, dict]:
    return hdata.reference_validation(atom, seq_len)


@dataclass
class Panels:
    val: hdata.EvalSet
    extras: list[hdata.EvalSet]


class HByteFamily:
    key = "hbyte"
    version = 1

    def add_arguments(self, p: argparse.ArgumentParser) -> None:
        p.add_argument("--atom", choices=("byte", "gpt2"), default="byte")
        p.add_argument("--patch-size", type=int, default=4, help="static patcher stride")
        p.add_argument("--patcher", choices=("static", "space", "entropy", "learned"), default="static")
        p.add_argument("--ratio-weight", type=float, default=0.03, help="learned patcher: chunk-rate loss weight")
        p.add_argument(
            "--threshold-mode",
            choices=("rate", "mean", "fixed"),
            default="rate",
            help="gate threshold: rate (held at --target-patch), mean (entropy), fixed 0.5 (learned, H-Net)",
        )
        p.add_argument("--target-patch", type=float, default=4.0, help="gated patchers: mean bytes per patch")
        p.add_argument("--max-patch", type=int, default=8)
        p.add_argument("--chunk-slack", type=float, default=1.25, help="gated patchers: trunk slots per row / nominal chunks")
        p.add_argument("--aux-weight", type=float, default=1.0, help="weight of the patcher's local next-byte CE")
        p.add_argument("--aux-detach", action="store_true", help="train the patcher head on detached encoder states")
        p.add_argument("--decoder", choices=("attention", "nextlat"), default="attention")
        p.add_argument("--nextlat-proj-factor", type=float, default=1.6, help="NextLat step MLP width / (2 x local dim)")
        p.add_argument("--nextlat-local-reset", action="store_true", help="patch-end state also sees the end byte's encoder state")
        p.add_argument("--patch-pool", choices=("end", "attn"), default="end", help="trunk input per patch")
        p.add_argument(
            "--prefix-bits", type=int, default=0, help="block-anchored prefix memory: log2 hashed rows per table (0 = off)"
        )
        p.add_argument("--block-ngram", type=int, default=1, help="prefix memory: trunk reads block n-grams up to this order")
        p.add_argument("--memory-gate", action="store_true", help="prefix memory: Engram context gate on memory reads")
        p.add_argument(
            "--prefix-context", action="store_true", help="prefix memory: decoder also reads (previous block, prefix) ids"
        )
        p.add_argument(
            "--prefix-local", action="store_true", help="prefix memory: readout modulation also sees the decoder state"
        )
        p.add_argument(
            "--trunk-logits", action="store_true", help="attention decoder: zero-init per-offset logits from the routed trunk state"
        )
        p.add_argument("--local-dim", type=int, default=512)
        p.add_argument("--encoder-layers", type=int, default=1)
        p.add_argument("--decoder-layers", type=int, default=2)
        p.add_argument("--local-window", type=int, default=512)
        p.add_argument("--encoder-window", type=int, default=0, help="encoder attention window (0 = --local-window)")
        p.add_argument("--encoder-mixers", default="", help="per encoder layer: a (window attention) or k (KDA)")
        p.add_argument("--decoder-mixers", default="", help="per decoder layer: a (window attention) or k (KDA)")
        p.add_argument("--local-kda-heads", type=int, default=2)
        p.add_argument("--ngram-orders", default="3,4,5,6,7,8")
        p.add_argument("--ngram-buckets", type=int, default=65_536)

    def finalize_args(self, args: argparse.Namespace) -> None:
        byte = args.atom == "byte"
        args.seq_len = args.seq_len or (8192 if byte else 2048)
        args.rows_per_step = args.rows_per_step or (216 if byte else 256)  # ~524,288 tokens of text
        args.microbatch = args.microbatch or (12 if byte else 16)

    def config(self, args: argparse.Namespace) -> ModelConfig:
        return model_config(args)

    def build(self, config: ModelConfig) -> nn.Module:
        return build_model(config)

    def initialize(self, model: nn.Module, seed: int) -> None:
        initialize(model, seed)

    def partition(self, model: nn.Module, args: argparse.Namespace) -> Partition:
        return partition(model)

    def compile(self, model: nn.Module):
        if isinstance(model, ByteLM):
            # Every part specializes per row length (training and the longer
            # token-aligned eval rows); the trunk length is the chunk budget.
            model.compile_parts()
            return model
        return torch.compile(model, dynamic=False)

    def arrange_step(self, model: nn.Module, inputs: Tensor, targets: Tensor, microbatch: int) -> tuple[Tensor, Tensor, list[dict]]:
        return inputs, targets, [{} for _ in range(0, inputs.size(0), microbatch)]

    def data(self, args: argparse.Namespace) -> DataPlan:
        gpt2 = args.atom == "gpt2"
        return DataPlan(
            stream=hdata.ContiguousStream(hdata.GPT2_DATA if gpt2 else hdata.BYTE_DATA, args.rows_per_step, args.seq_len),
            identity=hdata.data_identity(args.atom),
            validation=_reference_validation(args.atom, args.seq_len)[1],
            byte_lut=torch.load(hdata.GPT2_BYTE_LUT).cuda().long() if gpt2 else None,
        )

    def prepare_eval(self, model: nn.Module, args: argparse.Namespace) -> Panels:
        val, _ = _reference_validation(args.atom, args.seq_len)
        extras = []
        if args.atom == "byte":
            extras.append(hdata.reference_validation("byte", args.seq_len, aligned=False)[0])
            extras += hdata.domain_validation(args.seq_len)
        model.prepare("cuda", lengths=(val.inputs.size(1),))
        return Panels(val, extras)

    def evaluate(self, compiled, model: nn.Module, panels: Panels, args, diagnostics: bool, final: bool) -> dict:
        byte = args.atom == "byte"
        micro, val = args.eval_microbatch, panels.val
        result = evaluate(compiled, val, micro, diagnostics and byte)
        if diagnostics and byte:
            # A knock-out the decoder never trained with: an upper bound on
            # what the trunk contributes, not a matched ablation.
            result["global_ablated_bpb"] = evaluate(compiled, val, micro, ablate_global=True)["bpb"]
            result["global_contribution_bpb"] = result["global_ablated_bpb"] - result["bpb"]
            for extra in panels.extras:
                result[f"{extra.name}_bpb"] = evaluate(compiled, extra, micro)["bpb"]
            if model.patcher is not None:
                result.update(boundary_counterfactuals(model, val, micro, result, sweep=final))
        return result

    def parameter_report(self, model: nn.Module) -> dict[str, int]:
        return parameter_report(model)

    def flops_per_atom(self, model: nn.Module, config: ModelConfig) -> dict[str, float]:
        return flops_per_atom(model, config)

    def component_timing(self, model: nn.Module, inputs: Tensor, targets: Tensor) -> dict:
        return component_timing(model, inputs, targets)
