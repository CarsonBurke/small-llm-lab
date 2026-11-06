"""The `hnet` pretraining family: flags, data, evaluation and verifiers."""

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass, replace
from functools import cache

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from pretraining.engine.bytes import BYTE_CLASSES, CONTEXT_BINS, byte_classes, render_patches
from pretraining.engine.family import DataPlan, Partition
from pretraining.engine import data as hdata
from pretraining.engine.layers import BYTE_EOT
from pretraining.hnet.context import chunk_probe, router_context
from pretraining.hnet.model import (
    Chunks,
    HNet,
    HNetConfig,
    build_model,
    direct_outputs,
    flops_per_byte,
    initialize,
    lookup_tables,
    parameter_report,
    stage_lr_scales,
)
from pretraining.hnet.variants import VARIANTS

LN2 = math.log(2)
SAMPLE_BYTES = 600
CHUNK_LENGTH_BINS = 257


@cache
def _reference_validation(seq_len: int) -> tuple[hdata.EvalSet, dict]:
    return hdata.reference_validation("byte", seq_len)


def boundary_behaviour(inputs: Tensor, ends: Tensor, valid: Tensor) -> dict[str, Tensor]:
    """Counts of the blog's behavioural checks over positions with a next byte.

    A chunk ends after byte ``t`` when ``ends[t]``. ``after_space`` fires on
    the byte right after a space (a boundary read as the start of the next
    chunk, v1's signature, about 12% in the blog's samples against 2% for v2).
    ``before_space`` ends a word. ``splits_utf8`` ends a chunk inside a
    multibyte character (the next byte is a continuation byte), which only
    means something against the rate at all positions: a blind router also
    rarely splits a mostly ASCII panel. ``mid_character`` counts those positions
    and ``after_eot`` the document starts, where row starts are mostly mid-text.
    """
    x, nxt = inputs[:, :-1], inputs[:, 1:]
    e = ends[:, :-1] & valid[:, :-1]
    none = torch.zeros_like(x[:, :1], dtype=torch.bool)
    prev_space = torch.cat([none, x[:, :-1] == 32], 1)
    prev_eot = torch.cat([none, x[:, :-1] == BYTE_EOT], 1)
    return {
        "ends": e.sum(),
        "on_space": (e & (x == 32)).sum(),
        "after_space": (e & prev_space).sum(),
        "before_space": (e & (nxt == 32)).sum(),
        "splits_utf8": (e & (nxt >= 0x80) & (nxt < 0xC0)).sum(),
        "first_byte_fires": ends[:, 0].sum(),
        "rows": torch.as_tensor(ends.size(0), device=ends.device),
        "positions": valid[:, :-1].sum(),
        "mid_character": (valid[:, :-1] & (nxt >= 0x80) & (nxt < 0xC0)).sum(),
        "after_eot": (valid[:, :-1] & prev_eot).sum(),
        "ends_after_eot": (e & prev_eot).sum(),
    }


def chunk_length_counts(chunks: Chunks, valid: Tensor) -> Tensor:
    """Scored chunks by length in bytes, the last bin holding every longer one. A
    string memory's rows only repeat for short strings, so its tail matters. A
    panel row's unscored tail is padding, which fires at every byte."""
    before = F.pad(chunks.end_index, (1, 0), value=-1)[:, :-1]
    scored = chunks.valid & torch.gather(valid, 1, chunks.end_index)
    lengths = (chunks.end_index - before)[scored]
    return torch.bincount(lengths.clamp(max=CHUNK_LENGTH_BINS - 1), minlength=CHUNK_LENGTH_BINS)


@dataclass
class Panels:
    val: hdata.EvalSet
    extras: list[hdata.EvalSet]


@torch.no_grad()
def evaluate_panel(compiled, panel: hdata.EvalSet, microbatch: int, diagnostics: bool = False, **kwargs) -> dict:
    """Exact codelength over a panel, plus the router's realized rates. With
    ``diagnostics``: byte-class and context breakdowns, the blog's boundary
    checks, and sampled boundaries."""
    device = "cuda"
    model: HNet = compiled
    total = torch.zeros((), device=device, dtype=torch.float64)
    # Per stage: counted elements and the ends among them.
    elements = torch.zeros(len(model.stages), device=device, dtype=torch.float64)
    chunks = torch.zeros_like(elements)
    behaviour: dict[str, Tensor] = {}
    cls_nll = torch.zeros(len(BYTE_CLASSES), device=device, dtype=torch.float64)
    cls_n = torch.zeros_like(cls_nll)
    ctx_nll = torch.zeros(len(CONTEXT_BINS), device=device, dtype=torch.float64)
    ctx_n = torch.zeros_like(ctx_nll)
    ctx_edges = torch.tensor(CONTEXT_BINS, device=device)
    sample_rows = {0, panel.rows // 3, 2 * panel.rows // 3}
    samples = []
    chunk_lengths = torch.zeros(CHUNK_LENGTH_BINS, device=device, dtype=torch.float64)
    for start in range(0, panel.rows, microbatch):
        inputs = panel.inputs[start : start + microbatch].cuda(non_blocking=True)
        targets = panel.targets[start : start + microbatch].cuda(non_blocking=True)
        rows = inputs.size(0)
        if rows < microbatch:  # keep compiled shapes static
            pad = microbatch - rows
            inputs = torch.cat([inputs, inputs[:1].expand(pad, -1)])
            targets = torch.cat([targets, torch.full_like(targets[:1], -100).expand(pad, -1)])
        with torch.autocast("cuda", dtype=torch.bfloat16):
            nll, _ = compiled(inputs, targets, **kwargs)
        valid = targets >= 0
        nll = nll.double() * valid
        total += nll.sum()
        for s, trace in enumerate(model.last_trace):
            elements[s] += trace.valid.sum()
            chunks[s] += (trace.ends & trace.valid).sum()
        if not diagnostics:
            continue
        v = nll[valid]
        cls = byte_classes(inputs, targets)[valid]
        cls_nll += torch.bincount(cls, weights=v, minlength=len(BYTE_CLASSES))
        cls_n += torch.bincount(cls, minlength=len(BYTE_CLASSES)).double()
        pos = torch.arange(1, inputs.size(1) + 1, device=device).expand_as(targets)[valid]
        ctx = torch.bucketize(pos, ctx_edges, right=True) - 1
        ctx_nll += torch.bincount(ctx, weights=v, minlength=len(CONTEXT_BINS))
        ctx_n += torch.bincount(ctx, minlength=len(CONTEXT_BINS)).double()
        trace = model.last_trace[0]
        chunk_lengths += chunk_length_counts(trace.chunks, valid).double()
        for key, value in boundary_behaviour(inputs, trace.ends, valid).items():
            behaviour[key] = behaviour.get(key, 0) + value
        p = trace.p[valid]
        fired = p > 0.5
        behaviour["p_end_sum"] = behaviour.get("p_end_sum", 0) + p[fired].double().sum()
        behaviour["p_rest_sum"] = behaviour.get("p_rest_sum", 0) + p[~fired].double().sum()
        behaviour["fired"] = behaviour.get("fired", 0) + fired.sum()
        behaviour["rest"] = behaviour.get("rest", 0) + (~fired).sum()
        behaviour["dropped"] = behaviour.get("dropped", 0) + (trace.natural & ~trace.ends).sum()
        for r in range(rows):
            if start + r in sample_rows:
                idx = valid[r].nonzero().flatten()
                keep = torch.zeros_like(valid[r])
                keep[idx[len(idx) // 4 : len(idx) // 4 + SAMPLE_BYTES]] = True
                samples.append(render_patches(inputs[r].cpu(), trace.ends[r].cpu(), keep.cpu()))
    out = {"bpb": total.item() / LN2 / panel.scored_bytes}
    per_byte = (elements / chunks.clamp(min=1)).cumprod(0).tolist()
    for s, bytes_per_chunk in enumerate(per_byte):
        out[f"s{s}_bytes_per_chunk"] = bytes_per_chunk
    if not diagnostics:
        return out
    for i, name in enumerate(BYTE_CLASSES):
        out[f"class_{name}_bpb"] = (cls_nll[i] / cls_n[i]).item() / LN2 if cls_n[i] > 0 else None
        out[f"class_{name}_share"] = (cls_nll[i] / total).item()
    for i, lo in enumerate(CONTEXT_BINS):
        out[f"ctx_{lo}_bpb"] = (ctx_nll[i] / ctx_n[i]).item() / LN2 if ctx_n[i] > 0 else None
    ends = max(behaviour["ends"].item(), 1)
    for key in ("on_space", "after_space", "before_space", "splits_utf8"):
        out[f"boundary_{key}_fraction"] = behaviour[key].item() / ends
    # Rates to compare: firing inside a character against firing anywhere, and
    # on a document's first byte (blog: usually unforced) against a row's first.
    out["boundary_end_rate"] = behaviour["ends"].item() / max(behaviour["positions"].item(), 1)
    out["boundary_end_rate_mid_character"] = behaviour["splits_utf8"].item() / max(behaviour["mid_character"].item(), 1)
    out["boundary_end_rate_after_eot"] = behaviour["ends_after_eot"].item() / max(behaviour["after_eot"].item(), 1)
    out["boundary_row_start_fires"] = behaviour["first_byte_fires"].item() / behaviour["rows"].item()
    out["p_given_end"] = behaviour["p_end_sum"].item() / max(behaviour["fired"].item(), 1)
    out["p_given_rest"] = behaviour["p_rest_sum"].item() / max(behaviour["rest"].item(), 1)
    out["dropped_end_fraction"] = behaviour["dropped"].item() / max(behaviour["fired"].item(), 1)
    share = chunk_lengths.cumsum(0) / chunk_lengths.sum().clamp(min=1)
    for q in (0.5, 0.9, 0.99):
        out[f"chunk_length_p{round(q * 100)}"] = torch.searchsorted(share, q).item()
    out["samples"] = "\n\n".join(samples)
    return out


def random_ends_at(rate: float, confidence: float, generator: torch.Generator):
    """A diagnostic `boundaries`: ends independent of the data at ``rate``, with
    the p a real boundary has. Keeping the router's own p would hand the random
    ends the low weights of non-boundaries and shrink the chunks they carry, so
    the baseline would lose on magnitude rather than on placement."""

    def boundaries(p: Tensor) -> Tensor:
        ends = (torch.rand(p.shape, device=p.device, generator=generator) < rate) | (p == 1)
        return torch.where(ends, confidence, 1 - confidence).to(p)

    return boundaries


class HNetFamily:
    key = "hnet"
    version = 1

    def add_arguments(self, p: argparse.ArgumentParser) -> None:
        p.add_argument("--variant", required=True, choices=sorted(VARIANTS))
        p.add_argument("--ratio-weight", type=float, default=None, help="override the variant's ratio-loss weight")

    def finalize_args(self, args: argparse.Namespace) -> None:
        args.seq_len = args.seq_len or 8192
        args.rows_per_step = args.rows_per_step or 216
        args.microbatch = args.microbatch or 12

    def config(self, args: argparse.Namespace) -> HNetConfig:
        config = replace(VARIANTS[args.variant], seq_len=args.seq_len)
        if args.ratio_weight is not None:
            config = replace(config, ratio_weight=args.ratio_weight)
        return config

    def build(self, config: HNetConfig) -> nn.Module:
        return build_model(config)

    def initialize(self, model: nn.Module, seed: int) -> None:
        initialize(model, seed)

    def partition(self, model: HNet, args: argparse.Namespace) -> Partition:
        scales = stage_lr_scales(model.config, model.config.lr_mode)

        def lr_scale(name: str) -> float:
            if name.startswith("stages."):
                return scales[int(name.split(".")[1])]
            if name.startswith("main."):
                return scales[-1]
            return scales[0]  # embeddings and head, as upstream's stage 0

        return Partition(lookup_tables(model), direct_outputs(model), lr_scale)

    def compile(self, model: HNet) -> nn.Module:
        model.compile_parts()
        return model

    def arrange_step(self, model: HNet, inputs: Tensor, targets: Tensor, microbatch: int) -> tuple[Tensor, Tensor, list[dict]]:
        # The same precision as the forward, whose decisions it predicts.
        with torch.autocast("cuda", dtype=torch.bfloat16):
            order, step_rates = model.plan_step(inputs, targets, microbatch)
        return inputs[order], targets[order], [{"step_rates": rates} for rates in step_rates]

    def data(self, args: argparse.Namespace) -> DataPlan:
        _, info = _reference_validation(args.seq_len)
        return DataPlan(
            stream=hdata.ContiguousStream(hdata.BYTE_DATA, args.rows_per_step, args.seq_len),
            identity=hdata.data_identity("byte"),
            validation=info,
        )

    def prepare_eval(self, model: HNet, args: argparse.Namespace) -> Panels:
        val, _ = _reference_validation(args.seq_len)
        extras = [hdata.reference_validation("byte", args.seq_len, aligned=False)[0], *hdata.domain_validation(args.seq_len)]
        model.prepare("cuda", lengths=(val.inputs.size(1),))
        return Panels(val, extras)

    def evaluate(self, compiled, model: HNet, panels: Panels, args, diagnostics: bool, final: bool) -> dict:
        micro = args.eval_microbatch
        result = evaluate_panel(compiled, panels.val, micro, diagnostics)
        result |= chunk_probe(compiled, model, panels.val.inputs, micro)
        if not diagnostics:
            return result
        # A knock-out the decoder never trained with: an upper bound on what
        # the inner network contributes, not a matched ablation.
        result["global_ablated_bpb"] = evaluate_panel(compiled, panels.val, micro, ablate_global=True)["bpb"]
        result["global_contribution_bpb"] = result["global_ablated_bpb"] - result["bpb"]
        # Is the router placing chunks well? The same weights with data-blind
        # ends at its realized rate.
        generator = torch.Generator(device="cuda").manual_seed(0)
        rate = 1 / result["s0_bytes_per_chunk"]
        confidence = max(result["p_given_end"], 0.5 + 1e-3)
        random = evaluate_panel(compiled, panels.val, micro, boundaries=random_ends_at(rate, confidence, generator))
        result["random_ends_bpb"] = random["bpb"]
        # With string memory, random ends also spell strings its tables never saw,
        # so this mixes placement with table coverage, and the knock-out above also
        # silences the memory's readout, which reads the inner state.
        result["random_minus_router_bpb"] = random["bpb"] - result["bpb"]
        result |= router_context(model, panels.val.inputs, panels.val.targets, micro)
        for extra in panels.extras:
            result[f"{extra.name}_bpb"] = evaluate_panel(compiled, extra, micro)["bpb"]
        return result

    def parameter_report(self, model: HNet) -> dict[str, int]:
        return parameter_report(model)

    def flops_per_atom(self, model: HNet, config: HNetConfig) -> dict[str, float]:
        return flops_per_byte(model)

    def component_timing(self, model: HNet, inputs: Tensor, targets: Tensor, repeats: int = 5) -> dict:
        """Forward+backward milliseconds of each compiled part, replayed on the
        arguments and at the capacities this microbatch really gave it, and of the
        whole microbatch; `ms_other` is what no part accounts for."""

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

        def whole() -> None:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                nll, aux = model(inputs, targets)
            (nll.sum() + model.aux_scale * aux.sum()).backward()

        def replay(fn, args) -> None:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = fn(*args)
            outs = out if isinstance(out, tuple) else (out,)
            sum(o.float().square().mean() for o in outs if isinstance(o, Tensor) and o.requires_grad).backward()

        calls: dict[tuple, tuple] = {}
        part = model.part

        def recording(key: tuple, length: int, default):
            fn = part(key, length, default)

            def run(*args):
                # Keeping each argument's requires_grad keeps the replay on the same graph.
                calls[key] = (fn, tuple(a.detach().requires_grad_(a.requires_grad) if isinstance(a, Tensor) else a for a in args))
                return fn(*args)

            return run

        collect_stats = model.collect_stats
        model.collect_stats = False
        model.part = recording
        try:
            whole()
        finally:
            del model.part
        total = timed(whole)
        out = {"ms_" + "_".join(map(str, key)): timed(lambda: replay(*call)) for key, call in calls.items()}
        model.collect_stats = collect_stats
        model.zero_grad(set_to_none=True)
        return {"ms_total": total, "ms_other": total - sum(out.values()), **out}
