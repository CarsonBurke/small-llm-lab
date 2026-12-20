"""The `hnet3` pretraining family: flags, data, evaluation, and router gradient-share telemetry."""

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass, replace
from functools import cache

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from pretraining.engine import data as hdata
from pretraining.engine.bytes import BYTE_CLASSES, CONTEXT_BINS, byte_classes, render_patches
from pretraining.engine.family import DataPlan, Partition
from pretraining.engine.layers import softcap
from pretraining.hnet.context import chunk_probe, router_context
from pretraining.hnet.family import boundary_behaviour, random_ends_at
from pretraining.hnet3.model import (
    BYTE_EOT,
    BYTE_VOCAB,
    HNet3,
    HNet3Config,
    build_model,
    direct_outputs,
    flops_per_byte,
    initialize,
    lookup_tables,
    parameter_report,
    stage_lr_scales,
)
from pretraining.hnet3.variants import VARIANTS

LN2 = math.log(2)
SAMPLE_BYTES = 600
CHUNK_LENGTH_BINS = 257


@cache
def _reference_validation(seq_len: int) -> tuple[hdata.EvalSet, dict]:
    return hdata.reference_validation("byte", seq_len)


def chunk_length_counts_from_ends(ends: Tensor, valid: Tensor) -> Tensor:
    """Distribution of chunk lengths (bytes) over scored positions."""
    B, L = ends.shape
    t = torch.arange(L, device=ends.device).expand(B, -1)
    end_pos = torch.where(ends, t, -1)
    prev_end = torch.cat([end_pos.new_full((B, 1), -1), end_pos[:, :-1]], dim=1).cummax(1).values
    lengths = (t - prev_end)[ends & valid]
    if lengths.numel() == 0:
        return torch.zeros(CHUNK_LENGTH_BINS, device=ends.device, dtype=torch.long)
    return torch.bincount(lengths.clamp(max=CHUNK_LENGTH_BINS - 1), minlength=CHUNK_LENGTH_BINS)


@dataclass
class Panels:
    val: hdata.EvalSet
    extras: list[hdata.EvalSet]


def router_gradient_shares(model: HNet3, inputs: Tensor, targets: Tensor) -> dict[str, float]:
    """Exact decomposition of Stage-0 router gradients into Soft-Chunk Pooling,
    Dechunk EMA, and Compression Budget (CLAUDE.md optimizer telemetry)."""
    was_training = model.training
    was_compile = model._compile
    was_stats = model.collect_stats
    model.eval()
    model._compile = False
    model.collect_stats = False
    model.zero_grad(set_to_none=True)
    router_params = [p for p in model.stages[0].router.parameters() if p.requires_grad]

    def flat_grad(loss: Tensor) -> Tensor:
        grads = torch.autograd.grad(loss, router_params, retain_graph=True, allow_unused=True)
        return torch.cat([(g.float().flatten() if g is not None else p.new_zeros(p.numel(), dtype=torch.float32)) for g, p in zip(grads, router_params)])

    try:
        with torch.enable_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            B, T = inputs.shape
            valid = targets >= 0
            doc_starts = torch.zeros_like(inputs, dtype=torch.bool)
            doc_starts[:, 0] = True
            if T > 1:
                doc_starts[:, 1:] = (inputs[:, :-1] == 256) & (inputs[:, 1:] != 256)
            x = model.embed(inputs)
            stage = model.stages[0]
            h = stage.encoder(x, model.window_mask_for(stage.encoder, T, x.device))
            p = torch.sigmoid(stage.router(h, doc_starts))
            # Split p into 3 separate leaf-attached paths via identity taps:
            # p_pool -> RotarySoftChunkPool; p_ema -> packed_ema_chunks; p_comp -> compression loss
            p_pool = p.detach().requires_grad_(True)
            p_ema = p.detach().requires_grad_(True)
            p_comp = p.detach().requires_grad_(True)

            from pretraining.engine.layers import block_prefix_hash, hash_bucket
            from pretraining.hnet3.model import deadband_compression_loss, pack_chunks, packed_ema_chunks, build_doc_block_mask

            comp_raw = deadband_compression_loss(
                p_comp, valid, stage.config.target, model.config.ratio_deadband,
                mode=model.config.ratio_mode, rate_lambda=model.config.rate_lambda,
                progress=model._train_progress,
                rd_warmup_frac=model.config.rd_warmup_frac,
                rd_ramp_frac=model.config.rd_ramp_frac,
            )
            pure_rd = (
                model.config.ratio_mode in ("lagrangian", "rd_ramp")
                or (model.config.ratio_mode == "rd_after_warmup" and model._train_progress >= model.config.rd_warmup_frac)
            )
            comp = (comp_raw if pure_rd else model.config.ratio_weight * comp_raw) * valid.float().sum()
            voi_use_head = (
                model.config.voi_mode == "regress"
                and stage.voi_head is not None
                and (model._train_progress >= model.config.voi_warmup_frac or bool(model.voi_active_flag.item()))
            )
            if voi_use_head:
                from pretraining.hnet3.voi import compute_causal_dt
                if model.config.voi_real_dt:
                    with torch.no_grad():
                        v0 = stage.voi_head(h, doc_starts, None)
                        prev_m = torch.zeros_like(doc_starts)
                        if T > 1:
                            prev_m[:, 1:] = v0[:, :-1] > model.config.voi_lambda
                        dt_s = compute_causal_dt(prev_m, doc_starts)
                else:
                    pool_d = torch.sigmoid(stage.pool_gate(h).float().squeeze(-1)).detach() if stage.pool_gate is not None else p.detach()
                    prev_m = torch.zeros_like(doc_starts)
                    if T > 1:
                        prev_m[:, 1:] = pool_d[:, :-1] > 0.5
                    dt_s = compute_causal_dt(prev_m, doc_starts) if stage.pool_gate is not None else None
                nat = stage.voi_head(h, doc_starts, dt_s).detach() > model.config.voi_lambda
                ends = nat & (nat.long().cumsum(1) <= model.stage_slots(0, T))
            else:
                ends = (p.detach() > 0.5) & ((p.detach() > 0.5).long().cumsum(1) <= model.stage_slots(0, T))
            pool_in = torch.sigmoid(stage.pool_gate(h).float().squeeze(-1)) if stage.pool_gate is not None else p_pool
            pooled = stage.pool(h, pool_in, doc_starts)
            layout = pack_chunks(ends, doc_starts, B * model.stage_slots(0, T))
            selected = pooled.flatten(0, 1)[layout.end_pos].unsqueeze(0) * layout.valid_slot[None, :, None].type_as(pooled)
            lifted = stage.lift(selected)
            prefix_ids = None
            prev_ids = None
            if model.chunk_memory is not None or model.chunk_trie is not None:
                with torch.no_grad():
                    seg_ends = ends | (inputs == 256)
                    strings = block_prefix_hash(inputs, seg_ends, model.powers_for(T, inputs.device))
                if model.chunk_memory is not None:
                    c_ids = model.chunk_memory.ids_from_strings(strings.flatten()[layout.end_pos], layout.valid_slot)
                    lifted = model.chunk_memory(lifted, c_ids)
                if model.chunk_trie is not None:
                    prefix_ids = torch.where(seg_ends, strings.new_zeros(()), hash_bucket(strings, model.chunk_trie.bits))
                    if model.chunk_trie.prev_out is not None:
                        prev_ids = torch.where(
                            seg_ends & (inputs != 256),
                            hash_bucket(strings, model.chunk_trie.prev_bits),
                            strings.new_zeros(()),
                        )
            if len(model.stages) == 1:
                use_fa4 = model.main.use_fa4 and lifted.is_cuda
                mg = build_doc_block_mask(layout.chunk_doc_id) if (model.main.has_global and not use_fa4) else None
                z_inner = model.main(
                    lifted, None, mg, layout.cu_seqlens, layout.cu_seqlens_cpu, layout.pos_in_doc,
                    layout.cu_seqlens_i32,
                )
                if model.pkm is not None:
                    z_inner = model.pkm(z_inner, layout.valid_slot)
            else:
                z_inner, _, _ = model._run_stage(
                    1, lifted, layout.valid_slot.unsqueeze(0), layout.is_seg_start.unsqueeze(0),
                    inputs, T, B, False, None, layout.cu_seqlens, layout.cu_seqlens_cpu, layout.pos_in_doc, layout.chunk_doc_id,
                    layout.cu_seqlens_i32,
                )
            ema_p = torch.sigmoid(stage.ema_gate(h).float().squeeze(-1)) if stage.ema_gate is not None else p_ema
            weight = torch.where(layout.valid_slot, ema_p.flatten()[layout.end_pos], p_ema.new_ones(layout.capacity)).unsqueeze(0)
            z_ema = packed_ema_chunks(z_inner, weight, layout.is_seg_start, stage.start)
            table = torch.cat([stage.start.type_as(z_ema).view(1, 1, -1), z_ema], dim=1).squeeze(0)
            routed = stage.route_norm(table[layout.route_flat].view(B, T, -1))
            out = stage.decoder(h + stage.skip_proj(h), routed, model.window_mask_for(stage.decoder, T, x.device))
            nll = model.readout(out, targets, routed, inputs, prefix_ids, None, prev_ids).sum()

        if stage.pool_gate is not None:
            dp_pool = torch.zeros_like(p_pool)
        else:
            dp_pool, = torch.autograd.grad(nll, (p_pool,), retain_graph=True)
        if stage.ema_gate is not None:
            dp_ema = torch.zeros_like(p_ema)
        else:
            dp_ema, = torch.autograd.grad(nll, (p_ema,), retain_graph=True)
        if model.config.voi_weight > 0 and model.config.voi_mode in ("none", "nextlat") and model.nextlat_head is not None and layout.capacity >= 3:
            with torch.no_grad():
                flat_in = inputs.flatten()
                flat_v = valid.flatten()
                BL = flat_in.numel()
                pos = layout.end_pos[1:] + 1
                same_doc = layout.valid_slot[:-1] & layout.valid_slot[1:] & (layout.chunk_doc_id[:-1] == layout.chunk_doc_id[1:])
                same_next = torch.zeros_like(same_doc)
                same_next[:-1] = layout.valid_slot[1:-1] & layout.valid_slot[2:] & (layout.chunk_doc_id[1:-1] == layout.chunk_doc_id[2:])
                tgt_b = flat_in[pos.clamp(max=BL - 1)]
                has_next = (pos < BL) & flat_v[layout.end_pos[1:].clamp(max=BL - 1)] & (tgt_b != BYTE_EOT) & (tgt_b >= 0) & (tgt_b < BYTE_VOCAB) & same_doc & same_next
                tgt_b = torch.where(has_next, tgt_b, tgt_b.new_full((), -100))
                z_k = z_inner[0, :-1].detach()
                z_kp1 = z_inner[0, 1:].detach()
                nll_skip = F.cross_entropy(softcap(model.nextlat_head(z_k).float()), tgt_b, reduction="none", ignore_index=-100)
                nll_upd = F.cross_entropy(softcap(model.nextlat_head(z_kp1).float()), tgt_b, reduction="none", ignore_index=-100)
                voi = nll_skip - nll_upd
                tau_raw = model.voi_tau.float()
                active = ((tau_raw - 0.05) / 0.05).clamp(0.0, 1.0)
                tau = tau_raw.clamp(0.0, model.config.voi_tau_cap)
                waste = active * F.relu(tau - voi) * (has_next & torch.isfinite(voi)).float()
            comp = comp + model.config.voi_weight * (waste * p_comp.flatten()[layout.end_pos[1:]].float()).sum()
        if model.config.voi_mode == "regress" and model._train_progress >= model.config.voi_warmup_frac:
            dp_comp = torch.zeros_like(p_comp)
        else:
            dp_comp, = torch.autograd.grad(comp, (p_comp,), retain_graph=True)

        g_pool = flat_grad((p * dp_pool.detach()).sum())
        g_ema = flat_grad((p * dp_ema.detach()).sum())
        g_comp = flat_grad((p * dp_comp.detach()).sum())
        g_tot = g_pool + g_ema + g_comp

        np_ = g_pool.norm().item()
        ne_ = g_ema.norm().item()
        nc_ = g_comp.norm().item()
        nt_ = max(g_tot.norm().item(), 1e-12)
        cos_pe = (g_pool @ g_ema).item() / max(np_ * ne_, 1e-12)
        # Also verify non-boundary positions receive active pooling gradient
        non_end = (~ends) & valid
        dp_pool_non_end = dp_pool.detach().float().abs()[non_end].mean().item() if non_end.any() else 0.0
        dp_pool_end = dp_pool.detach().float().abs()[ends & valid].mean().item() if (ends & valid).any() else 0.0
        return {
            "router_grad_pool_share": np_ / nt_,
            "router_grad_ema_share": ne_ / nt_,
            "router_grad_comp_share": nc_ / nt_,
            "router_grad_pool_ema_cos": cos_pe,
            "router_dp_pool_non_end": dp_pool_non_end,
            "router_dp_pool_end": dp_pool_end,
        }
    finally:
        model._compile = was_compile
        model.collect_stats = was_stats
        model.zero_grad(set_to_none=True)
        if was_training:
            model.train()


@torch.no_grad()
def evaluate_panel(compiled, panel: hdata.EvalSet, microbatch: int, diagnostics: bool = False, **kwargs) -> dict:
    device = "cuda"
    model: HNet3 = compiled
    total = torch.zeros((), device=device, dtype=torch.float64)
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
        if rows < microbatch:
            pad = microbatch - rows
            inputs = torch.cat([inputs, inputs[:1].expand(pad, -1)])
            targets = torch.cat([targets, torch.full_like(targets[:1], -100).expand(pad, -1)])
        with torch.autocast("cuda", dtype=torch.bfloat16):
            nll, _ = compiled(inputs, targets, **kwargs)
        valid = targets >= 0
        nll = torch.where(valid, nll.double(), 0.0)
        if not bool(torch.isfinite(nll).all()):
            tr = model.last_trace[0] if model.last_trace else None
            print(
                f"EVAL_NAN panel={panel.name} start={start} rows={rows} "
                f"cap={tr.capacity if tr else None} chunks={tr.total_chunks if tr else None} "
                f"n_nan={(~torch.isfinite(nll)).sum().item()} n_valid={valid.sum().item()}",
                flush=True,
            )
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
        chunk_lengths += chunk_length_counts_from_ends(trace.ends, valid).double()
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
    for s, bpc in enumerate(per_byte):
        out[f"s{s}_bytes_per_chunk"] = bpc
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


class HNet3Family:
    key = "hnet3"
    version = 1

    def __init__(self) -> None:
        self._step_idx = 0
        self._total_steps = 1

    def add_arguments(self, p: argparse.ArgumentParser) -> None:
        p.add_argument("--variant", required=True, choices=sorted(VARIANTS))
        p.add_argument("--ratio-weight", type=float, default=None, help="override compression budget weight")
        p.add_argument("--gumbel-tau", type=float, default=None, help="override initial Gumbel exploration tau")

    def finalize_args(self, args: argparse.Namespace) -> None:
        args.seq_len = args.seq_len or 8192
        args.rows_per_step = args.rows_per_step or 216
        args.microbatch = args.microbatch or 12
        self._total_steps = max(1, int(args.step_budget or args.steps or args.schedule_steps))

    def config(self, args: argparse.Namespace) -> HNet3Config:
        cfg = replace(VARIANTS[args.variant], seq_len=args.seq_len)
        if args.ratio_weight is not None:
            cfg = replace(cfg, ratio_weight=args.ratio_weight)
        if args.gumbel_tau is not None:
            cfg = replace(cfg, gumbel_tau=args.gumbel_tau)
        return cfg

    def build(self, config: HNet3Config) -> nn.Module:
        return build_model(config)

    def initialize(self, model: nn.Module, seed: int) -> None:
        initialize(model, seed)

    def partition(self, model: HNet3, args: argparse.Namespace) -> Partition:
        scales = stage_lr_scales(model.config, model.config.lr_mode)

        def lr_scale(name: str) -> float:
            if name.startswith("stages."):
                return scales[int(name.split(".")[1])]
            if name.startswith(("main.", "pkm.", "mid_pkm.", "chunk_memory.", "nextlat_", "chunk_infonce_")):
                return scales[-1]
            return scales[0]

        return Partition(lookup_tables(model), direct_outputs(model), lr_scale)

    def compile(self, model: HNet3) -> nn.Module:
        model.compile_parts()
        return model

    def arrange_step(self, model: HNet3, inputs: Tensor, targets: Tensor, microbatch: int) -> tuple[Tensor, Tensor, list[dict]]:
        """Packed cu_seqlens needs no row sorting and no extra encoder pass!
        Updates annealed router schedules once per step."""
        model.set_progress(self._step_idx / self._total_steps)
        self._step_idx += 1
        accum = inputs.size(0) // microbatch
        return inputs, targets, [{} for _ in range(accum)]

    def data(self, args: argparse.Namespace) -> DataPlan:
        _, info = _reference_validation(args.seq_len)
        return DataPlan(
            stream=hdata.ContiguousStream(hdata.BYTE_DATA, args.rows_per_step, args.seq_len),
            identity=hdata.data_identity("byte"),
            validation=info,
        )

    def prepare_eval(self, model: HNet3, args: argparse.Namespace) -> Panels:
        val, _ = _reference_validation(args.seq_len)
        extras = [hdata.reference_validation("byte", args.seq_len, aligned=False)[0], *hdata.domain_validation(args.seq_len)]
        model.prepare("cuda", lengths=(val.inputs.size(1),))
        return Panels(val, extras)

    def evaluate(self, compiled, model: HNet3, panels: Panels, args, diagnostics: bool, final: bool) -> dict:
        micro = args.eval_microbatch
        result = evaluate_panel(compiled, panels.val, micro, diagnostics)
        if not diagnostics:
            return result
        result["global_ablated_bpb"] = evaluate_panel(compiled, panels.val, micro, ablate_global=True)["bpb"]
        result["global_contribution_bpb"] = result["global_ablated_bpb"] - result["bpb"]
        generator = torch.Generator(device="cuda").manual_seed(0)
        rate = 1.0 / max(result["s0_bytes_per_chunk"], 1.01)
        confidence = max(result["p_given_end"], 0.5 + 1e-3)
        random_eval = evaluate_panel(compiled, panels.val, micro, boundaries=random_ends_at(rate, confidence, generator))
        result["random_ends_bpb"] = random_eval["bpb"]
        result["random_minus_router_bpb"] = random_eval["bpb"] - result["bpb"]
        # Exact router gradient-share decomposition on a short slice (eager flex-attn safe)
        probe_len = min(2048, panels.val.inputs.size(1))
        probe_in = panels.val.inputs[: min(2, micro), :probe_len].cuda()
        probe_tg = panels.val.targets[: min(2, micro), :probe_len].cuda()
        result |= router_gradient_shares(model, probe_in, probe_tg)
        result |= router_context(model, panels.val.inputs, panels.val.targets, micro)
        for extra in panels.extras:
            result[f"{extra.name}_bpb"] = evaluate_panel(compiled, extra, micro)["bpb"]
        return result

    def parameter_report(self, model: HNet3) -> dict[str, int]:
        return parameter_report(model)

    def flops_per_atom(self, model: HNet3, config: HNet3Config) -> dict[str, float]:
        return flops_per_byte(model)

    def component_timing(self, model: HNet3, inputs: Tensor, targets: Tensor, repeats: int = 5) -> dict:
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
