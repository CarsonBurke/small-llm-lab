"""Zero-training exact counterfactual VoI diagnostic on `hnet3_g1_hybrid_s2000`.

Measures exact 1-flip-per-document counterfactual Value-of-Information:
    VoI_t = D_doc(e_t=0, e_{-t}) - D_doc(e_t=1, e_{-t})
through the FULL real pipeline (pool -> pack -> lift -> chunk_memory -> main ->
ema -> route_norm -> decoder -> readout) on real validation domains and
synthetic reasoning sequences (`basic_addition`, `basic_repeated_word`).

Compares:
1. True VoI distributions for fired (e=1) vs unfired (e=0) bytes per domain.
2. Horizon truncation & bf16-vs-fp32 numerical SNR across H in {1, 8, 32, 64, 256, full}.
3. Correlations of true VoI with:
   - current router probability p_t
   - analytical gradients (-dp_pool, -dp_ema, -(dp_pool + dp_ema))
   - local byte surprisal (nll_base[t+1])
   - encoder delta ||h_t - h_{t-1}||
   - bytes since last fire (dt)

Run via mlq (never directly on GPU):
    .venv/bin/python scripts/snapshot_submit.py --name hnet3_voi_diag --priority 1 -- \\
        .venv/bin/python scripts/diagnose_hnet3_voi.py
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
from dataclasses import replace

import torch
import torch.nn.functional as F

import pretraining.engine.data as hdata
from pretraining.hnet3.model import (
    BYTE_EOT,
    HNet3,
    block_prefix_hash,
    build_doc_block_mask,
    build_model,
    hash_bucket,
    pack_chunks,
    packed_ema_chunks,
    raw_ngram_hashes,
)
from pretraining.hnet3.variants import VARIANTS


def _make_doc_starts(inputs: torch.Tensor) -> torch.Tensor:
    ds = torch.zeros_like(inputs, dtype=torch.bool)
    ds[:, 0] = True
    if inputs.size(1) > 1:
        ds[:, 1:] = (inputs[:, :-1] == BYTE_EOT) & (inputs[:, 1:] != BYTE_EOT)
    return ds


def _run_from_h(
    model: HNet3,
    h: torch.Tensor,
    p_soft: torch.Tensor,
    ends: torch.Tensor,
    inputs: torch.Tensor,
    targets: torch.Tensor,
    doc_starts: torch.Tensor,
    raw_hashes: torch.Tensor | None,
    p_ema_override: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run pool -> pack -> lift -> chunk_mem -> main -> ema -> decoder -> readout."""
    stage = model.stages[0]
    B, L, _ = h.shape
    pooled = stage.pool(h, p_soft, doc_starts)
    layout = pack_chunks(ends, doc_starts, B * L)
    selected = pooled.flatten(0, 1)[layout.end_pos].unsqueeze(0)
    selected = selected * layout.valid_slot[None, :, None].type_as(selected)
    lifted = stage.lift(selected)

    prefix_ids = None
    prev_ids = None
    if model.chunk_memory is not None or model.chunk_trie is not None:
        with torch.no_grad():
            seg_ends = ends | (inputs == BYTE_EOT)
            strings = block_prefix_hash(inputs, seg_ends, model.powers_for(L, inputs.device))
        if model.chunk_memory is not None:
            chunk_ids = model.chunk_memory.ids_from_strings(strings.flatten()[layout.end_pos], layout.valid_slot)
            lifted = model.chunk_memory(lifted, chunk_ids)
        if model.chunk_trie is not None:
            prefix_ids = torch.where(seg_ends, strings.new_zeros(()), hash_bucket(strings, model.chunk_trie.bits))
            if model.chunk_trie.prev_out is not None:
                prev_ids = torch.where(
                    seg_ends & (inputs != BYTE_EOT),
                    hash_bucket(strings, model.chunk_trie.prev_bits),
                    strings.new_zeros(()),
                )

    main_local = build_doc_block_mask(layout.chunk_doc_id, window=model.main.window) if model.main.windowed else None
    main_global = build_doc_block_mask(layout.chunk_doc_id) if model.main.has_global else None
    z_inner = model.main(
        lifted, main_local, main_global,
        layout.cu_seqlens, layout.cu_seqlens_cpu, layout.pos_in_doc, layout.cu_seqlens_i32,
    )
    if model.pkm is not None:
        z_inner = model.pkm(z_inner, layout.valid_slot)

    ema_p = p_soft if p_ema_override is None else p_ema_override
    weight = torch.where(layout.valid_slot, ema_p.flatten()[layout.end_pos], ema_p.new_ones(layout.capacity)).unsqueeze(0)
    z_ema = packed_ema_chunks(z_inner, weight, layout.is_seg_start, stage.start)
    table = torch.cat([stage.start.type_as(z_ema).view(1, 1, -1), z_ema], dim=1).squeeze(0)
    routed = stage.route_norm(table[layout.route_flat].view(B, L, -1))
    dec_in = h + stage.skip_proj(h)
    dec_local = model.window_mask_for(stage.decoder, L, h.device)
    out = stage.decoder(dec_in, routed, dec_local, None, None, None, None)
    nll = model.readout(out, targets, routed, inputs, prefix_ids, raw_hashes, prev_ids)
    return nll, layout.route_flat


def _pearson(x: torch.Tensor, y: torch.Tensor) -> float:
    if x.numel() < 3:
        return float("nan")
    xm = x - x.mean()
    ym = y - y.mean()
    den = xm.norm() * ym.norm()
    return float((xm @ ym) / den) if den > 1e-12 else float("nan")


def _spearman(x: torch.Tensor, y: torch.Tensor) -> float:
    if x.numel() < 3:
        return float("nan")
    rx = torch.argsort(torch.argsort(x)).float()
    ry = torch.argsort(torch.argsort(y)).float()
    return _pearson(rx, ry)


def _synthetic_panels(seq_len: int) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    # 1. basic_addition
    add_lines = []
    rng = torch.Generator().manual_seed(0)
    for _ in range(128):
        a = int(torch.randint(10, 999, (), generator=rng))
        b = int(torch.randint(10, 999, (), generator=rng))
        add_lines.append(f"{a} + {b} = {a + b}\n")
    add_bytes = "".join(add_lines).encode("utf-8")[:seq_len]
    add_t = torch.tensor(list(add_bytes), dtype=torch.long)
    # 2. basic_repeated_word
    rep_bytes = ("the quick brown fox jumps over the lazy dog. " * 200).encode("utf-8")[:seq_len]
    rep_t = torch.tensor(list(rep_bytes), dtype=torch.long)

    def pack(t: torch.Tensor):
        x = t[:-1].unsqueeze(0)
        y = t[1:].unsqueeze(0)
        return x, y

    return {
        "syn_addition": pack(add_t),
        "syn_repeat": pack(rep_t),
    }


def _compute_dt(ends: torch.Tensor, doc_starts: torch.Tensor) -> torch.Tensor:
    B, L = ends.shape
    dt = torch.zeros(B, L, dtype=torch.float32, device=ends.device)
    for b in range(B):
        last = 0
        for t in range(L):
            if doc_starts[b, t]:
                last = t
            dt[b, t] = float(t - last)
            if ends[b, t]:
                last = t
    return dt


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="ablation_results/hnet3_g1_hybrid_s2000/final_model.pt")
    ap.add_argument("--variant", default="g1_hybrid")
    ap.add_argument("--seq-len", type=int, default=2048)
    ap.add_argument("--probes-per-panel", type=int, default=24)
    ap.add_argument("--out", default="ablation_results/hnet3_voi_diag/summary.json")
    args = ap.parse_args()

    device = torch.device("cuda")
    cfg = replace(VARIANTS[args.variant], seq_len=args.seq_len)
    model = build_model(cfg).to(device)
    ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
    sd = ckpt.get("model", ckpt) if isinstance(ckpt, dict) else ckpt
    model.load_state_dict(sd, strict=True)
    model.eval()
    model.prepare(device, lengths=(args.seq_len, args.seq_len - 1))

    panels: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    for p in hdata.domain_validation(args.seq_len):
        panels[p.name] = (p.inputs[:4], p.targets[:4])
    panels |= _synthetic_panels(min(args.seq_len, 1024))

    horizons = (1, 8, 32, 64, 256, "full")
    summary: dict[str, dict] = {}
    gen = torch.Generator(device=device).manual_seed(42)

    for name, (in_cpu, tg_cpu) in panels.items():
        # Take 1 row at a time for exact zero-cross-doc-interference single-flip probes.
        n_rows = in_cpu.size(0)
        records = []
        for r in range(n_rows):
            x = in_cpu[r : r + 1].to(device)
            y = tg_cpu[r : r + 1].to(device)
            L = x.size(1)
            ds = _make_doc_starts(x)
            rh = raw_ngram_hashes(x, model._max_ngram_order) if model._max_ngram_order > 0 else None
            # Base forward + exact analytical dp_pool, dp_ema (in fp32 for noise-free baseline)
            stage = model.stages[0]
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                emb = model.embed(x, rh)
                h = stage.encoder(emb, model.window_mask_for(stage.encoder, L, device), None, None, None, None, None)
                logits = stage.router(h, ds)
                p = torch.sigmoid(logits)
                ends = p > 0.5
                nll_bf16, _ = _run_from_h(model, h, p, ends, x, y, ds, rh)
            with torch.no_grad():
                nll_fp32, _ = _run_from_h(model, h.float(), p.float(), ends, x, y, ds, rh)

            # Analytical gradients d(NLL)/dp_pool and d(NLL)/dp_ema (fp32 autograd)
            p_pool = p.detach().float().requires_grad_(True)
            p_ema = p.detach().float().requires_grad_(True)
            nll_grad, _ = _run_from_h(model, h.detach().float(), p_pool, ends, x, y, ds, rh, p_ema_override=p_ema)
            loss_sum = torch.where(y >= 0, nll_grad, 0.0).sum()
            dp_pool, dp_ema = torch.autograd.grad(loss_sum, (p_pool, p_ema))
            dp_pool = dp_pool.detach()
            dp_ema = dp_ema.detach()

            # Encoder delta & dt
            h_diff = torch.zeros(1, L, device=device)
            h_diff[:, 1:] = (h[:, 1:].float() - h[:, :-1].float()).norm(dim=-1)
            dt = _compute_dt(ends, ds)
            doc_id = ds.long().cumsum(-1)
            valid = y >= 0

            # Sample 50/50 fired and unfired valid positions within this row
            per_row = max(2, args.probes_per_panel // n_rows)
            fired_pos = (ends & valid & (torch.arange(L, device=device)[None, :] < L - 8)).nonzero(as_tuple=False)
            unfire_pos = ((~ends) & valid & (torch.arange(L, device=device)[None, :] < L - 8)).nonzero(as_tuple=False)
            n_f = min(per_row // 2, fired_pos.size(0))
            n_u = min(per_row - n_f, unfire_pos.size(0))
            picks = []
            if n_f > 0:
                idx = fired_pos[torch.randperm(fired_pos.size(0), generator=gen, device=device)[:n_f], 1].tolist()
                picks += [(int(t), True) for t in idx]
            if n_u > 0:
                idx = unfire_pos[torch.randperm(unfire_pos.size(0), generator=gen, device=device)[:n_u], 1].tolist()
                picks += [(int(t), False) for t in idx]

            for t, is_fired in picks:
                ends_cf = ends.clone()
                ends_cf[0, t] = not is_fired
                p_cf = p.detach().clone()
                p_cf[0, t] = 0.0 if is_fired else 1.0
                # Exact fp32 counterfactual
                with torch.no_grad():
                    nll_cf_fp32, _ = _run_from_h(model, h.float(), p_cf.float(), ends_cf, x, y, ds, rh)
                # Exact bf16 counterfactual (to measure bf16 tail noise!)
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                    nll_cf_bf16, _ = _run_from_h(model, h, p_cf, ends_cf, x, y, ds, rh)

                s = 1.0 if is_fired else -1.0  # +1: remove (cf=0, base=1); -1: insert (cf=1, base=0)
                same_doc_ahead = (doc_id[0] == doc_id[0, t]) & (torch.arange(L, device=device) >= t) & valid[0]
                diff_fp32 = s * torch.where(same_doc_ahead, nll_cf_fp32[0].float() - nll_fp32[0].float(), 0.0)
                diff_bf16 = s * torch.where(same_doc_ahead, nll_cf_bf16[0].float() - nll_bf16[0].float(), 0.0)
                rec = {
                    "fired": is_fired,
                    "p": float(p[0, t].item()),
                    "neg_dp_pool": float(-dp_pool[0, t].item()),
                    "neg_dp_ema": float(-dp_ema[0, t].item()),
                    "neg_dp_tot": float(-(dp_pool[0, t] + dp_ema[0, t]).item()),
                    "surprisal_t": float(nll_fp32[0, t].item()),
                    "h_delta": float(h_diff[0, t].item()),
                    "dt": float(dt[0, t].item()),
                }
                for H in horizons:
                    if H == "full":
                        v32 = float(diff_fp32[t:].sum().item())
                        v16 = float(diff_bf16[t:].sum().item())
                    else:
                        hi = min(L, t + int(H))
                        v32 = float(diff_fp32[t:hi].sum().item())
                        v16 = float(diff_bf16[t:hi].sum().item())
                    rec[f"voi_fp32_{H}"] = v32
                    rec[f"voi_bf16_{H}"] = v16
                records.append(rec)

        def col(k: str, mask=None) -> torch.Tensor:
            vals = [r[k] for r in records if mask is None or mask(r)]
            return torch.tensor(vals, dtype=torch.float32)

        vf = col("voi_fp32_full", lambda r: r["fired"])
        vu = col("voi_fp32_full", lambda r: not r["fired"])
        v_all = col("voi_fp32_full")
        v_64 = col("voi_fp32_64")
        snr_by_h = {}
        for H in horizons:
            a = col(f"voi_fp32_{H}")
            b = col(f"voi_bf16_{H}")
            err = (a - b).std().item() if a.numel() > 1 else 0.0
            sig = a.std().item() if a.numel() > 1 else 0.0
            snr_by_h[str(H)] = {"mean": round(a.mean().item(), 4), "std": round(sig, 4), "bf16_err_std": round(err, 4), "snr": round(sig / max(err, 1e-9), 2)}

        panel_summary = {
            "n_probes": len(records),
            "n_fire": int(vf.numel()),
            "n_unfire": int(vu.numel()),
            "voi_fire_mean": round(vf.mean().item(), 4) if vf.numel() else None,
            "voi_fire_median": round(vf.median().item(), 4) if vf.numel() else None,
            "voi_unfire_mean": round(vu.mean().item(), 4) if vu.numel() else None,
            "voi_unfire_median": round(vu.median().item(), 4) if vu.numel() else None,
            "corr_full": {
                k: {"pearson": round(_pearson(v_all, col(k)), 3), "spearman": round(_spearman(v_all, col(k)), 3)}
                for k in ("p", "neg_dp_pool", "neg_dp_ema", "neg_dp_tot", "surprisal_t", "h_delta", "dt")
            },
            "corr_h64": {
                k: {"pearson": round(_pearson(v_64, col(k)), 3), "spearman": round(_spearman(v_64, col(k)), 3)}
                for k in ("p", "neg_dp_pool", "neg_dp_ema", "neg_dp_tot", "surprisal_t", "h_delta", "dt")
            },
            "horizons": snr_by_h,
        }
        summary[name] = panel_summary
        print(f"\n=== {name} (n={len(records)}: fire={vf.numel()}, unfire={vu.numel()}) ===")
        print(f"  VoI(full): fire mean={panel_summary['voi_fire_mean']} med={panel_summary['voi_fire_median']} | "
              f"unfire mean={panel_summary['voi_unfire_mean']} med={panel_summary['voi_unfire_median']}")
        print(f"  corr(full): " + ", ".join(f"{k}={v['pearson']}/{v['spearman']}" for k, v in panel_summary["corr_full"].items()))
        print(f"  corr(H=64): " + ", ".join(f"{k}={v['pearson']}/{v['spearman']}" for k, v in panel_summary["corr_h64"].items()))
        print(f"  bf16 SNR:   " + ", ".join(f"H={h}:{v['snr']}(err={v['bf16_err_std']})" for h, v in snr_by_h.items()))

    out_path = pathlib.Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2))
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
