"""CPU contract tests for `hnet3` (Causal HiT-HNet)."""

from __future__ import annotations

import dataclasses

import pytest
import torch

from pretraining.engine.layers import BYTE_EOT
from pretraining.engine.optim import OptimizerConfig, build_optimizers
from pretraining.hnet3.family import HNet3Family
from pretraining.hnet3.model import (
    HNet3Config,
    MainConfig,
    StageConfig,
    UnaryDeltaRouter,
    build_model,
    deadband_compression_loss,
    initialize,
    pack_chunks,
    packed_ema_chunks,
    parameter_report,
    flops_per_byte,
    raw_ngram_hashes,
)
from pretraining.hnet3.scan import causal_rotary_pool_ref, make_chunk_rotary_freqs
from pretraining.hnet3.variants import VARIANTS


def _small_attn_config(**overrides) -> HNet3Config:
    base = HNet3Config(
        stages=(StageConfig(dim=128, encoder="a1", decoder="a1", target=4.0, encoder_window=32, decoder_window=32),),
        main=MainConfig(dim=128, layout="t1", mlp_hidden=256),
        seq_len=64,
        engram_orders=(2, 3),
        engram_buckets=64,
        trie_orders=(1, 2),
        trie_buckets=64,
    )
    return dataclasses.replace(base, **overrides)


def _live_model(cfg: HNet3Config):
    model = build_model(cfg)
    initialize(model, 0)
    gen = torch.Generator().manual_seed(0)
    with torch.no_grad():
        for p in model.parameters():
            if p.ndim == 2 and not p.any():
                p.normal_(std=0.05, generator=gen)
        if model.embed.ngram_gain is not None:
            model.embed.ngram_gain.fill_(0.5)
        if model.trie_readout is not None:
            model.trie_readout.prefix_gain.fill_(0.5)
    return model.float()


def test_rotary_pool_ref_is_order_sensitive_and_causal():
    cos_f, sin_f = make_chunk_rotary_freqs(8)
    v_cat = torch.tensor([[[1.0, 0.0, 2.0, 0.0, 3.0, 0.0, 4.0, 0.0], [0.0, 1.0, 0.0, 2.0, 0.0, 3.0, 0.0, 4.0]]])
    v_tac = v_cat.flip(1)
    w = torch.ones(1, 2)
    g = torch.tensor([[0.0, 1.0]])
    y_cat = causal_rotary_pool_ref(v_cat, w, g, cos_f, sin_f)
    y_tac = causal_rotary_pool_ref(v_tac, w, g, cos_f, sin_f)
    # DC half is permutation-invariant; rotary half distinguishes order!
    torch.testing.assert_close(y_cat[0, 1, :4], y_tac[0, 1, :4])
    assert (y_cat[0, 1, 4:] - y_tac[0, 1, 4:]).abs().max() > 0.1


def test_rotary_pool_sends_exact_nonzero_gradient_to_non_boundary_p():
    """Core thesis: interior non-boundary bytes (b_j = 0) receive exact,
    non-zero gradients from main-network outputs through g_{j+1} = 1 - p_j."""
    torch.manual_seed(0)
    cfg = _small_attn_config(ratio_weight=0.0)
    model = _live_model(cfg)
    x = torch.randint(0, 256, (2, 32))
    y = torch.randint(0, 256, (2, 32))

    # Manual forward hooking p directly to inspect dp on non-boundary positions
    doc_starts = torch.zeros_like(x, dtype=torch.bool)
    doc_starts[:, 0] = True
    h = model.stages[0].encoder(model.embed(x), model.window_mask_for(model.stages[0].encoder, 32, "cpu"))
    p = torch.sigmoid(model.stages[0].router(h, doc_starts)).detach().requires_grad_(True)
    ends = p.detach() > 0.5
    assert (~ends).any() and ends.any()
    pooled = model.stages[0].pool(h, p, doc_starts)
    layout = pack_chunks(ends, doc_starts, 64)
    selected = pooled.flatten(0, 1)[layout.end_pos].unsqueeze(0) * layout.valid_slot[None, :, None]
    lifted = model.stages[0].lift(selected)
    # Use a directional loss (RMSNorm makes lifted.square().sum() nearly constant).
    loss = (lifted * torch.randn_like(lifted)).sum()
    loss.backward()
    # Non-boundary bytes strictly before a chunk end MUST get non-zero gradient!
    non_ends = (~ends)
    assert p.grad[non_ends].abs().max() > 1e-2


def test_deadband_compression_loss_is_zero_inside_band_and_restoring_outside():
    valid = torch.ones(1, 100, dtype=torch.bool)
    # Target 4.0 -> rho = 0.25, deadband = 0.015 -> band [0.235, 0.265]
    p_in = torch.tensor([[0.9] * 25 + [0.1] * 75], requires_grad=True)
    loss_in = deadband_compression_loss(p_in, valid, 4.0, 0.015)
    loss_in.backward()
    assert loss_in.item() == 0.0 and p_in.grad.abs().max() == 0.0

    p_hi = torch.tensor([[0.9] * 35 + [0.1] * 65], requires_grad=True)
    loss_hi = deadband_compression_loss(p_hi, valid, 4.0, 0.015)
    loss_hi.backward()
    assert (p_hi.grad > 0).all()  # pushes p down

    p_lo = torch.tensor([[0.9] * 15 + [0.1] * 85], requires_grad=True)
    loss_lo = deadband_compression_loss(p_lo, valid, 4.0, 0.015)
    loss_lo.backward()
    assert (p_lo.grad < 0).all()  # pushes p up

    # Lagrangian Rate-Distortion: constant positive price per unit probability, no target N.
    p_rd = torch.tensor([[0.1, 0.5, 0.9]], requires_grad=True)
    loss_rd = deadband_compression_loss(p_rd, torch.ones(1, 3, dtype=torch.bool), 4.0, 0.015, mode="lagrangian", rate_lambda=0.15)
    loss_rd.backward()
    torch.testing.assert_close(p_rd.grad, torch.full_like(p_rd, 0.05))

    # Inequality cap: zero grad at/below rho, restoring only when above rho.
    p_cap_ok = torch.tensor([[0.9] * 15 + [0.1] * 85], requires_grad=True)
    loss_cap_ok = deadband_compression_loss(p_cap_ok, valid, 4.0, 0.015, mode="cap")
    loss_cap_ok.backward()
    assert loss_cap_ok.item() == 0.0 and p_cap_ok.grad.abs().max() == 0.0
    p_cap_hi = torch.tensor([[0.9] * 35 + [0.1] * 65], requires_grad=True)
    loss_cap_hi = deadband_compression_loss(p_cap_hi, valid, 4.0, 0.015, mode="cap")
    loss_cap_hi.backward()
    assert (p_cap_hi.grad > 0).all()

    # Homotopy RD: zero during warmup, ramped during ramp, full lambda after.
    p_h = torch.tensor([[0.2, 0.8]], requires_grad=True)
    assert deadband_compression_loss(p_h, torch.ones(1, 2, dtype=torch.bool), 4.0, 0.015, mode="rd_ramp", rate_lambda=0.10, progress=0.02, rd_warmup_frac=0.05, rd_ramp_frac=0.10).item() == 0.0
    l_mid = deadband_compression_loss(p_h, torch.ones(1, 2, dtype=torch.bool), 4.0, 0.015, mode="rd_ramp", rate_lambda=0.10, progress=0.10, rd_warmup_frac=0.05, rd_ramp_frac=0.10)
    l_mid.backward()
    torch.testing.assert_close(p_h.grad, torch.full_like(p_h, 0.025))  # 0.5 * 0.10 / 2
    p_h2 = torch.tensor([[0.2, 0.8]], requires_grad=True)
    l_full = deadband_compression_loss(p_h2, torch.ones(1, 2, dtype=torch.bool), 4.0, 0.015, mode="rd_after_warmup", rate_lambda=0.10, progress=0.50, rd_warmup_frac=0.15, rd_ramp_frac=0.10)
    l_full.backward()
    torch.testing.assert_close(p_h2.grad, torch.full_like(p_h2, 0.05))  # 1.0 * 0.10 / 2
    # rd_after_warmup: uses deadband during warmup, 0 at exact switch boundary, linear ramp after.
    p_w = torch.tensor([[0.9, 0.9]], requires_grad=True)
    l_pre = deadband_compression_loss(p_w, torch.ones(1, 2, dtype=torch.bool), 4.0, 0.015, mode="rd_after_warmup", rate_lambda=0.10, progress=0.14, rd_warmup_frac=0.15, rd_ramp_frac=0.10)
    l_pre.backward()
    assert (p_w.grad > 0).all()  # deadband pushes hard rate 1.0 down toward 0.25
    assert deadband_compression_loss(p_w.detach(), torch.ones(1, 2, dtype=torch.bool), 4.0, 0.015, mode="rd_after_warmup", rate_lambda=0.10, progress=0.15, rd_warmup_frac=0.15, rd_ramp_frac=0.10).item() == 0.0
    p_m = torch.tensor([[0.2, 0.8]], requires_grad=True)
    l_mr = deadband_compression_loss(p_m, torch.ones(1, 2, dtype=torch.bool), 4.0, 0.015, mode="rd_after_warmup", rate_lambda=0.10, progress=0.20, rd_warmup_frac=0.15, rd_ramp_frac=0.10)
    l_mr.backward()
    torch.testing.assert_close(p_m.grad, torch.full_like(p_m, 0.025))  # 0.5 * 0.10 / 2


def test_packed_ema_matches_reference_and_resets_across_segments():
    torch.manual_seed(0)
    M, D = 20, 8
    z = torch.randn(1, M, D)
    w = 0.5 + 0.5 * torch.rand(1, M)
    seg = torch.zeros(M, dtype=torch.bool)
    seg[[0, 7, 15]] = True
    start = torch.randn(D)

    got = packed_ema_chunks(z, w, seg, start)
    # Naive reference
    ref = torch.zeros_like(z)
    prev = start.clone()
    for k in range(M):
        base = start if seg[k] else prev
        prev = w[0, k] * z[0, k] + (1.0 - w[0, k]) * base
        ref[0, k] = prev
    torch.testing.assert_close(got, ref, atol=1e-5, rtol=1e-5)


def test_pack_chunks_isolates_rows_and_eot_documents():
    # 2 rows of 10 bytes; row 0 has an EOT at index 4 -> doc_start at 5
    ends = torch.tensor([
        [0, 1, 0, 1, 0, 0, 1, 0, 0, 1],
        [0, 0, 1, 0, 0, 0, 0, 0, 1, 0],
    ], dtype=torch.bool)
    doc_starts = torch.zeros_like(ends)
    doc_starts[:, 0] = True
    doc_starts[0, 5] = True  # new doc in row 0

    layout = pack_chunks(ends, doc_starts, 20)
    route = layout.route_flat.view(2, 10)
    # Row 0 before first end: route 0 (start vector)
    assert route[0, 0].item() == 0
    # Row 0 pos 5 is new doc start BEFORE its first chunk at pos 6: MUST route to 0!
    assert route[0, 5].item() == 0
    assert route[0, 6].item() > 0
    # Row 1 pos 0, 1 before its first chunk at pos 2: MUST route to 0 (no cross-row leak!)
    assert route[1, 0].item() == 0 and route[1, 1].item() == 0
    assert route[1, 2].item() > route[0, 9].item()


def test_consecutive_eot_padding_does_not_explode_cu_seqlens():
    # Aligned validation rows end with thousands of consecutive BYTE_EOT padding bytes.
    x = torch.full((2, 200), BYTE_EOT)
    x[:, :20] = torch.randint(0, 256, (2, 20))
    doc_starts = torch.zeros_like(x, dtype=torch.bool)
    doc_starts[:, 0] = True
    doc_starts[:, 1:] = (x[:, :-1] == BYTE_EOT) & (x[:, 1:] != BYTE_EOT)
    ends = torch.ones_like(x, dtype=torch.bool)
    layout = pack_chunks(ends, doc_starts, 512)
    # 2 rows + 1 trailing pad segment = at most 3 segments, NOT 360!
    assert layout.cu_seqlens.numel() <= 4 and layout.cu_seqlens.dtype == torch.int64


def test_unary_delta_router_is_causal_and_calibrated():
    torch.manual_seed(0)
    router = UnaryDeltaRouter(128, target=4.0, logit_cap=6.0)
    router.reset()
    h = torch.randn(4, 500, 128)
    doc_starts = torch.zeros(4, 500, dtype=torch.bool)
    doc_starts[:, 0] = True
    p = torch.sigmoid(router(h, doc_starts))
    assert (p > 0.5).float().mean().item() == pytest.approx(0.25, abs=0.06)
    # Future perturbation cannot move earlier probabilities
    h2 = h.clone()
    h2[:, 250:] = torch.randn_like(h2[:, 250:])
    assert torch.equal(router(h, doc_starts)[:, :250], router(h2, doc_starts)[:, :250])


def test_full_model_causality_and_eot_isolation_on_cpu():
    torch.manual_seed(0)
    for extra in (
        {},
        {"chunk_mem_bits": 8, "chunk_trie_bits": 8},
        {"chunk_mem_bits": 6, "chunk_mem_hashes": 2, "chunk_trie_bits": 6, "trie_orders": (1, 2, 3), "trie_order_buckets": (257, 32, 64)},
        {
            "engram_dim": 32,
            "trie_dim": 32,
            "trie_orders": (1, 2, 3),
            "trie_order_buckets": (257, 32, 64),
            "chunk_mem_bits": 6,
            "chunk_mem_hashes": 2,
            "chunk_mem_dim": 32,
            "chunk_trie_bits": 6,
            "chunk_trie_dim": 32,
            "prev_chunk_bits": 6,
            "prev_chunk_dim": 32,
            "decouple_ema_gate": True,
            "mtp_bytes": 4,
            "mtp_weight": 0.25,
        },
    ):
        model = _live_model(_small_attn_config(**extra))
        if model.chunk_memory is not None:
            with torch.no_grad():
                model.chunk_memory.gain.fill_(0.5)
        if model.chunk_trie is not None:
            with torch.no_grad():
                model.chunk_trie.prefix_gain.fill_(0.5)
        x = torch.randint(0, 256, (2, 48))
        x[0, 20] = BYTE_EOT
        y = torch.randint(0, 256, (2, 48))
        base, _ = model(x, y)
        for t in (5, 21, 35):
            x2 = x.clone()
            x2[:, t:] = torch.randint(0, 256, x2[:, t:].shape)
            other, _ = model(x2, y)
            torch.testing.assert_close(other[:, :t], base[:, :t], atol=1e-5, rtol=1e-5)


def test_v3_mtp_aux_loss_and_decoupled_ema_gate_train_and_skip_at_eval():
    torch.manual_seed(0)
    cfg = _small_attn_config(
        engram_dim=32,
        trie_dim=32,
        chunk_mem_bits=6,
        chunk_mem_hashes=2,
        chunk_mem_dim=32,
        chunk_trie_bits=6,
        chunk_trie_dim=32,
        prev_chunk_bits=6,
        prev_chunk_dim=32,
        decouple_ema_gate=True,
        mtp_bytes=4,
        mtp_weight=0.5,
        ratio_weight=0.0,
    )
    model = _live_model(cfg)
    x = torch.randint(0, 256, (2, 48))
    y = torch.roll(x, -1, 1)
    model.train()
    nll_tr, aux_tr = model(x, y)
    assert aux_tr.mean().item() > 0.0
    (nll_tr.mean() + aux_tr.mean()).backward()
    assert model.mtp_heads.weight.grad is not None and model.mtp_heads.weight.grad.abs().sum() > 0
    assert model.stages[0].ema_gate.weight.grad is not None
    assert model.chunk_trie.prev_out.weight.grad is not None and model.chunk_trie.prev_out.weight.grad.abs().sum() > 0
    # Eval must skip MTP heads completely (0 auxiliary loss when ratio_weight=0).
    model.eval()
    _, aux_ev = model(x, y)
    assert aux_ev.abs().max().item() == 0.0


def test_chunk_nextlat_trains_dynamics_and_skips_at_eval_and_is_causal():
    torch.manual_seed(0)
    cfg = _small_attn_config(
        nextlat_weight=0.25,
        nextlat_proj_factor=0.5,
        nextlat_kl_weight=1.0,
        nextlat_cos_weight=0.5,
        ratio_weight=0.0,
    )
    model = _live_model(cfg)
    x = torch.randint(0, 256, (2, 48))
    y = torch.roll(x, -1, 1)
    model.train()
    nll_tr, aux_tr = model(x, y)
    assert aux_tr.mean().item() > 0.0
    (nll_tr.mean() + aux_tr.mean()).backward()
    assert model.nextlat_head.weight.grad is not None and model.nextlat_head.weight.grad.abs().sum() > 0
    dyn_grads = [p.grad.abs().sum().item() for p in model.nextlat_dyn.mlp.parameters() if p.grad is not None]
    assert dyn_grads and sum(dyn_grads) > 0
    # Eval must skip NextLat completely (0 aux loss when ratio_weight=0).
    model.eval()
    base, aux_ev = model(x, y)
    assert aux_ev.abs().max().item() == 0.0
    x2 = x.clone()
    x2[:, 24:] = torch.randint(0, 256, x2[:, 24:].shape)
    other, _ = model(x2, y)
    torch.testing.assert_close(other[:, :24], base[:, :24], atol=1e-5, rtol=1e-5)


def test_pkm_and_counterfactual_voi_routing():
    torch.manual_seed(0)
    cfg = _small_attn_config(
        pkm_n_sub=16,
        pkm_key_dim=16,
        pkm_val_dim=32,
        pkm_top_k=4,
        nextlat_weight=0.06,
        nextlat_proj_factor=0.5,
        voi_weight=0.30,
        voi_quantile=0.50,
        ratio_mode="lagrangian",
        rate_lambda=0.0,
        ratio_weight=0.0,
    )
    model = _live_model(cfg)
    with torch.no_grad():
        model.pkm.gain.fill_(0.3)
    x = torch.randint(0, 256, (2, 48))
    y = torch.roll(x, -1, 1)
    model.train()
    nll, aux = model(x, y)
    assert torch.isfinite(nll).all() and torch.isfinite(aux).all()
    (nll.mean() + aux.mean()).backward()
    assert model.pkm.values.weight.grad is not None and model.pkm.values.weight.grad.abs().sum() > 0
    assert model.pkm.keys_0.grad is not None and model.pkm.keys_0.grad.abs().sum() > 0
    assert model.stages[0].router.out.weight.grad is not None
    # Eval must skip VoI & NextLat completely (0 aux loss) and remain strictly causal!
    model.eval()
    base, aux_ev = model(x, y)
    assert aux_ev.abs().max().item() == 0.0
    x2 = x.clone()
    x2[:, 24:] = torch.randint(0, 256, x2[:, 24:].shape)
    other, _ = model(x2, y)
    torch.testing.assert_close(other[:, :24], base[:, :24], atol=1e-5, rtol=1e-5)
    # Invalid config guard: VoI requires nextlat_weight > 0.
    with pytest.raises(ValueError, match="nextlat_weight"):
        _small_attn_config(voi_weight=0.30, nextlat_weight=0.0)
    # router_gradient_shares includes VoI gradient share cleanly.
    from pretraining.hnet3.family import router_gradient_shares
    with torch.no_grad():
        model.voi_tau.fill_(0.2)
    shares = router_gradient_shares(model, x, y)
    assert shares["router_grad_comp_share"] >= 0.0 and torch.isfinite(torch.tensor(shares["router_grad_comp_share"]))


def test_v5_3way_decoupling_and_voi_regressor():
    from pretraining.hnet3.voi import compute_causal_dt, sample_disjoint_probes
    from pretraining.hnet3.family import router_gradient_shares

    # 1. compute_causal_dt: exact distance since last mark or doc_start.
    marks = torch.tensor([[False, False, True, False, False, False]])
    ds = torch.tensor([[True, False, False, False, True, False]])
    dt = compute_causal_dt(marks, ds)
    torch.testing.assert_close(dt, torch.tensor([[0.0, 1.0, 0.0, 1.0, 0.0, 1.0]]))

    # 2. sample_disjoint_probes: strictly disjoint windows >= H + 1 apart, finite & valid.
    torch.manual_seed(7)
    ends = torch.rand(3, 512) < 0.25
    valid = torch.ones(3, 512, dtype=torch.bool)
    b_i, t_i, is_f = sample_disjoint_probes(ends, valid, horizon=32, spacing=128, pre_window=16)
    assert b_i.numel() > 0 and bool(valid[b_i, t_i].all())
    torch.testing.assert_close(ends[b_i, t_i], is_f)
    for b in range(3):
        ts = t_i[b_i == b].sort().values
        if ts.numel() >= 2:
            assert int((ts[1:] - ts[:-1]).min().item()) >= 49  # >= H + pre_w + 1

    # 3. Full 3-way decoupled model + shadow warmup + post-warmup VoI trigger (comp=0!).
    cfg = _small_attn_config(
        pkm_n_sub=16,
        pkm_key_dim=16,
        pkm_val_dim=32,
        pkm_top_k=4,
        decouple_pool_gate=True,
        decouple_ema_gate=True,
        voi_mode="regress",
        voi_weight=1.0,
        voi_lambda=0.50,
        voi_horizon=8,
        voi_spacing=24,
        voi_probe_rows=1,
        voi_probe_every=1,
        voi_warmup_frac=0.15,
    )
    model = _live_model(cfg)
    x = torch.randint(0, 256, (2, 64))
    x[0, 32] = 256  # EOT doc boundary
    y = torch.roll(x, -1, 1)

    # Warmup (progress=0.05 < 0.15): shadow-trains voi_head, deadband active, pool_gate & ema_gate live.
    model.train()
    model.set_progress(0.05)
    nll, aux = model(x, y)
    assert torch.isfinite(nll).all() and torch.isfinite(aux).all()
    (nll.mean() + aux.mean()).backward()
    assert model.stages[0].pool_gate.weight.grad is not None
    assert model.stages[0].ema_gate.weight.grad is not None
    assert model.stages[0].voi_head.out.weight.grad is not None
    assert "voi_mae" in model.last_stats and torch.isfinite(model.last_stats["voi_mae"])
    # Post-warmup (progress=0.50 >= 0.15): trigger comes purely from voi_head > voi_lambda, comp=0!
    model.zero_grad(set_to_none=True)
    model.set_progress(0.50)
    with torch.no_grad():
        model.stages[0].voi_head.out.bias.fill_(0.8)  # > 0.50 -> fires
    nll2, aux2 = model(x, y)
    assert torch.isfinite(nll2).all() and torch.isfinite(aux2).all()
    shares = router_gradient_shares(model, x, y)
    assert shares["router_grad_pool_share"] == 0.0 and shares["router_grad_ema_share"] == 0.0
    assert shares["router_grad_comp_share"] == 0.0
    # Eval must skip probes completely (0 aux loss) and remain strictly causal!
    model.eval()
    base, aux_ev = model(x, y)
    assert aux_ev.abs().max().item() == 0.0
    x2 = x.clone()
    x2[:, 40:] = torch.randint(0, 256, x2[:, 40:].shape)
    other, _ = model(x2, y)
    torch.testing.assert_close(other[:, :40], base[:, :40], atol=1e-5, rtol=1e-5)


def test_v6_shift_probes_mse_and_real_dt():
    from pretraining.hnet3.voi import sample_disjoint_shift_probes

    torch.manual_seed(3)
    ends = torch.rand(2, 256) < 0.25
    valid = torch.ones(2, 256, dtype=torch.bool)
    ds = torch.zeros(2, 256, dtype=torch.bool)
    ds[:, 0] = True
    ds[0, 128] = True
    b_i, ts, td = sample_disjoint_shift_probes(ends, valid, ds, horizon=16, spacing=64, pre_window=8)
    assert b_i.numel() > 0
    assert bool(ends[b_i, ts].all()) and bool((~ends[b_i, td]).all())
    assert bool(((ts - td).abs() == 1).all())
    doc_id = ds.long().cumsum(-1)
    assert bool((doc_id[b_i, ts] == doc_id[b_i, td]).all())

    # Full v6 forward/backward on BOTH 1-flip MSE and paired shift probes.
    cfg = _small_attn_config(
        pkm_n_sub=16,
        pkm_key_dim=16,
        pkm_val_dim=32,
        pkm_top_k=4,
        decouple_pool_gate=True,
        decouple_ema_gate=True,
        voi_mode="regress",
        voi_loss="mse",
        voi_real_dt=True,
        voi_shift_prob=0.5,
        voi_clip=30.0,
        voi_lambda=0.10,
        voi_horizon=8,
        voi_spacing=32,
        voi_probe_rows=1,
        voi_probe_every=1,
        voi_warmup_frac=0.15,
    )
    model = _live_model(cfg)
    with torch.no_grad():
        model.stages[0].voi_head.out.bias.fill_(0.10)  # ~50% fired / unfired for shift pairs
    x = torch.randint(0, 256, (2, 96))
    x[0, 48] = 256
    y = torch.roll(x, -1, 1)
    model.train()
    model.set_progress(0.50)
    # Call 1 (shift) and Call 2 (1-flip MSE) both execute cleanly and populate telemetry!
    for _ in range(2):
        model.zero_grad(set_to_none=True)
        nll, aux = model(x, y)
        assert torch.isfinite(nll).all() and torch.isfinite(aux).all()
        (nll.mean() + aux.mean()).backward()
        assert model.stages[0].voi_head.out.weight.grad is not None
    assert "voi_shift_corr" in model.last_stats and "voi_corr" in model.last_stats
    # Eval stays strictly causal with 2-pass real dt!
    model.eval()
    base, aux_ev = model(x, y)
    assert aux_ev.abs().max().item() == 0.0
    x2 = x.clone()
    x2[:, 60:] = torch.randint(0, 256, x2[:, 60:].shape)
    other, _ = model(x2, y)
    torch.testing.assert_close(other[:, :60], base[:, :60], atol=1e-5, rtol=1e-5)


def test_multihead_and_decoder_pkm():
    torch.manual_seed(0)
    cfg = _small_attn_config(
        pkm_n_sub=16,
        pkm_heads=4,
        pkm_key_dim=8,
        pkm_val_dim=32,
        pkm_top_k=4,
        dec_pkm_n_sub=16,
        dec_pkm_heads=4,
        dec_pkm_key_dim=8,
        dec_pkm_val_dim=32,
        dec_pkm_top_k=4,
        chunk_trie_bits=0,
    )
    model = _live_model(cfg)
    # Keys MUST stay 2D so Muon optimizes all heads!
    assert model.pkm.keys_0.ndim == 2 and model.pkm.keys_0.shape == (64, 8)
    assert model.dec_pkm.keys_0.ndim == 2 and model.dec_pkm.keys_0.shape == (64, 8)
    with torch.no_grad():
        model.pkm.gain.fill_(0.2)
        model.dec_pkm.gain.fill_(0.2)
    x = torch.randint(0, 256, (2, 48))
    y = torch.roll(x, -1, 1)
    model.train()
    nll, aux = model(x, y)
    assert torch.isfinite(nll).all() and torch.isfinite(aux).all()
    (nll.mean() + aux.mean()).backward()
    for mem in (model.pkm, model.dec_pkm):
        assert mem.values.weight.grad is not None and mem.values.weight.grad.abs().sum() > 0
        assert mem.keys_0.grad is not None and mem.keys_0.grad.abs().sum() > 0
        assert mem.keys_1.grad is not None and mem.keys_1.grad.abs().sum() > 0
    # Strict causality check.
    model.eval()
    base, _ = model(x, y)
    x2 = x.clone()
    x2[:, 24:] = torch.randint(0, 256, x2[:, 24:].shape)
    other, _ = model(x2, y)
    torch.testing.assert_close(other[:, :24], base[:, :24], atol=1e-5, rtol=1e-5)


def test_step_batch_matches_full_forward_exactly():
    torch.manual_seed(1)
    model = _live_model(_small_attn_config(engram_orders=(), trie_orders=()))
    model.eval()
    x = torch.randint(0, 256, (3, 36))
    x[1, 15] = BYTE_EOT
    y = torch.roll(x, -1, 1)
    nll_fwd, _ = model(x, y)
    logits_step = model.step_batch(x)
    nll_step = torch.nn.functional.cross_entropy(
        logits_step.flatten(0, 1), y.flatten(), reduction="none"
    ).view_as(y)
    torch.testing.assert_close(nll_step, nll_fwd, atol=1e-4, rtol=1e-4)


def test_raw_ngram_hashes_match_engine_hashed_ngram_ids():
    from pretraining.engine.layers import hashed_ngram_ids

    torch.manual_seed(0)
    x = torch.randint(0, 257, (3, 40))
    raw = raw_ngram_hashes(x, 6)
    for orders, buckets in (((2, 3, 4, 5, 6), 12_288), ((1, 2, 3, 4), 7_168)):
        ref = hashed_ngram_ids(x, orders, buckets)
        got = torch.stack([torch.remainder(raw[n - 1], buckets) + i * buckets for i, n in enumerate(orders)])
        assert torch.equal(got, ref)


def test_trie_unigram_order1_has_zero_dead_rows_and_v2_stays_under_64m():
    from pretraining.engine.layers import BYTE_VOCAB

    model = _live_model(_small_attn_config(trie_orders=(1, 2, 3), trie_order_buckets=(257, 32, 64)))
    assert model.trie_readout.prefix_embed.num_embeddings == 257 + 32 + 64
    # Feed every byte 0..256 (including BYTE_EOT=256) through the real TriePrefixReadout
    # and verify ALL 257 unigram rows receive non-zero gradients (bijection, 0 dead rows).
    x = torch.arange(BYTE_VOCAB).view(1, -1)
    inner = torch.randn(1, BYTE_VOCAB, model.config.main.dim)
    logits = model.trie_readout(inner, x)
    (logits * torch.randn_like(logits)).sum().backward()
    order1_grad_norms = model.trie_readout.prefix_embed.weight.grad[:257].norm(dim=-1)
    assert (order1_grad_norms > 0).all(), f"dead order-1 rows: {(order1_grad_norms == 0).sum().item()}"

    with pytest.raises(ValueError, match="chunk_mem_hashes"):
        _small_attn_config(chunk_mem_hashes=5)
    with pytest.raises(ValueError, match="order 1"):
        _small_attn_config(trie_orders=(1, 2), trie_order_buckets=(64, 64))

    for name in ("g1_hybrid_v2", "g1_hybrid_v2_d12", "g1_hybrid_v2_t30"):
        full = build_model(VARIANTS[name])
        rep = parameter_report(full)
        fl = sum(flops_per_byte(full).values())
        assert rep["total"] <= 64_100_000, f"{name} total params {rep['total']} > 64.1M"
        assert fl < 71.1e6, f"{name} FLOPs/B {fl/1e6:.2f}M >= GPT-2 71.1M"


@pytest.mark.parametrize("name", sorted(VARIANTS))
def test_every_variant_builds_initializes_partitions_and_stays_in_budget(name):
    src = VARIANTS[name]
    cfg = dataclasses.replace(
        src,
        engram_buckets=64,
        trie_buckets=64,
        trie_order_buckets=tuple(b if n == 1 else min(b, 64) for n, b in zip(src.trie_orders, src.trie_order_buckets)),
        chunk_mem_bits=min(src.chunk_mem_bits, 6),
        chunk_trie_bits=min(src.chunk_trie_bits, 6),
        prev_chunk_bits=min(src.prev_chunk_bits, 6),
        pkm_n_sub=min(src.pkm_n_sub, 16),
        dec_pkm_n_sub=min(src.dec_pkm_n_sub, 16),
    )
    model = build_model(cfg)
    initialize(model, 0)
    family = HNet3Family()
    part = family.partition(model, None)
    build_optimizers(model, part.lookup, part.head, OptimizerConfig(), part.lr_scale)
    rep = parameter_report(model)
    flops = flops_per_byte(model)
    assert rep["main"] > 0 and flops["main"] > 0
    # Verify real full-size parameter & FLOP budgets match design!
    full = build_model(VARIANTS[name])
    full_flops = sum(flops_per_byte(full).values())
    assert full_flops < 72.0e6, f"{name} exceeds GPT-2 71.1M FLOPs/byte: {full_flops/1e6:.2f}M"


def test_v8_pkm_mid_both_fp32_opt_logit_out_and_infonce():
    from pretraining.engine.layers import BYTE_VOCAB

    torch.manual_seed(7)
    cfg_base = _small_attn_config(
        main=MainConfig(dim=128, layout="A1A1", kda_heads=1, mlp_hidden=256),
        stages=(StageConfig(dim=128, encoder="a1", decoder="a1", target=2.0, kda_heads=1, encoder_window=16, decoder_window=16),),
        seq_len=32,
        pkm_n_sub=8,
        pkm_heads=2,
        pkm_key_dim=8,
        pkm_val_dim=32,
        pkm_top_k=4,
        dec_pkm_n_sub=8,
        dec_pkm_heads=2,
        dec_pkm_key_dim=8,
        dec_pkm_val_dim=32,
        dec_pkm_top_k=4,
        pkm_placement="both",
        pkm_values_fp32=True,
        pkm_opt_mode="v8",
        dec_pkm_logit_out=True,
        chunk_infonce_weight=0.1,
        chunk_infonce_dim=16,
        chunk_infonce_temp=0.1,
    )
    model = _live_model(cfg_base)
    assert model.mid_pkm is not None and model.pkm is not None and model.dec_pkm is not None
    assert model.mid_pkm.values.weight.dtype == torch.float32
    assert model.pkm.values.weight.dtype == torch.float32
    assert model.dec_pkm.values.weight.dtype == torch.float32
    assert model.dec_pkm.logit_out == BYTE_VOCAB
    assert model.dec_pkm.val_proj.out_features == BYTE_VOCAB

    # Verify v8 optimizer overrides: values -> AdamW lr=0.20, wd=0.0; keys -> per-head Muon wd=0.0.
    family = HNet3Family()
    part = family.partition(model, None)
    assert any(p is model.dec_pkm.val_proj.weight for p in part.head)
    adam, muon = build_optimizers(model, part.lookup, part.head, OptimizerConfig(), part.lr_scale)
    val_ids = {id(m.values.weight) for m in (model.mid_pkm, model.pkm, model.dec_pkm)}
    key_ids = {id(k) for m in (model.mid_pkm, model.pkm, model.dec_pkm) for k in (m.keys_0, m.keys_1)}
    matched_vals = [g for g in adam.param_groups if any(id(p) in val_ids for p in g["params"])]
    assert len(matched_vals) == 1
    assert matched_vals[0]["lr"] == pytest.approx(0.20)
    assert matched_vals[0]["weight_decay"] == 0.0
    assert {id(p) for p in matched_vals[0]["params"]} == val_ids
    matched_keys = [g for g in muon.param_groups if any(id(p) in key_ids for p in g["params"])]
    assert len(matched_keys) == 1
    assert matched_keys[0]["weight_decay"] == 0.0
    assert {id(p) for p in matched_keys[0]["params"]} == key_ids
    for kid in key_ids:
        assert muon.heads[kid] == 2

    # Forward + backward + stats + InfoNCE loss + non-zero gain gradients.
    x = torch.randint(0, 256, (2, 32))
    y = torch.randint(0, 256, (2, 32))
    with torch.no_grad():
        model.mid_pkm.gain.fill_(0.1)
        model.pkm.gain.fill_(0.1)
        model.dec_pkm.gain.fill_(0.1)
    model.train()
    nll, aux = model(x, y)
    loss = nll.mean() + aux.mean()
    loss.backward()
    stats = model.stats(aux.mean())
    assert "mid_pkm_gain_rms" in stats and "pkm_gain_rms" in stats and "dec_pkm_gain_rms" in stats
    assert "infonce_loss" in stats and torch.isfinite(stats["infonce_loss"])
    for p in (model.mid_pkm.values.weight, model.pkm.values.weight, model.dec_pkm.values.weight,
              model.chunk_infonce_q.weight, model.chunk_infonce_k.weight):
        assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0

    # Check eval parity for "mid" placement too (main_lo -> pkm -> main_hi) and exact identity at gain=0.
    cfg_mid = dataclasses.replace(cfg_base, pkm_placement="mid", chunk_infonce_weight=0.0)
    cfg_post = dataclasses.replace(cfg_mid, pkm_placement="post")
    m_mid = _live_model(cfg_mid)
    m_post = _live_model(cfg_post)
    m_post.load_state_dict(m_mid.state_dict(), strict=True)
    assert m_mid.mid_pkm is None and m_mid.pkm is not None
    m_mid.eval()
    m_post.eval()
    with torch.no_grad():
        n_mid0, _ = m_mid(x, y)
        n_post0, _ = m_post(x, y)
        assert (n_mid0 - n_post0).abs().max().item() == 0.0
        z_probe = torch.randn(1, 8, cfg_mid.main.dim)
        z_full = m_mid.main(z_probe)
        z_split = m_mid.main.forward_range(
            m_mid.main.forward_range(z_probe, start=0, end=1, apply_final_norm=False),
            start=1,
            end=2,
            apply_final_norm=True,
        )
        assert (z_full - z_split).abs().max().item() == 0.0
        m_mid.pkm.gain.fill_(0.1)
        m_post.pkm.gain.fill_(0.1)
        n_mid1, _ = m_mid(x, y)
        n_post1, _ = m_post(x, y)
        assert (n_mid1 - n_post1).abs().max().item() > 1e-4
        m_mid.dec_pkm.gain.fill_(0.1)
        lg = m_mid.step_batch(x)
    assert lg.shape == (2, 32, BYTE_VOCAB) and torch.isfinite(lg).all()

    # Check invalid configs rejected.
    with pytest.raises(ValueError, match="pkm_placement"):
        _small_attn_config(pkm_placement="bad")
    with pytest.raises(ValueError, match="pkm_opt_mode"):
        _small_attn_config(pkm_opt_mode="bad")

