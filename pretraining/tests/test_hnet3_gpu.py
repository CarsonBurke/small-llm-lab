"""GPU contract tests for `hnet3` (run via `mlq`): Triton scan parity, exact
causality, packed cu_seqlens KDA/FlexAttention, router gradient shares, compile,
throughput benchmark, and full engine end-to-end check."""

from __future__ import annotations

import dataclasses
import gc
import json
import time
from pathlib import Path

import pytest
import torch

from pretraining.engine.layers import BYTE_EOT
from pretraining.hnet3.family import HNet3Family, router_gradient_shares
from pretraining.hnet3.model import HNet3Config, MainConfig, StageConfig, build_model, initialize
from pretraining.hnet3.scan import causal_rotary_pool, causal_rotary_pool_ref, make_chunk_rotary_freqs
from pretraining.hnet3.variants import VARIANTS

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


@pytest.fixture(autouse=True)
def _release_cuda():
    yield
    gc.collect()
    torch.cuda.empty_cache()


def _live_gpu_model(cfg: HNet3Config, f32: bool = False):
    model = build_model(cfg).cuda()
    initialize(model, 0)
    gen = torch.Generator(device="cuda").manual_seed(0)
    with torch.no_grad():
        for p in model.parameters():
            if p.ndim == 2 and not p.any():
                p.normal_(std=0.05, generator=gen)
        if model.embed.ngram_gain is not None:
            model.embed.ngram_gain.fill_(0.5)
        if model.trie_readout is not None:
            model.trie_readout.prefix_gain.fill_(0.5)
    if f32:
        model.float()
    model.prepare("cuda", lengths=(cfg.seq_len,))
    return model


@pytest.mark.parametrize("L", [1, 17, 64, 65, 130, 512])
@pytest.mark.parametrize("D", [64, 256, 384])
def test_triton_rotary_pool_matches_pytorch_ref_fwd_and_bwd(L, D):
    torch.manual_seed(L * 1000 + D)
    B = 3
    v = torch.randn(B, L, D, device="cuda", dtype=torch.float32, requires_grad=True)
    w = (torch.rand(B, L, device="cuda", dtype=torch.float32) + 0.1).requires_grad_(True)
    g = (torch.rand(B, L, device="cuda", dtype=torch.float32) * 0.95).requires_grad_(True)
    g_zero = g.clone()
    with torch.no_grad():
        g_zero[:, 0] = 0.0
    g_in = g_zero.detach().requires_grad_(True)
    cos_f, sin_f = make_chunk_rotary_freqs(D, device="cuda")

    v_ref = v.detach().clone().requires_grad_(True)
    w_ref = w.detach().clone().requires_grad_(True)
    g_ref = g_in.detach().clone().requires_grad_(True)

    y_tri = causal_rotary_pool(v, w, g_in, cos_f, sin_f)
    y_ref = causal_rotary_pool_ref(v_ref, w_ref, g_ref, cos_f, sin_f)
    torch.testing.assert_close(y_tri, y_ref, atol=1e-4, rtol=1e-4)

    dy = torch.randn_like(y_tri)
    y_tri.backward(dy)
    y_ref.backward(dy)
    torch.testing.assert_close(v.grad, v_ref.grad, atol=1e-3, rtol=1e-3)
    torch.testing.assert_close(w.grad, w_ref.grad, atol=1e-3, rtol=1e-3)
    torch.testing.assert_close(g_in.grad, g_ref.grad, atol=1e-3, rtol=1e-3)


@pytest.mark.parametrize("stages", [
    (StageConfig(256, "a1", "a1", 4.0, encoder_window=128, decoder_window=128),),
    (
        StageConfig(256, "a1", "a1", 3.0, encoder_window=128, decoder_window=128),
        StageConfig(256, "a1", "a1", 2.0, encoder_window=64, decoder_window=64),
    ),
], ids=["1stage", "2stage"])
def test_gpu_exact_causality_and_eot_isolation(stages):
    cfg = HNet3Config(
        stages=stages,
        main=MainConfig(dim=256, layout="t1", mlp_hidden=512),
        seq_len=512,
        engram_orders=(2, 3, 4),
        engram_buckets=256,
        trie_orders=(1, 2, 3),
        trie_buckets=256,
    )
    model = _live_gpu_model(cfg, f32=True)
    torch.manual_seed(0)
    x = torch.randint(0, 256, (3, 512), device="cuda")
    x[:, 180] = BYTE_EOT
    y = torch.randint(0, 256, (3, 512), device="cuda")
    base, _ = model(x, y)
    assert model.last_trace[0].ends.sum() > 20
    for t in (10, 181, 350):
        x2 = x.clone()
        x2[:, t:] = torch.randint(0, 256, x2[:, t:].shape, device="cuda")
        other, _ = model(x2, y)
        torch.testing.assert_close(other[:, :t], base[:, :t], atol=1e-4, rtol=1e-4)
        assert (other[:, t:] != base[:, t:]).any()


@pytest.mark.parametrize("variant", ["g1_pure", "g1_lex", "g2_kda12_d640", "g3_2stage_d768"])
def test_kda_variants_compile_backward_and_router_grad_shares(variant):
    cfg = dataclasses.replace(VARIANTS[variant], seq_len=1024, engram_buckets=256, trie_buckets=256)
    model = _live_gpu_model(cfg)
    model.compile_parts()
    torch.manual_seed(0)
    x = torch.randint(0, 256, (2, 1024), device="cuda")
    y = torch.roll(x, -1, 1)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        nll, aux = model(x, y)
    (nll.sum() + model.aux_scale * aux.sum()).backward()
    assert nll.isfinite().all() and model.graphs_compiled() > 0
    for s, stage in enumerate(model.stages):
        assert stage.router.out.weight.grad is not None and stage.router.out.weight.grad.abs().sum() > 0, f"stage {s}"
    # Verify exact router gradient shares: pooling delivers active non-boundary gradients!
    shares = router_gradient_shares(model, x, y)
    assert shares["router_grad_pool_share"] > 0.05, shares
    assert shares["router_dp_pool_non_end"] > 0.0, shares


@pytest.mark.parametrize("variant", ["g1_lex", "g2_kda12_d640"])
def test_kda_packed_causality_to_rounding(variant):
    cfg = dataclasses.replace(VARIANTS[variant], seq_len=1024, engram_buckets=256, trie_buckets=256)
    model = _live_gpu_model(cfg, f32=True)
    torch.manual_seed(1)
    x = torch.randint(0, 256, (2, 1024), device="cuda")
    y = torch.randint(0, 256, (2, 1024), device="cuda")
    base, _ = model(x, y)
    base_ends = model.last_trace[0].ends.clone()
    x2 = x.clone()
    x2[:, 700:] = torch.randint(0, 256, x2[:, 700:].shape, device="cuda")
    other, _ = model(x2, y)
    assert torch.equal(base_ends[:, :700], model.last_trace[0].ends[:, :700])
    assert (other[:, :700] - base[:, :700]).abs().max() < 5e-3


def test_engine_runs_hnet3_end_to_end(tmp_path: Path, monkeypatch):
    from families import get_family, resolve_checkpoint
    from pretraining.engine.loop import run
    from pretraining.train import parse_args

    root = Path(__file__).resolve().parents[2]
    monkeypatch.chdir(root)
    family, args = parse_args(
        "--family hnet3 --variant g1_lex --name contract_hnet3 --step-budget 3 --schedule-steps 10 --val-every 3 "
        f"--log-every 1 --rows-per-step 12 --microbatch 12 --results-root {tmp_path}".split()
    )
    assert family.key == get_family("hnet3").key
    result = run(family, args)
    assert result["final_step"] == 3
    run_dir = tmp_path / "ablation_results" / "contract_hnet3"
    payload = torch.load(run_dir / "final_model.pt", weights_only=False)
    identity = resolve_checkpoint(payload)
    assert (identity.family, identity.variant, identity.declared) == ("hnet3", "g1_lex", True)
    model = family.build(family.config(args))
    model.load_state_dict(payload["model"], strict=True)


def test_throughput_microbenchmark_prints_step_ms():
    """Verify full-size (B=12, L=8192) fwd+bwd latency & pack utilization."""
    for name in ("g1_lex", "g2_kda12_d640"):
        cfg = VARIANTS[name]
        model = build_model(cfg).cuda()
        initialize(model, 0)
        model.prepare("cuda", lengths=(8192,))
        model.compile_parts()
        x = torch.randint(0, 256, (12, 8192), device="cuda")
        y = torch.roll(x, -1, 1)
        # Warmup + compile
        for _ in range(3):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                nll, aux = model(x, y)
            (nll.sum() + aux.sum()).backward()
            model.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        reps = 10
        for _ in range(reps):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                nll, aux = model(x, y)
            (nll.sum() + aux.sum()).backward()
            model.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        ms = 1000.0 * (time.perf_counter() - t0) / reps
        util = float(model.last_stats["s0_pack_util"])
        print(f"BENCH {name}: {ms:.1f} ms/microbatch (est {ms*18:.0f} ms/step), pack_util={util:.3f}, peak_gib={torch.cuda.max_memory_allocated()/2**30:.2f}")
        assert util > 0.80
        del model
        torch.cuda.empty_cache()


def test_triton_segment_reset_ema_matches_reference_fwd_and_bwd():
    from pretraining.hnet3.scan import segment_reset_ema, segment_reset_ema_ref

    torch.manual_seed(0)
    for M, D, dtype, non_contig in (
        (1, 32, torch.float32, False),
        (127, 64, torch.float32, False),
        (128, 64, torch.float32, False),
        (129, 96, torch.bfloat16, True),
        (300, 128, torch.bfloat16, False),
        (513, 512, torch.float32, False),
    ):
        z_base = torch.randn(1, M, D, device="cuda", dtype=dtype)
        w_ref = (0.05 + 0.9 * torch.rand(1, M, device="cuda", dtype=torch.float32)).requires_grad_(True)
        st_ref = torch.randn(D, device="cuda", dtype=dtype, requires_grad=True)
        seg = torch.zeros(M, device="cuda", dtype=torch.bool)
        seg[0] = False  # deliberately test kernel forcing s_0 = 1!
        if M > 10:
            seg[torch.randint(1, M, (max(1, M // 30),), device="cuda")] = True

        z_ref = z_base.clone().requires_grad_(True)
        y_ref = segment_reset_ema_ref(z_ref, w_ref, seg, st_ref)
        dy = torch.randn_like(y_ref)
        y_ref.backward(dy)

        if non_contig:
            z_tri_leaf = z_base.transpose(1, 2).contiguous().transpose(1, 2).detach().clone().requires_grad_(True)
        else:
            z_tri_leaf = z_base.detach().clone().requires_grad_(True)
        w_tri = w_ref.detach().clone().requires_grad_(True)
        st_tri = st_ref.detach().clone().requires_grad_(True)
        y_tri = segment_reset_ema(z_tri_leaf, w_tri, seg, st_tri)
        y_tri.backward(dy)

        atol, rtol = (2e-2, 2e-2) if dtype == torch.bfloat16 else (1e-4, 1e-4)
        w_atol, w_rtol = (5e-2, 5e-2) if dtype == torch.bfloat16 else (1e-3, 1e-3)
        torch.testing.assert_close(y_tri, y_ref, atol=atol, rtol=rtol)
        torch.testing.assert_close(z_tri_leaf.grad, z_ref.grad, atol=atol, rtol=rtol)
        torch.testing.assert_close(w_tri.grad, w_ref.grad, atol=w_atol, rtol=w_rtol)
        torch.testing.assert_close(st_tri.grad, st_ref.grad, atol=w_atol, rtol=w_rtol)


def test_v2_hybrid_forward_backward_bf16_and_legacy_g1_hybrid_state_dict():
    # Ensure bf16 embedding_bag + unigram order-1 + dual-hash chunk memory work on CUDA
    # (Use _live_gpu_model so zero-init readout heads don't block step-0 trunk/memory grads.)
    for name in ("g1_hybrid", "g1_hybrid_v2", "g1_hybrid_v2_d12", "g1_hybrid_v2_t30"):
        cfg = dataclasses.replace(VARIANTS[name], seq_len=1024)
        model = _live_gpu_model(cfg)
        with torch.no_grad():
            if model.embed.ngram_gain is not None:
                model.embed.ngram_gain.fill_(0.2)
            if model.chunk_memory is not None:
                model.chunk_memory.gain.fill_(0.2)
        x = torch.randint(0, 256, (2, 1024), device="cuda")
        y = torch.roll(x, -1, 1)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            nll, aux = model(x, y)
        (nll.mean() + aux.mean()).backward()
        assert torch.isfinite(nll).all()
        assert model.embed.byte_embed.weight.grad is not None and torch.isfinite(model.embed.byte_embed.weight.grad).all()
        if model.trie_readout is not None:
            g = model.trie_readout.prefix_embed.weight.grad
            assert g is not None and torch.isfinite(g).all() and g.abs().sum() > 0
        if model.chunk_memory is not None:
            g = model.chunk_memory.embed.weight.grad
            assert g is not None and torch.isfinite(g).all() and g.abs().sum() > 0
        del model
        torch.cuda.empty_cache()

    # Check exact state_dict compatibility with historical hnet3_g1_hybrid_s2000 checkpoint
    repo_root = Path(__file__).resolve().parents[2]
    ckpt = repo_root / "ablation_results/hnet3_g1_hybrid_s2000/final_model.pt"
    if ckpt.exists():
        payload = torch.load(ckpt, map_location="cuda", weights_only=False)
        legacy = build_model(VARIANTS["g1_hybrid"]).cuda()
        legacy.load_state_dict(payload["model"], strict=True)
        del legacy
        torch.cuda.empty_cache()


def test_g1_hybrid_v2_microbatch_24_headroom():
    for mb in (12, 24):
        cfg = VARIANTS["g1_hybrid_v2"]
        model = _live_gpu_model(cfg)
        model.compile_parts()
        model.prepare("cuda")
        x = torch.randint(0, 256, (mb, 8192), device="cuda")
        y = torch.roll(x, -1, 1)
        torch.cuda.reset_peak_memory_stats()
        for _ in range(3):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                nll, aux = model(x, y)
            (nll.sum() + aux.sum()).backward()
            model.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        reps = 6
        for _ in range(reps):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                nll, aux = model(x, y)
            (nll.sum() + aux.sum()).backward()
            model.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        ms = 1000.0 * (time.perf_counter() - t0) / reps
        est_step = ms * (216 / mb)
        peak = torch.cuda.max_memory_allocated() / 2**30
        print(f"MB_BENCH g1_hybrid_v2 mb={mb}: {ms:.1f} ms/mb, est {est_step:.0f} ms/step, peak={peak:.2f} GiB")
        assert peak < 30.0
        del model
        torch.cuda.empty_cache()


def test_fa4_varlen_matches_flex_and_benchmarks_v3():
    from pretraining.hnet3.model import _fa4_varlen_attn, build_doc_block_mask

    torch.manual_seed(0)
    # Build packed varlen sequence with 4 documents of varying lengths (total 1024)
    lens = [137, 300, 200, 387]
    M, H, D = sum(lens), 4, 128
    cu_list = [0]
    doc_ids = []
    for i, ln in enumerate(lens):
        cu_list.append(cu_list[-1] + ln)
        doc_ids.extend([i] * ln)
    cu_i32 = torch.tensor(cu_list, device="cuda", dtype=torch.int32)
    cu_cpu = cu_i32.to(dtype=torch.int64).cpu()
    doc_id = torch.tensor(doc_ids, device="cuda", dtype=torch.long)
    mask_2d = (torch.arange(M, device="cuda")[:, None] >= torch.arange(M, device="cuda")[None, :]) & (
        doc_id[:, None] == doc_id[None, :]
    )

    q = torch.randn(1, M, H, D, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    k = torch.randn(1, M, H, D, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    v = torch.randn(1, M, H, D, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    y_ref = torch.nn.functional.scaled_dot_product_attention(
        q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), attn_mask=mask_2d, scale=0.12
    ).transpose(1, 2)
    dy = torch.randn_like(y_ref)
    y_ref.backward(dy)
    dq_ref, dk_ref, dv_ref = q.grad.clone(), k.grad.clone(), v.grad.clone()

    q.grad = k.grad = v.grad = None
    y_fa4 = _fa4_varlen_attn(q, k, v, cu_i32, cu_cpu, scale=0.12, window=None)
    y_fa4.backward(dy)

    torch.testing.assert_close(y_fa4, y_ref, atol=3e-2, rtol=3e-2)
    torch.testing.assert_close(q.grad, dq_ref, atol=3e-2, rtol=3e-2)
    torch.testing.assert_close(k.grad, dk_ref, atol=3e-2, rtol=3e-2)
    torch.testing.assert_close(v.grad, dv_ref, atol=3e-2, rtol=3e-2)

    # Full-size v3 flex vs v3 fa4 microbenchmark (mb=12, L=8192)
    for name in ("g1_hybrid_v3_factored", "g1_hybrid_v3_full", "g1_hybrid_v3_full_fa4"):
        cfg = VARIANTS[name]
        model = _live_gpu_model(cfg)
        model.compile_parts()
        model.prepare("cuda")
        x = torch.randint(0, 256, (12, 8192), device="cuda")
        y = torch.roll(x, -1, 1)
        torch.cuda.reset_peak_memory_stats()
        for _ in range(3):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                nll, aux = model(x, y)
            (nll.sum() + aux.sum()).backward()
            model.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        reps = 8
        for _ in range(reps):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                nll, aux = model(x, y)
            (nll.sum() + aux.sum()).backward()
            model.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        ms = 1000.0 * (time.perf_counter() - t0) / reps
        peak = torch.cuda.max_memory_allocated() / 2**30
        print(f"V3_BENCH {name}: {ms:.1f} ms/mb, est {ms*18:.0f} ms/step, peak={peak:.2f} GiB")
        del model
        torch.cuda.empty_cache()


def test_v4_pkm_voi_cuda_bf16():
    for name in ("g1_hybrid_pkm", "g1_hybrid_pkm_nl06", "g1_hybrid_v4_voi"):
        cfg = dataclasses.replace(VARIANTS[name], seq_len=1024)
        model = _live_gpu_model(cfg)
        with torch.no_grad():
            model.pkm.gain.fill_(0.2)
        x = torch.randint(0, 256, (2, 1024), device="cuda")
        y = torch.roll(x, -1, 1)
        model.train()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            nll, aux = model(x, y)
        (nll.mean() + aux.mean()).backward()
        assert torch.isfinite(nll).all() and torch.isfinite(aux).all()
        g = model.pkm.values.weight.grad
        assert g is not None and torch.isfinite(g).all() and g.abs().sum() > 0
        assert model.pkm.keys_0.grad is not None and torch.isfinite(model.pkm.keys_0.grad).all()
        del model
        torch.cuda.empty_cache()


def test_eval_scale_segment_reset_ema_and_compiled_lookup_finite():
    from pretraining.hnet3.scan import segment_reset_ema

    # Large-M segment_reset_ema stress check (eval packed capacity up to ~32k).
    torch.manual_seed(0)
    M, D = 32768, 512
    z = torch.randn(1, M, D, device="cuda", dtype=torch.bfloat16)
    w = torch.sigmoid(torch.randn(1, M, 1, device="cuda", dtype=torch.bfloat16))
    starts = torch.rand(1, M, device="cuda") < 0.02
    starts[0, 0] = True
    sv = torch.zeros(D, device="cuda", dtype=torch.bfloat16)
    for _ in range(5):
        out = segment_reset_ema(z, w, starts, sv)
        assert torch.isfinite(out).all()

    # Compiled embed + readout finiteness check (guards F.embedding_bag removal).
    cfg = dataclasses.replace(VARIANTS["g1_hybrid_v2"], seq_len=4096)
    model = _live_gpu_model(cfg)
    model.eval()
    model.compile_parts()
    x = torch.randint(0, 256, (2, 4096), device="cuda")
    x[:, 512] = 256  # include EOT doc boundary
    y = torch.roll(x, -1, 1)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        h = model.part(("embed",), 4096, model.embed)(x, None)
        assert torch.isfinite(h).all()
        for _ in range(3):
            out = model.part(("readout",), 4096, model.readout)(h, y, h, x)
            assert torch.isfinite(out).all()
    del model
    torch.cuda.empty_cache()
