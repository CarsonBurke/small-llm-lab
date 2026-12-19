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
