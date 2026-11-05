"""GPU contracts of H-Net (queue through mlq): compile, causality, realized
telemetry, the padding and capacity invariants, and the full engine path.

The chunked KDA kernel is causal only up to rounding (test_hbyte_gpu.py), so
exact causality is checked with attention-only stacks and KDA against a noise
bound. Invariants that hold only up to rounding run on an f32 model, where their
bounds can be tight: in bf16, a shape or compile change alone moves a score by
about 0.02 nats and a router's p by about 5e-4, which flips boundaries at the
threshold.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
from pathlib import Path

import pytest
import torch

from pretraining.hnet.family import HNetFamily
from pretraining.hnet.model import HNetConfig, MainConfig, StageConfig, build_model, capacity_grid, initialize
from pretraining.hnet.variants import VARIANTS

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")

ATTENTION_MAIN = MainConfig(layout="a1T1", mlp_hidden=512)
ONE = (StageConfig(256, "a1", "a1", 4.0, window=128),)
TWO = (StageConfig(256, "a1", "a1", 3.0, window=128), StageConfig(256, "a1", "a1", 2.0, window=64))
READINGS = [
    dict(router="pair"),
    dict(router="unary"),
    dict(router="self"),
    dict(router="unary", first="start"),
    dict(router="pair", first="start"),
    dict(router="unary", first="start", alignment="delayed"),
    dict(router="pair", alignment="previous"),
    dict(router="unary", pool="mean"),
    dict(router="unary", dechunk="repeat"),
    dict(router="self", confidence="direct"),
    dict(router="unary", ngram_orders=(3, 5), ngram_buckets=512),
]


def model_for(config: HNetConfig, trained: bool = True):
    """A model whose zero-init paths are live: at initialization the head,
    every residual branch and the skip are zero, so a leak would be invisible."""
    model = build_model(config).cuda()
    initialize(model, 0)
    if trained:
        generator = torch.Generator(device="cuda").manual_seed(0)
        with torch.no_grad():
            for p in model.parameters():
                if p.ndim == 2 and not p.any():
                    p.normal_(std=0.05, generator=generator)
    model.prepare("cuda", lengths=(config.seq_len,))
    return model


def require_chunking(model, floor: int = 8) -> None:
    """A causality or parity check says nothing about a path that never ran."""
    for trace in model.last_trace:
        assert trace.ends.sum().item() >= floor


def nll(model, x, y):
    with torch.autocast("cuda", dtype=torch.bfloat16):
        return model(x, y)[0]


def ends(model) -> list[torch.Tensor]:
    return [trace.ends.clone() for trace in model.last_trace]


@pytest.mark.parametrize("reading", READINGS, ids=lambda r: "-".join(str(v) for v in r.values()))
@pytest.mark.parametrize("stages", [ONE, TWO], ids=["1stage", "2stage"])
def test_a_future_byte_never_moves_an_earlier_score(stages, reading):
    """Exact, in attention-only stacks: changing byte t leaves every score of
    bytes <= t unchanged, in training (router live) and with the same weights."""
    config = HNetConfig(stages=stages, main=ATTENTION_MAIN, seq_len=512, **reading)
    model = model_for(config)
    torch.manual_seed(0)
    x = torch.randint(0, 256, (4, 512), device="cuda")
    y = torch.randint(0, 256, (4, 512), device="cuda")
    base = nll(model, x, y)
    require_chunking(model)
    for t in (5, 200, 400):
        changed = x.clone()
        changed[:, t:] = torch.randint(0, 256, changed[:, t:].shape, device="cuda")
        other = nll(model, changed, y)
        # Position t - 1 scores byte t: it has read only bytes < t.
        assert (other[:, :t] == base[:, :t]).all(), f"leak from byte {t}"
        assert (other[:, t:] != base[:, t:]).any()


@pytest.mark.parametrize("variant", ["v1", "v2_unary_2stage_local"])
def test_kda_stacks_are_causal_to_rounding(variant):
    config = dataclasses.replace(VARIANTS[variant], seq_len=1024, ngram_buckets=512)
    model = model_for(config)
    torch.manual_seed(1)
    x = torch.randint(0, 256, (2, 1024), device="cuda")
    y = torch.randint(0, 256, (2, 1024), device="cuda")
    changed = x.clone()
    changed[:, 700:] = torch.randint(0, 256, changed[:, 700:].shape, device="cuda")

    def moved(score) -> torch.Tensor:
        base, base_ends = score(x), ends(model)
        other, other_ends = score(changed), ends(model)
        assert torch.equal(base_ends[0][:, :700], other_ends[0][:, :700])
        return (other[:, :700] - base[:, :700]).abs()

    served = moved(lambda inputs: nll(model, inputs, y))
    assert served.max() < 0.05 and served.mean() < 2e-3
    model.float()
    assert moved(lambda inputs: model(inputs, y)[0]).max() < 2e-3


def test_padding_capacity_does_not_change_any_score():
    """A row's chunks must not depend on the rows it is batched with, whose
    chunk counts set the capacity."""
    config = HNetConfig(stages=ONE, main=ATTENTION_MAIN, seq_len=512, router="pair")
    model = model_for(config).float()
    torch.manual_seed(2)
    # All-equal bytes: pair cosines near 1, few chunks. Random bytes: many.
    quiet = torch.full((1, 512), 97, device="cuda")
    noisy = torch.randint(0, 256, (1, 512), device="cuda")
    y = torch.randint(0, 256, (1, 512), device="cuda")
    alone = model(quiet, y)[0]
    capacity_alone = model.last_trace[0].capacity
    together = model(torch.cat([quiet, noisy]), torch.cat([y, y]))[0]
    assert model.last_trace[0].capacity > capacity_alone
    assert (together[0] - alone[0]).abs().max() < 1e-4


def test_unscored_context_bytes_still_chunk():
    config = HNetConfig(stages=ONE, main=ATTENTION_MAIN, seq_len=512, router="pair")
    model = model_for(config)
    x = torch.randint(0, 256, (2, 512), device="cuda")
    y = torch.randint(0, 256, (2, 512), device="cuda")
    base = nll(model, x, y)
    masked = y.clone()
    masked[:, :100] = -100
    other = nll(model, x, masked)
    assert (other[:, 100:] == base[:, 100:]).all()


def test_guard_is_causal_and_reported():
    config = HNetConfig(stages=ONE, main=ATTENTION_MAIN, seq_len=512, router="unary", max_chunk_fraction=0.125)
    model = model_for(config, trained=False)
    with torch.no_grad():  # force every byte to fire
        model.stages[0].router.out.bias.fill_(10.0)
    x = torch.randint(0, 256, (2, 512), device="cuda")
    nll(model, x, x)
    trace = model.last_trace[0]
    assert trace.ends.sum(1).max() <= 64
    assert model.last_stats["s0_dropped_end_fraction"] > 0.8


def test_every_part_compiles_and_gradients_reach_the_routers():
    config = HNetConfig(stages=TWO, main=MainConfig(), seq_len=1024, router="unary")
    model = model_for(config)
    model.compile_parts()
    x = torch.randint(0, 256, (2, 1024), device="cuda")
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out, aux = model(x, x)
    (out.sum() + model.aux_scale * aux.sum()).backward()
    assert model.graphs_compiled() > 0
    for s, stage in enumerate(model.stages):
        assert stage.router.out.weight.grad.abs().sum() > 0, f"stage {s}"
    grads = [p.grad for p in model.parameters()]
    assert all(g is not None and g.isfinite().all() for g in grads if g is not None)
    assert sum(g is None for g in grads) == 0


def test_component_timing_covers_every_part_without_leaving_a_trace():
    model = model_for(dataclasses.replace(VARIANTS["v2_unary"], seq_len=1024))
    model.compile_parts()
    x = y = torch.randint(0, 256, (2, 1024), device="cuda")
    timing = HNetFamily().component_timing(model, x, y)
    assert {"ms_embed", "ms_encoder_0", "ms_decoder_0", "ms_merge_0", "ms_main", "ms_readout", "ms_total"} <= timing.keys()
    assert all(value > 0 for key, value in timing.items() if key != "ms_other")
    assert "part" not in vars(model) and model.collect_stats
    assert all(p.grad is None for p in model.parameters())


def test_stats_are_only_collected_when_asked():
    model = model_for(dataclasses.replace(VARIANTS["v2_unary"], seq_len=1024))
    x = y = torch.randint(0, 256, (2, 1024), device="cuda")
    model.collect_stats = False
    with torch.autocast("cuda", dtype=torch.bfloat16):
        model(x, y)
    assert model.last_stats == {}
    model.collect_stats = True
    with torch.autocast("cuda", dtype=torch.bfloat16):
        model(x, y)
    assert model.last_stats


def test_walking_the_capacity_grid_stays_compiled():
    """Blocks share a code object, so lengths and grad modes share dynamo's
    recompile budget. Running out must raise, and a real walk must not run out."""
    import torch._dynamo.config as dynamo_config

    config = HNetConfig(stages=ONE, main=ATTENTION_MAIN, seq_len=512, router="unary")
    model = model_for(config)
    model.compile_parts()
    assert dynamo_config.fail_on_recompile_limit_hit
    assert dynamo_config.recompile_limit >= 4096 and dynamo_config.accumulated_recompile_limit >= 4096
    main = model.compiled[("main",)]
    for capacity in capacity_grid(256):
        x = torch.randn(2, capacity, 512, device="cuda")
        mask = model.mask_for(model.main, capacity, "cuda")
        for grad in (False, True):
            with torch.set_grad_enabled(grad), torch.autocast("cuda", dtype=torch.bfloat16):
                main(x, mask)


def test_compiled_equals_eager():
    config = HNetConfig(stages=TWO, main=ATTENTION_MAIN, seq_len=512, router="self")
    model = model_for(config).float()
    x = torch.randint(0, 256, (2, 512), device="cuda")
    eager = model(x, x)[0]
    eager_ends = ends(model)
    require_chunking(model)
    model.compile_parts()
    compiled = model(x, x)[0]
    assert all(map(torch.equal, eager_ends, ends(model)))
    assert (compiled - eager).abs().max() < 1e-4


def test_engine_runs_a_family_end_to_end(tmp_path: Path, monkeypatch):
    """The whole path on a real row shape: the corpus, the loop, the checkpoint
    header. A contract check, not evidence about the model."""
    from families import get_family, resolve_checkpoint
    from pretraining.engine.loop import run
    from pretraining.train import parse_args

    root = Path(__file__).resolve().parents[2]
    monkeypatch.chdir(root)
    family, args = parse_args(
        "--family hnet --variant v2_unary --name contract --step-budget 3 --schedule-steps 10 --val-every 3 "
        f"--log-every 1 --rows-per-step 12 --microbatch 12 --results-root {tmp_path}".split()
    )
    assert family.key == get_family("hnet").key
    result = run(family, args)
    assert result["final_step"] == 3
    run_dir = tmp_path / "ablation_results" / "contract"
    records = [json.loads(line) for line in (run_dir / "metrics.jsonl").read_text().splitlines()]
    train = [r for r in records if r["type"] == "train"]
    assert train and "s0_bytes_per_chunk" in train[-1] and train[-1]["flops_per_byte"] > 0
    assert (run_dir / "source" / "hnet" / "model.py").exists()
    payload = torch.load(run_dir / "final_model.pt", weights_only=False)
    identity = resolve_checkpoint(payload)
    assert (identity.family, identity.variant, identity.declared) == ("hnet", "v2_unary", True)
    model = family.build(family.config(args))
    model.load_state_dict(payload["model"], strict=True)
