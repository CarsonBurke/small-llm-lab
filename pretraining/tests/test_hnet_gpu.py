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
OWN_ROUTER = (StageConfig(256, "a1", "a1", 4.0, window=128, router_encoder="a1"),)
READINGS = [
    dict(router="pair"),
    dict(router="unary"),
    dict(router="self"),
    dict(router="unary", first="start"),
    dict(router="pair", first="start"),
    dict(router="unary", first="start", alignment="delayed"),
    dict(router="pair", alignment="previous"),
    dict(router="unary", pool="mean"),
    dict(router="unary", pool="attn"),
    dict(router="unary", rate_control="threshold"),
    dict(router="unary", ratio_form="ceiling"),
    dict(router="unary", dechunk="repeat"),
    dict(router="self", confidence="direct"),
    dict(router="unary", ngram_orders=(3, 5), ngram_buckets=512),
    dict(router="unary", coupling="project"),
    dict(router="pair", coupling="project", first="start"),
    dict(router="unary", coupling="project", memory_bits=10),
]


COUPLINGS = [dict(), dict(coupling="project"), dict(coupling="project", memory_bits=10)]
COUPLING_IDS = ["pad", "project", "memory"]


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
            if model.memory is not None:
                model.memory.chunk_gain.fill_(0.5)
                model.memory.prefix_gain.fill_(0.5)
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
@pytest.mark.parametrize("stages", [ONE, TWO, OWN_ROUTER], ids=["1stage", "2stage", "own_router"])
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


@pytest.mark.parametrize("router", ["stride", "word", "entropy", "surprise", "model_surprise"])
def test_a_future_byte_never_moves_a_score_under_a_fixed_rule(router):
    model = model_for(HNetConfig(stages=ONE, main=ATTENTION_MAIN, seq_len=512, router=router))
    torch.manual_seed(0)
    x = torch.randint(0, 256, (4, 512), device="cuda")
    y = torch.randint(0, 256, (4, 512), device="cuda")
    model.plan_step(x, y, 4)
    base = nll(model, x, y)
    require_chunking(model)
    for t in (5, 200, 400):
        changed = x.clone()
        changed[:, t:] = torch.randint(0, 256, changed[:, t:].shape, device="cuda")
        other = nll(model, changed, y)
        assert (other[:, :t] == base[:, :t]).all(), f"leak from byte {t}"


@pytest.mark.parametrize("variant", ["v1", "v2_unary_2stage_local", "v2_unary_attn_project_own_router"])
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


@pytest.mark.parametrize("coupling", COUPLINGS, ids=COUPLING_IDS)
def test_every_part_compiles_and_gradients_reach_the_routers(coupling):
    config = HNetConfig(stages=TWO, main=MainConfig(), seq_len=1024, router="unary", **coupling)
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


def test_a_router_with_its_own_stack_learns_through_it_and_its_decisions_do_not_read_ngrams():
    config = HNetConfig(stages=OWN_ROUTER, main=ATTENTION_MAIN, seq_len=512, router="unary", ngram_orders=(3, 5), ngram_buckets=512)
    model = model_for(config)
    model.compile_parts()
    x = torch.randint(0, 256, (2, 512), device="cuda")
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out, aux = model(x, x)
        direct = model.byte_stage_probability(x)
    (out.sum() + model.aux_scale * aux.sum()).backward()
    assert torch.equal(direct > 0.5, model.last_trace[0].p > 0.5)
    assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in model.stages[0].router_encoder.parameters() if p.ndim == 2 and p.any())
    before = direct.clone()
    with torch.no_grad():
        model.ngram_embed.weight.zero_()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        assert torch.equal(model.byte_stage_probability(x), before)


@pytest.mark.parametrize("variant", ["v2_unary", "v2_unary_attn_2stage_memory"])
def test_chunk_probe_reads_each_text_at_every_stage_whatever_follows_it(variant):
    from pretraining.hnet.context import chunk_probe
    from pretraining.hnet.probe_texts import PROBE_TEXTS

    model = model_for(dataclasses.replace(VARIANTS[variant], seq_len=4096, ngram_buckets=512, memory_bits=VARIANTS[variant].memory_bits and 10))
    model.compile_parts()
    model.eval()
    stages = len(model.stages)
    fill = torch.randint(0, 256, (6, 4096))
    first = chunk_probe(model, model, fill, 3)
    second = chunk_probe(model, model, fill.flip(0), 3)
    for name, text in PROBE_TEXTS.items():
        for s in range(stages):
            assert first[f"chunks_{name}_s{s}"].replace("|", "") == text.replace("|", "").encode("utf8").decode("utf8", "replace")
            assert first[f"chunks_{name}_s{s}"] == second[f"chunks_{name}_s{s}"]
            assert first[f"probe_{name}_s{s}_bytes_per_chunk"] > 0


@pytest.mark.parametrize("variant", ["v2_unary", "v2_unary_attn_memory"])
def test_component_timing_covers_every_part_without_leaving_a_trace(variant):
    model = model_for(dataclasses.replace(VARIANTS[variant], seq_len=1024, ngram_buckets=512, memory_bits=VARIANTS[variant].memory_bits and 10))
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


@pytest.mark.parametrize("coupling", COUPLINGS, ids=COUPLING_IDS)
@pytest.mark.parametrize("stages", [ONE, TWO, OWN_ROUTER], ids=["one_stage", "two_stage", "own_router"])
def test_arranging_a_step_only_saves_padding(stages, coupling):
    """Rows sorted by `plan_step`: the gradient of the microbatches they were dealt
    to, in f32 because bf16's rounding depends on the batch shape, and fewer slots."""
    model = model_for(HNetConfig(stages=stages, main=ATTENTION_MAIN, seq_len=512, router="unary", **coupling)).float()
    x = torch.randint(0, 256, (8, 512), device="cuda")
    y = torch.roll(x, -1, 1)

    def backward(inputs, targets, **kwargs) -> int:
        nll, aux = model(inputs, targets, **kwargs)
        (nll.sum() + model.aux_scale * aux.sum()).backward()
        return model.last_trace[-1].capacity

    dealt = [backward(x[i : i + 2], y[i : i + 2]) for i in range(0, 8, 2)]
    require_chunking(model)
    expected = {name: p.grad.clone() for name, p in model.named_parameters() if p.grad is not None}
    model.zero_grad(set_to_none=True)
    order, step_rates = model.plan_step(x, y, 2)
    assert sorted(order.tolist()) == list(range(8))
    groups = order.split(2)
    arranged = [backward(x[rows], y[rows], step_rates=rates) for rows, rates in zip(groups, step_rates)]
    assert max(arranged) == max(dealt) and sum(arranged) <= sum(dealt)
    if len(stages) == 1:  # the order is of the innermost stage's chunks
        assert arranged == sorted(arranged)
    parameters = dict(model.named_parameters())
    assert expected.keys() == {name for name, p in parameters.items() if p.grad is not None}
    for name, grad in expected.items():
        assert (parameters[name].grad - grad).norm() <= 1e-4 * grad.norm(), name


def test_arranging_a_step_keeps_the_inner_guards_decisions():
    """An inner stage firing everywhere, so its guard binds and decides which ends
    survive. Those decisions must not depend on who shares the microbatch."""
    config = HNetConfig(stages=TWO, main=ATTENTION_MAIN, seq_len=1024, router="unary")
    model = model_for(config).float()
    with torch.no_grad():
        model.stages[1].router.out.bias.fill_(8.0)
    x = torch.randint(0, 256, (8, 1024), device="cuda")
    y = torch.roll(x, -1, 1)

    def backward(inputs, targets, **kwargs) -> None:
        nll, aux = model(inputs, targets, **kwargs)
        (nll.sum() + model.aux_scale * aux.sum()).backward()

    for i in range(0, 8, 2):
        backward(x[i : i + 2], y[i : i + 2])
    assert model.last_stats["s1_dropped_end_fraction"] > 0
    expected = {name: p.grad.clone() for name, p in model.named_parameters() if p.grad is not None}
    model.zero_grad(set_to_none=True)
    order, step_rates = model.plan_step(x, y, 2)
    for rows, rates in zip(order.split(2), step_rates):
        backward(x[rows], y[rows], step_rates=rates)
    parameters = dict(model.named_parameters())
    for name, grad in expected.items():
        assert (parameters[name].grad - grad).norm() <= 1e-4 * grad.norm(), name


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


@pytest.mark.parametrize("coupling", COUPLINGS, ids=COUPLING_IDS)
def test_compiled_equals_eager(coupling):
    config = HNetConfig(stages=TWO, main=ATTENTION_MAIN, seq_len=512, router="self", **coupling)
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
    assert train and "s0_chunks_per_byte" in train[-1] and train[-1]["flops_per_byte"] > 0
    assert (run_dir / "source" / "hnet" / "model.py").exists()
    payload = torch.load(run_dir / "final_model.pt", weights_only=False)
    identity = resolve_checkpoint(payload)
    assert (identity.family, identity.variant, identity.declared) == ("hnet", "v2_unary", True)
    model = family.build(family.config(args))
    model.load_state_dict(payload["model"], strict=True)


def test_learned_keys_train_a_step_name_rows_causally_and_compile():
    config = dataclasses.replace(VARIANTS["m1t1_budget_learned15"], seq_len=512)
    model = model_for(config)
    torch.manual_seed(0)
    x = torch.randint(0, 256, (4, 512), device="cuda")
    y = torch.randint(0, 256, (4, 512), device="cuda")
    model.train()
    model.plan_step(x, y, 4)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        loss, aux = model(x, y)
    (loss.sum() + model.aux_scale * aux.sum()).backward()
    assert loss.isfinite().all() and model.memory.keys.ready
    assert model.last_stats["memory_rows_read"] > 16
    assert model.memory.prefix_embed.weight.grad is None or model.memory.prefix_gain.grad is not None
    model.zero_grad(set_to_none=True)
    model.eval()
    base = nll(model, x, y)
    changed = x.clone()
    changed[:, 300:] = torch.randint(0, 256, changed[:, 300:].shape, device="cuda")
    assert (nll(model, changed, y)[:, :300] - base[:, :300]).abs().max() < 0.05


@pytest.mark.parametrize("variant", ["m1t1_matched_bpe", "m1t1_matched_bpe_delayed"])
def test_bpe_oracle_trains_a_step_with_a_token_rate(variant):
    config = dataclasses.replace(VARIANTS[variant], seq_len=512)
    model = model_for(config)
    text = list(("The cutting of language into tokens is older than the models that read them. " * 8).encode()[:512])
    x = torch.tensor([text] * 4, device="cuda")
    y = torch.cat([x[:, 1:], x[:, :1]], 1)
    model.plan_step(x, y, 4)
    loss = nll(model, x, y).mean()
    rate = model.last_trace[0].ends.float().mean().item()
    assert 0.1 < rate < 0.4 and loss.isfinite()
