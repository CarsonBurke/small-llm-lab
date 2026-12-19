"""Contracts of the H-Net family (CPU; GPU compile, causality and training run
in test_hnet_gpu.py through mlq)."""

from __future__ import annotations

import dataclasses
import math

import pytest
import numpy as np
import torch

from pretraining.engine.data import BYTE_EOT
from pretraining.engine.optim import OptimizerConfig, build_optimizers
from pretraining.hnet.family import chunk_length_counts, HNetFamily, boundary_behaviour
from pretraining.hnet.model import (
    LearnedKeys,
    Chunks,
    HNetConfig,
    MainConfig,
    Merge,
    PairRouter,
    SelfRouter,
    StageConfig,
    UnaryRouter,
    build_model,
    capacity_grid,
    chunk_slots,
    chunks_from_ends,
    ema_chunks,
    initialize,
    parse_layout,
    ChunkPool,
    pool_chunks,
    ratio_loss,
    BatchRate,
    stage_lr_scales,
)
from pretraining.hnet.variants import VARIANTS


def test_layout_parsing_matches_upstream_casing():
    assert parse_layout("a1k2T1") == (("a", False), ("k", False), ("k", False), ("t", True))
    for bad in ("x2", "k", "k2 a1"):
        with pytest.raises(ValueError):
            parse_layout(bad)


def test_kda8_main_layout_is_the_base():
    layers = parse_layout(MainConfig().layout)
    assert [m for m, _ in layers] == list("kkktkkkt")
    assert [mlp for _, mlp in layers] == [False, False, False, True] * 2


def reference_ema(z, weight, initial=None):
    out = torch.zeros_like(z)
    previous = torch.zeros_like(z[:, 0]) if initial is None else initial[:, 0]
    for k in range(z.size(1)):
        previous = weight[:, k, None] * z[:, k] + (1 - weight[:, k, None]) * previous
        out[:, k] = previous
    return out


@pytest.mark.parametrize("length", [1, 2, 3, 64, 65, 200, 1024])
@pytest.mark.parametrize("with_initial", [False, True])
def test_ema_equals_the_recurrence_when_selected_p_exceeds_half(length, with_initial):
    torch.manual_seed(length)
    z = torch.randn(2, length, 8)
    weight = 0.5 + 0.5 * torch.rand(2, length)
    initial = torch.randn(2, 1, 8) if with_initial else None
    got = ema_chunks(z, weight, initial)
    torch.testing.assert_close(got, reference_ema(z, weight, initial), atol=1e-5, rtol=1e-5)


def test_ema_at_exactly_half_stays_exact_at_length():
    # The worst admissible weight: the tail after 6 doublings is 2**-64.
    z = torch.randn(1, 4096, 4)
    weight = torch.full((1, 4096), 0.5)
    torch.testing.assert_close(ema_chunks(z, weight), reference_ema(z, weight), atol=1e-5, rtol=1e-4)


def test_ratio_loss_algebra():
    N = 6.0
    p = torch.full((1, 600), 1 / N)
    p[0, :100] = 0.75  # F = 1/6 from these
    p.requires_grad_()
    valid = torch.ones_like(p, dtype=torch.bool)
    loss = ratio_loss(p, valid, N, "eq10", "batch")
    F, G = 100 / 600, p.detach().mean().item()
    assert loss.item() == pytest.approx(N / (N - 1) * ((N - 1) * F * G + (1 - F) * (1 - G)), rel=1e-5)
    loss.backward()
    # dL/dG = N/(N-1) (N F - 1) vanishes at F = 1/N: the paper's known property.
    assert p.grad.abs().max() < 1e-5


def test_ratio_loss_scopes_and_two_sided_gradient():
    p = torch.tensor([[0.9, 0.1, 0.1, 0.1], [0.9, 0.9, 0.9, 0.1]], requires_grad=True)
    valid = torch.ones_like(p, dtype=torch.bool)
    assert ratio_loss(p, valid, 4.0, "eq10", "row").item() != pytest.approx(ratio_loss(p, valid, 4.0, "eq10", "batch").item())
    ratio_loss(p, valid, 4.0, "two_sided", "batch").backward()
    assert (p.grad > 0).all()  # mean p is high: everything is pushed down


@pytest.mark.parametrize("form", ["eq10", "two_sided"])
def test_rows_keep_their_microbatchs_ratio_loss_wherever_they_run(form):
    torch.manual_seed(0)
    p = torch.rand(8, 32).requires_grad_()
    # Differing valid counts, as an inner stage's padded rows have.
    valid = torch.arange(32) < torch.randint(8, 33, (8, 1))
    dealt = torch.arange(8).split(2)
    dealt_loss = sum(ratio_loss(p[rows], valid[rows], 4.0, form, "batch") for rows in dealt)
    dealt_loss.backward()
    expected = p.grad.clone()
    p.grad = None
    detached = p.detach()
    per_row = torch.zeros(8, 3)
    for rows in dealt:
        n = valid[rows].sum().float()
        hard = ((detached[rows] > 0.5) & valid[rows]).sum() / n
        per_row[rows] = torch.stack((hard, torch.where(valid[rows], detached[rows], 0).sum() / n, n))
    # The busiest rows together, the mixing a sorted step does.
    arranged = valid.sum(1).argsort().split(2)
    moved = sum(ratio_loss(p[rows], valid[rows], 4.0, form, "batch", BatchRate(*per_row[rows].unbind(1))) for rows in arranged)
    assert moved.item() == pytest.approx(dealt_loss.item(), rel=1e-5)
    moved.backward()
    assert torch.allclose(p.grad, expected, rtol=1e-4, atol=1e-6)


def test_ratio_loss_ignores_invalid_positions():
    p = torch.tensor([[0.9, 0.1, 0.99, 0.99]])
    valid = torch.tensor([[True, True, False, False]])
    same = ratio_loss(p[:, :2], valid[:, :2], 4.0, "eq10", "batch")
    assert ratio_loss(p, valid, 4.0, "eq10", "batch").item() == pytest.approx(same.item())


def naive_layout(ends: torch.Tensor, capacity: int) -> tuple[list[list[int]], list[list[int]]]:
    selected, routes = [], []
    for row in ends.tolist():
        at = [t for t, e in enumerate(row) if e]
        selected.append(at + [0] * (capacity - len(at)))
        count, route = 0, []
        for e in row:
            count += e
            route.append(count)
        routes.append(route)
    return selected, routes


def test_chunks_match_a_naive_layout():
    torch.manual_seed(0)
    ends = torch.rand(4, 50) < 0.3
    ends[:, 0] = True
    capacity = int(ends.sum(1).max()) + 3
    chunks = chunks_from_ends(ends, capacity, "same")
    selected, routes = naive_layout(ends, capacity)
    assert chunks.end_index.tolist() == selected
    assert chunks.route.tolist() == routes
    assert chunks.valid.sum(1).tolist() == ends.sum(1).tolist()


def test_a_position_reads_only_chunks_selected_at_or_before_it():
    torch.manual_seed(1)
    ends = torch.rand(3, 64) < 0.4
    for alignment, slack in (("same", 0), ("delayed", 1)):
        chunks = chunks_from_ends(ends, 64, alignment)
        for b in range(3):
            for t in range(64):
                k = chunks.route[b, t].item()
                if k:
                    assert chunks.end_index[b, k - 1] <= t - slack
    # Delayed: the firing position itself reads the previous chunk.
    delayed = chunks_from_ends(ends, 64, "delayed")
    same = chunks_from_ends(ends, 64, "same")
    assert (delayed.route[:, 1:] == same.route[:, :-1]).all() and (delayed.route[:, 0] == 0).all()


def test_previous_alignment_selects_the_byte_before_the_firing_one():
    h = torch.arange(10.0).view(1, 10, 1)
    ends = torch.tensor([[1, 0, 0, 1, 0, 1, 0, 0, 0, 0]], dtype=torch.bool)
    chunks = chunks_from_ends(ends, 3, "previous")
    assert pool_chunks(h, ends, chunks, "end", "previous").flatten().tolist() == [0, 2, 4]


def test_mean_pool_averages_each_chunk():
    h = torch.tensor([[1.0, 3.0, 5.0, 7.0, 9.0, 11.0]]).unsqueeze(-1)
    ends = torch.tensor([[0, 1, 0, 0, 1, 0]], dtype=torch.bool)
    chunks = chunks_from_ends(ends, 3, "same")
    pooled = pool_chunks(h, ends, chunks, "mean", "same").flatten()
    assert pooled[:2].tolist() == [2.0, 7.0]  # (1+3)/2, (5+7+9)/3


def test_threshold_fires_at_the_budget_and_prediction_alone_trains_the_router():
    config = dataclasses.replace(
        VARIANTS["m1t1_matched_threshold"], stages=(StageConfig(256, "a1", "a1", 4.0, window=16),), main=MainConfig(dim=256, layout="a1"), seq_len=64
    )
    model = build_model(config)
    initialize(model, 0)
    router = model.stages[0].router
    assert "threshold" in dict(model.named_buffers()) or any("threshold" in k for k in model.state_dict())
    assert model.aux_scale == 0
    inputs = torch.randint(0, 256, (8, 64))
    targets = torch.randint(0, 256, (8, 64))
    with torch.no_grad():
        router.out.bias.add_(3.0)  # the budget holds wherever the logits drift
    model.plan_step(inputs, targets, 8)
    with torch.no_grad():
        p = model.route(0, model.encode(0, model.embed(inputs)), inputs)
    assert (p > 0.5).float().mean().item() == pytest.approx(1 / 4, abs=0.01)


def _rule_model(router, target=4.0):
    config = HNetConfig(stages=(StageConfig(256, "a1", "a1", target, window=16),), main=MainConfig(dim=256, layout="a1"), seq_len=64, router=router)
    model = build_model(config)
    initialize(model, 0)
    return model


def test_stride_cuts_every_target_bytes_whatever_they_are():
    model = _rule_model("stride", 3.0)
    assert model.aux_scale == 0 and not list(model.stages[0].router.parameters())
    p = model.route(0, None, torch.randint(0, 256, (2, 10)))
    assert p[0].tolist() == [1, 0, 1, 0, 0, 1, 0, 0, 1, 0]


def test_word_rule_cuts_after_non_word_bytes_only():
    model = _rule_model("word")
    text = "a_1 b.\xc3"
    p = model.route(0, None, torch.tensor([[ord(c) for c in text] + [BYTE_EOT]]))
    assert p[0].tolist() == [1, 0, 0, 1, 0, 1, 0, 1]


def test_bpe_oracle_cuts_at_each_token_end_and_around_end_of_text():
    model = _rule_model("bpe")
    # " Hello| w|\xf6r|ld", then a stray byte as at a row's edge, end-of-text, " the".
    row = [*" Hello wörld".encode(), 0xa9, BYTE_EOT, *b" the"]
    p = model.route(0, None, torch.tensor([row]))[0]
    assert (p > 0.5).nonzero().flatten().tolist() == [0, 5, 7, 10, 12, 13, 14, 18]
    assert model.route(0, None, torch.tensor([row]))[0].equal(p)
    assert len(model.stages[0].router.remembered) == 1


def _parse(level, budget):
    """The router's parse as a plain walk over the bytes."""
    ends, spent = [], 0.0
    for i, cost in enumerate(level):
        spent += cost
        ends.append(i == 0 or spent >= budget)
        spent = 0.0 if ends[-1] else spent
    return ends


def test_surprise_parse_matches_a_walk_over_the_bytes():
    router = _rule_model("surprise").stages[0].router
    torch.manual_seed(0)
    for budget in (0.5, 3.0, 11.0, 400.0):
        level = torch.rand(5, 257).exp() * torch.rand(5, 1)
        router.threshold.fill_(budget)
        got = router(level).bool().tolist()
        want = [_parse(row.tolist(), budget) for row in level.double()]
        # The first byte is forced and spends nothing further: it closes a chunk of its own.
        assert got == want


def test_surprise_parse_reads_no_later_byte():
    router = _rule_model("surprise").stages[0].router
    router.threshold.fill_(4.0)
    torch.manual_seed(0)
    level = torch.rand(3, 300) * 3 + 0.01
    base = router(level)
    for t in (1, 50, 299):
        changed = level.clone()
        changed[:, t:] = torch.rand_like(changed[:, t:]) * 3 + 0.01
        assert router(changed)[:, :t].equal(base[:, :t])


def test_surprise_runs_long_where_the_predictor_is_sure_and_holds_the_rate():
    router = _rule_model("surprise").stages[0].router
    level = torch.cat([torch.full((1, 200), 4.0), torch.full((1, 200), 0.1)], 1)
    router.threshold.fill_(8.0)
    p = router(level)[0]
    assert p[:200].sum() > 10 * p[200:].sum()
    level = torch.rand(8, 4096).exp()
    for _ in range(5):
        rate = router(level).mean()
        router.calibrate(level, rate)
    assert router(level).mean().item() == pytest.approx(1 / router.target, rel=0.03)


def test_surprise_plan_after_a_step_reads_no_encoder_and_moves_the_budget():
    model = _rule_model("surprise")
    router = model.stages[0].router
    x = torch.randint(0, 256, (4, 64))
    model.surprise_seen.append((x, torch.rand(4, 64) < 0.25, torch.rand(256) + 1))
    before = router.threshold.clone()
    order, rates = model.plan_step(x, x, 2)
    assert sorted(order.tolist()) == [0, 1, 2, 3] and rates == [None, None]
    assert not router.threshold.equal(before) and not model.surprise_seen


def test_model_surprise_starts_as_an_even_stride_and_fits_only_its_head():
    model = _rule_model("model_surprise", target=4.0)
    router = model.stages[0].router
    h = torch.randn(2, 64, 256, requires_grad=True)
    x = torch.randint(0, 256, (2, 64))
    level = router.level(h, x)
    assert level.allclose(torch.full_like(level, math.log(2)))
    router.threshold.fill_(math.log(2) * 3.999)
    assert router(level)[0].nonzero().flatten().tolist()[:4] == [0, 4, 8, 12]
    nll = torch.rand(2, 64)
    router.loss(h, x, nll, torch.ones(2, 64, dtype=torch.bool)).backward()
    assert h.grad is None and router.out.weight.grad.abs().sum() > 0


def test_model_surprise_fits_the_byte_each_state_has_just_read():
    router = _rule_model("model_surprise", target=4.0).stages[0].router
    torch.manual_seed(0)
    h = torch.randn(32, 64, 256)
    # The loss of output t belongs to byte t + 1, so it is a function of state t + 1.
    want = torch.cat([h[:, 1:, 0].abs(), torch.zeros(32, 1)], 1)
    x = torch.zeros(32, 64, dtype=torch.long)
    valid = torch.ones(32, 64, dtype=torch.bool)
    opt = torch.optim.Adam(router.parameters(), 3e-3)
    first = router.loss(h, x, want, valid).item()
    for _ in range(400):
        opt.zero_grad()
        loss = router.loss(h, x, want, valid)
        loss.backward()
        opt.step()
    assert loss.item() < first / 4


def _clustered_states(seed=0, length=512):
    """Rows of states drawn from two far apart points."""
    torch.manual_seed(seed)
    centers = torch.stack([torch.full((36,), 3.0), torch.full((36,), -3.0)])
    which = torch.randint(2, (4, length))
    return centers[which] + torch.randn(4, length, 36) * 0.05, which


def test_learned_keys_name_rows_inside_the_table_and_reserve_the_empty_prefix():
    keys = LearnedKeys(15, 36)
    h, _ = _clustered_states()
    keys.update(h)
    rows = keys(h)
    assert rows.shape == h.shape[:2] and rows.min() >= 1 and rows.max() <= 1 << 15


def test_learned_keys_tell_clusters_apart_and_stay_put_once_fit():
    keys = LearnedKeys(15, 36)
    h, which = _clustered_states()
    for _ in range(200):
        keys.update(h)
    rows = keys(h)
    assert not set(rows[which == 0].tolist()) & set(rows[which == 1].tolist())
    # Each code ends at the mean of its own states, within the data's range.
    used = keys.counts >= 1
    assert keys.codebook[used].abs().max() < 3.5
    before = keys.codebook.clone()
    keys.update(h)
    assert (keys.codebook[used] - before[used]).abs().max() < 0.2


def test_learned_keys_restart_a_code_nothing_reads():
    keys = LearnedKeys(15, 36)
    h, _ = _clustered_states()
    keys.update(h)
    keys.codebook[0, 0] = 1e6
    keys.sums[0, 0] = 1e6
    keys.counts[0, 0] = 0.5
    keys.update(h)
    assert keys.codebook[0, 0].abs().max() < 4


def test_learned_keys_need_bits_that_split_into_parts():
    with pytest.raises(ValueError, match="split"):
        LearnedKeys(14, 36)


def test_entropy_router_meets_the_budget_and_trains_only_its_head():
    model = _rule_model("entropy")
    router = model.stages[0].router
    assert model.aux_scale == 1
    inputs, targets = torch.randint(0, 256, (8, 64)), torch.randint(0, 256, (8, 64))
    with torch.no_grad():
        router.threshold.fill_(-1.0)  # everything fires until the plan sets the level
    model.plan_step(inputs, targets, 8)
    with torch.no_grad():
        p = model.route(0, model.encode(0, model.embed(inputs)), inputs)
    assert (p > 0.5).float().mean().item() == pytest.approx(1 / 4, abs=0.03)
    with torch.no_grad():
        h = model.encode(0, model.embed(inputs))
    h.requires_grad_(True)
    router.loss(h, inputs, targets >= 0).backward()
    assert router.out.weight.grad.abs().sum() > 0
    assert h.grad is None  # the encoder has no second objective


def test_ceiling_is_eq10_above_the_budget_and_nothing_below():
    valid = torch.ones(1, 8, dtype=torch.bool)
    target = 4.0

    def slope(form, fired):
        p = torch.tensor([[0.9] * fired + [0.1] * (8 - fired)], requires_grad=True)
        ratio_loss(p, valid, target, form, "batch").backward()
        return p.grad

    assert slope("ceiling", 1).abs().sum() == 0
    assert slope("ceiling", 2).abs().sum() == 0  # exactly at the budget
    assert torch.allclose(slope("ceiling", 5), slope("eq10", 5))


def test_attention_pool_starts_at_zero_and_reads_only_each_chunks_bytes():
    pool = ChunkPool(1)
    h = torch.tensor([[1.0, 3.0, 5.0, 7.0, 9.0, 11.0]]).unsqueeze(-1)
    ends = torch.tensor([[0, 1, 0, 0, 1, 0]], dtype=torch.bool)
    chunks = chunks_from_ends(ends, 3, "same")
    pool.score.weight.data.zero_(), pool.score.bias.data.zero_()
    pool.value.weight.data.zero_(), pool.value.bias.data.zero_()
    assert pool(h, ends, chunks.route, chunks.valid).abs().max() == 0
    pool.value.weight.data.fill_(1)
    # A uniform score is the mean of each chunk; the unfinished third is not a slot.
    assert pool(h, ends, chunks.route, chunks.valid).flatten().tolist() == [2.0, 7.0, 0.0]
    # Each chunk's score is over its own bytes: only the latest bytes of each gain from a positive slope.
    pool.score.weight.data.fill_(100.0)
    assert pool(h, ends, chunks.route, chunks.valid).flatten()[:2].tolist() == pytest.approx([3.0, 9.0])


@pytest.mark.parametrize("limit", [64, 300, 1024, 8192])
def test_capacity_grid_is_bounded_and_fine(limit):
    grid = capacity_grid(limit)
    assert grid[-1] == limit and all(a < b for a, b in zip(grid, grid[1:]))
    assert all(c % 64 == 0 for c in grid[:-1])
    assert len(grid) <= 8 * math.ceil(math.log2(max(limit, 64) / 64)) + 8
    assert all(b / a <= 2 for a, b in zip(grid, grid[1:]))


def test_chunk_slots_bound():
    assert chunk_slots(8192, 0.5) == 4096
    assert chunk_slots(64, 0.5) == 64
    assert chunk_slots(100, 1.0) == 100


@pytest.mark.parametrize(
    "cls, target", [(PairRouter, 6.0), (UnaryRouter, 4.57), (SelfRouter, 4.57)]
)
@pytest.mark.parametrize("first", ["forced", "start"])
def test_routers_are_causal_and_shaped(cls, target, first):
    torch.manual_seed(0)
    router = cls(32, target, first)
    router.reset()
    h = torch.randn(3, 20, 32)
    p = router(h)
    assert p.shape == (3, 20) and ((p >= 0) & (p <= 1)).all()
    if first == "forced":
        assert (p[:, 0] == 1).all()
    h2 = h.clone()
    h2[:, 11:] = torch.randn(3, 9, 32)
    assert (router(h2)[:, :11] == p[:, :11]).all()


def test_rate_seeking_routers_start_firing_at_the_target():
    """The rate that sets chunk counts is p > 1/2. A bias on mean p alone starts
    with no chunks, and the ratio loss has nothing to act on."""
    torch.manual_seed(0)
    h = torch.randn(4, 2000, 256)
    for cls in (UnaryRouter, SelfRouter):
        for target in (2.0, 4.57, 6.0):
            router = cls(256, target, "start")
            router.reset()
            assert (router(h) > 0.5).float().mean().item() == pytest.approx(1 / target, abs=0.05)


def test_the_unary_start_satisfies_both_ratio_losses():
    torch.manual_seed(0)
    router = UnaryRouter(256, 4.57, "start")
    router.reset()
    p = router(torch.randn(4, 2000, 256))
    assert p.mean().item() == pytest.approx(1 / 4.57, abs=0.08)
    assert p[p > 0.5].mean() > 0.7 and p[p <= 0.5].mean() < 0.3


def test_variants_are_distinct_and_v1_follows_the_paper():
    configs = list(VARIANTS.values())
    assert len({repr(c) for c in configs}) == len(configs)
    assert VARIANTS["v1"].lr_mode == "eq11" and VARIANTS["v1_uniform"].lr_mode == "uniform"
    assert VARIANTS["v1_2stage"].stages[1].encoder == "A1k4" and VARIANTS["v1_2stage"].stages[1].decoder == "k4A1"


def test_pair_router_start_compares_against_a_learned_vector():
    router = PairRouter(16, 4.0, "start")
    router.reset()
    p = router(torch.randn(2, 5, 16))
    assert (p[:, 0] != 1).all()


def test_merge_ste_keeps_the_forward_value_and_passes_gradient():
    config = HNetConfig(stages=(StageConfig(16, "k1", "k1", 4.0),))
    merge = Merge(16, config)
    torch.nn.init.zeros_(merge.residual.weight)
    torch.nn.init.zeros_(merge.residual.bias)
    z = torch.randn(1, 3, 16)
    weight = torch.ones(1, 3)
    route = torch.tensor([[1, 1, 2, 3]])
    c = torch.tensor([[0.9, 0.2, 0.7, 0.8]], requires_grad=True)
    out = merge(z, weight, route, c, torch.zeros(1, 4, 16))
    torch.testing.assert_close(out[0, 1], z[0, 0])  # EMA weight 1: the chunk itself
    out.sum().backward()
    assert c.grad.abs().sum() > 0


@pytest.mark.parametrize("confidence, scaled", [("direct", True), ("none", False)])
def test_merge_confidence_modes(confidence, scaled):
    config = HNetConfig(stages=(StageConfig(16, "k1", "k1", 4.0),), confidence=confidence)
    merge = Merge(16, config)
    torch.nn.init.zeros_(merge.residual.weight)
    torch.nn.init.zeros_(merge.residual.bias)
    z = torch.randn(1, 2, 16)
    c = torch.tensor([[0.5, 0.5]], requires_grad=True)
    out = merge(z, torch.ones(1, 2), torch.tensor([[1, 2]]), c, torch.zeros(1, 2, 16))
    torch.testing.assert_close(out[0, 0], z[0, 0] * (0.5 if scaled else 1.0))
    out.sum().backward()
    assert (c.grad is not None) == scaled


def test_merge_start_vector_serves_positions_before_the_first_chunk():
    config = HNetConfig(stages=(StageConfig(8, "k1", "k1", 4.0),), first="start", dechunk="repeat", confidence="none")
    merge = Merge(8, config)
    torch.nn.init.zeros_(merge.residual.weight)
    torch.nn.init.zeros_(merge.residual.bias)
    torch.nn.init.ones_(merge.start)
    z = torch.zeros(1, 1, 8)
    out = merge(z, torch.ones(1, 1), torch.tensor([[0, 0, 1]]), torch.ones(1, 3), torch.zeros(1, 3, 8))
    assert (out[0, 0] == 1).all() and (out[0, 2] == 0).all()


def test_lr_scales_reproduce_eq11_ratios():
    # 2stage_L: paper's rule gives (2.63, 1.52, 0.72); we normalize to the main.
    config = HNetConfig(
        stages=(StageConfig(1024, "k1", "k1", 3.0), StageConfig(1024, "k1", "k1", 3.0)),
        main=MainConfig(dim=1536),
    )
    scales = stage_lr_scales(config, "eq11")
    assert scales[-1] == 1.0
    assert scales[0] == pytest.approx(2.63 / 0.72, rel=0.02)
    assert scales[1] == pytest.approx(1.52 / 0.72, rel=0.02)
    assert stage_lr_scales(config, "uniform") == (1.0, 1.0, 1.0)


def test_inconsistent_configs_are_refused():
    stage = StageConfig(256, "k1", "k1", 4.0)
    with pytest.raises(ValueError, match="start"):
        HNetConfig(stages=(stage,), alignment="delayed")
    with pytest.raises(ValueError, match="shrink"):
        HNetConfig(stages=(StageConfig(1024, "k1", "k1", 4.0),))
    with pytest.raises(ValueError, match="router"):
        HNetConfig(stages=(stage,), router="psychic")


def test_project_coupling_replaces_the_pad_and_the_residual():
    model = build_model(HNetConfig(stages=(StageConfig(256, "a1", "a2", 4.0),), coupling="project"))
    initialize(model, 0)
    stage = model.stages[0]
    assert stage.pad is None and stage.merge.residual is None
    assert stage.merge.norm.gains.numel() == model.config.main.dim
    live, *rest = [inject.weight for inject in stage.decoder.inject]
    assert live.any() and len(rest) == 1 and not rest[0].any()


def test_string_memory_reads_the_current_chunks_string():
    model = build_model(HNetConfig(stages=(StageConfig(256, "a1", "a1", 4.0),), coupling="project", memory_bits=10))
    initialize(model, 0)
    #                  a   b   c | a   b | a   b   c
    x = torch.tensor([[97, 98, 99, 97, 98, 97, 98, 99]])
    ends = torch.tensor([[0, 0, 1, 0, 1, 0, 0, 1]], dtype=torch.bool)
    p = ends.float() * 0.9 + 0.05
    h = torch.zeros(1, 8, 256)
    _, _, _, chunks, _ = model.select_chunks(0, h, p, torch.ones_like(ends), x)
    ids = chunks.prefix_id[0].tolist()
    assert ids[2] == ids[4] == ids[7] == 0  # an end's prefix is empty
    assert ids[0] == ids[3] == ids[5] != ids[1]  # "a" wherever it starts a chunk
    assert ids[1] == ids[6]  # "ab"


def test_string_memory_needs_project_coupling_and_same_alignment():
    stage = StageConfig(256, "k1", "k1", 4.0)
    with pytest.raises(ValueError, match="string memory"):
        HNetConfig(stages=(stage,), memory_bits=10)
    with pytest.raises(ValueError, match="string memory"):
        HNetConfig(stages=(stage,), coupling="project", memory_bits=10, first="start", alignment="delayed")


def test_pad_coupling_builds_none_of_the_new_parts():
    # New parameters would change the draws of the runs already measured.
    model = build_model(VARIANTS["v2_unary_attn"])
    assert model.memory is None and model.stages[0].lift is None
    assert model.stages[0].pad is not None and model.stages[0].merge.norm is None


def test_a_stages_guard_comes_from_the_row_alone():
    model = build_model(VARIANTS["v2_unary_2stage"])
    assert [model.stage_slots(s, 8192) for s in range(2)] == [4096, 2048]


def test_chunk_measures_read_chunks_the_way_the_blog_shows_them():
    from pretraining.hnet.context import chunk_measures, chunk_starts

    text = b"The order is here. The order is"
    ends = {3, 4, 9, 12, 18, 22, 23, 28}
    assert b"|".join(chunk_starts(text, ends)) == b"The |o|rder |is |here. |The |o|rder |is"
    measures = chunk_measures(text, ends)
    assert measures["bytes_per_chunk"] == len(text) / 9
    assert measures["multiword"] == 0
    assert measures["cut_after_space"] == 1
    assert measures["first_letter_lower"] == 2 / 5 and measures["first_letter_capital"] == 0
    assert measures["first_letter_first_occurrence"] == 1 / 4 and measures["first_letter_later_occurrence"] == 1 / 3
    assert chunk_measures(b"a foot walks", {6})["multiword"] == 1 / 2


def test_router_context_measures_tell_a_rule_from_context():
    from pretraining.hnet.context import flip_rates, repeat_merging, string_disagreement

    # Fires on every space, so it is a rule on the last byte.
    text = np.frombuffer(b"alpha betas gamma " * 30, dtype=np.uint8).astype(np.int64)
    rows = np.stack([text, text])
    valid = np.ones_like(rows, dtype=bool)
    rule = rows == 32
    assert string_disagreement(rows, rule, valid, 4) == 0
    # A word split on its first use only: context, and the same bytes disagree.
    merging = rule.copy()
    merging[:, 2] = True
    assert string_disagreement(rows, merging, valid, 3) > 0
    assert repeat_merging(rows, rule, valid)["repeat_splits_first_use"] == 0
    merged = repeat_merging(rows, merging, valid)
    assert merged["repeat_splits_first_use"] > merged["repeat_splits_later_uses"]
    # An unscored tail counts for nothing.
    valid[:, 200:] = False
    assert string_disagreement(rows, rule, valid, 4) == 0
    base = torch.zeros(2, 4200, dtype=torch.bool)
    spliced = base.clone()
    spliced[:, 2048 + 8] = True  # nine bytes after the splice
    rates = flip_rates(base, spliced, torch.ones_like(base), 2048)
    assert rates["context_flip_1_8"] == 0 and rates["context_flip_9_16"] == pytest.approx(1 / 8)


def test_a_router_encoder_belongs_to_the_byte_stage():
    with pytest.raises(ValueError, match="router_encoder"):
        HNetConfig(stages=(StageConfig(256, "k1", "k1", 2.0), StageConfig(256, "k1", "k1", 2.0, router_encoder="k1")))


def test_chunk_length_counts_real_chunks_and_pools_the_tail():
    ends = torch.zeros(1, 600, dtype=torch.bool)
    ends[0, [2, 4, 590]] = True
    valid = torch.ones_like(ends)
    counts = chunk_length_counts(chunks_from_ends(ends, 8, "same"), valid)
    assert counts[3] == 1 and counts[2] == 1 and counts[256] == 1 and counts.sum() == 3
    valid[0, 500:] = False  # an unscored tail's chunks do not count
    assert chunk_length_counts(chunks_from_ends(ends, 8, "same"), valid).sum() == 2


def test_boundary_behaviour_counts():
    #        a  b sp  c  d  é1 é2  e
    x = [97, 98, 32, 99, 100, 0xC3, 0xA9, 101]
    inputs = torch.tensor([x])
    ends = torch.tensor([[1, 1, 1, 1, 0, 1, 0, 0]], dtype=torch.bool)
    counts = boundary_behaviour(inputs, ends, torch.ones_like(ends))
    assert counts["ends"] == 5
    assert counts["on_space"] == 1
    assert counts["after_space"] == 1  # 'c' follows the space
    assert counts["before_space"] == 1  # 'b' precedes it
    assert counts["splits_utf8"] == 1  # inside 'é'
    assert counts["first_byte_fires"] == 1


@pytest.mark.parametrize("name", sorted(VARIANTS))
def test_every_variant_builds_initializes_and_is_owned_once(name):
    config = dataclasses.replace(VARIANTS[name], ngram_buckets=64)
    model = build_model(config)
    initialize(model, 0)
    family = HNetFamily()
    owned = family.partition(model, None)
    build_optimizers(model, owned.lookup, owned.head, OptimizerConfig(), owned.lr_scale)
    assert model.flop_costs["main"] > 0


def test_lr_scale_assigns_stages():
    model = build_model(VARIANTS["v2_unary_eq11"])
    partition = HNetFamily().partition(model, None)
    scales = stage_lr_scales(model.config, "eq11")
    assert partition.lr_scale("stages.0.encoder.final_norm.gains") == scales[0]
    assert partition.lr_scale("main.final_norm.gains") == scales[1]
    assert partition.lr_scale("byte_embed.weight") == scales[0]
