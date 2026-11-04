from __future__ import annotations

import copy
import dataclasses
import json
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from postraining.latent_jepa.model import (Decoder, LatentConfig, LatentModel, MaskedBatchNorm, TokenLM, Transformer,
                                           rollout, sigreg, token_rollout)
from postraining.latent_jepa.runs import Run
from postraining.latent_jepa.task import DIGITS, EOS, GENERAL, PAD, Corpus, GeneralLanguage, SumTask, corrupt

TASKS = [SumTask(), SumTask(terms=5, write_every=2), SumTask(terms=12, write_every=11), SumTask(terms=3,
                                                                                               write_every=1)]
SMALL = dict(dim=32, heads=2, encoder_layers=1, predictor_layers=2, latent_dim=16, projector_hidden=64,
             inverse_hidden=64, sigreg_projections=64)


def gen(seed=0):
    return torch.Generator().manual_seed(seed)


@pytest.mark.parametrize("task", TASKS)
def test_vectorized_build_matches_reference(task):
    numbers = task.sample(300, gen())
    ref, ref_valid = task.traces(numbers)
    out, valid = task.build(numbers)
    assert torch.equal(out, ref) and torch.equal(valid, ref_valid)
    assert torch.equal(out[:, : task.prompt_length], task.prompts(numbers))


@pytest.mark.parametrize("task", TASKS)
def test_reference_completions_grade_correct(task):
    numbers = task.sample(200, gen(1))
    tokens, _ = task.build(numbers)
    completions = tokens[:, task.prompt_length :]
    assert task.grade(completions, numbers).eq(1).all()
    assert task.partial_accuracy(completions, numbers).eq(1).all()


def test_grader_rejects_malformed():
    task = SumTask(terms=2)
    good = task.completion([12, 30])
    assert task.parse_answer(good) == 42
    assert task.parse_answer(good[:-1]) is None  # no EOS
    no_close = [t for t in good if t != 16]
    assert task.parse_answer(no_close) is None
    empty = good[: good.index(15) + 1] + [16, EOS]
    assert task.parse_answer(empty) is None


def test_heldout_split_is_disjoint():
    task = SumTask()
    train = task.sample(4000, gen(2))
    held = task.sample(4000, gen(3), heldout=True)
    assert not task.is_heldout(train).any() and task.is_heldout(held).all()
    assert 0.005 < task.is_heldout(torch.randint(10, 100, (100_000, task.terms))).float().mean() < 0.03


def test_general_language_follows_successors_and_corpus_mixes():
    task = SumTask()
    lang = GeneralLanguage(task, seed=0)
    rows = lang.sample(64, 50, gen(4))
    prev, nxt = rows[:, :-1] - GENERAL, rows[:, 1:]
    assert (lang.successors[prev] == nxt[..., None]).any(-1).all()
    tokens, valid, is_trace = Corpus(task).batch(10, gen(5))
    assert is_trace.sum() == 5 and valid[~is_trace].all() and (tokens[is_trace] == EOS).any(1).all()


def test_corrupt_only_touches_valid_positions():
    task = SumTask()
    tokens, valid = task.build(task.sample(64, gen(6)))
    bad = corrupt(tokens, valid, 0.5, gen(7))
    assert torch.equal(bad[~valid], tokens[~valid]) and (bad != tokens).any() and (bad[valid] < PAD).all()



@pytest.mark.parametrize("window", [1, 3])
def test_windowed_encoder_is_local(window):
    model = LatentModel(LatentConfig(encoder_window=window, **SMALL)).eval()
    tokens = torch.randint(0, 256, (2, 20), generator=gen(8))
    changed = tokens.clone()
    changed[:, 7] = (changed[:, 7] + 1) % 256
    diff = (model.encode(tokens) - model.encode(changed)).abs().amax((0, 2))
    affected = torch.zeros(20, dtype=torch.bool)
    affected[7 : 7 + window] = True
    assert (diff[~affected] == 0).all() and (diff[affected] > 0).all()


def test_latent_noise_trains_on_noisy_histories_but_tracks_clean_statistics():
    base = LatentModel(LatentConfig(self_feed_passes=0, **SMALL))
    noisy = LatentModel(LatentConfig(self_feed_passes=0, latent_noise=0.5, **SMALL))
    noisy.load_state_dict(base.state_dict())
    tokens = torch.randint(0, 256, (4, 20), generator=gen(40))
    valid = torch.ones_like(tokens, dtype=torch.bool)
    torch.manual_seed(0)
    a = base.loss(tokens, valid)
    torch.manual_seed(0)
    b = noisy.loss(tokens, valid)
    assert not torch.allclose(a["pred_tf"], b["pred_tf"])
    torch.testing.assert_close(a["predicted"], b["predicted"])
    for (name, x), y in zip(base.named_buffers(), noisy.buffers()):
        torch.testing.assert_close(x, y, msg=name)
    base.eval(), noisy.eval()
    torch.testing.assert_close(base.loss(tokens, valid)["pred_tf"], noisy.loss(tokens, valid)["pred_tf"])


def test_prototype_anchor_scores_unit_gaussians_and_trains_every_parameter():
    from postraining.latent_jepa.optim import split_parameters

    cfg = LatentConfig(anchor="prototype", sigreg_flat=True, span_weight=0.5, span_max=8, self_feed_passes=0, **SMALL)
    model = LatentModel(cfg)
    assert not hasattr(model, "inverse")
    tokens = torch.randint(0, 256, (4, 20), generator=gen(50))
    valid = torch.ones_like(tokens, dtype=torch.bool)
    valid[0, 15:] = False
    out = model.loss(tokens, valid)
    e = model.encode(tokens, valid).float()
    logits = -0.5 * torch.cdist(e.reshape(-1, e.shape[-1]), model.prototypes.float()).square()
    ce = F.cross_entropy(logits, tokens.reshape(-1), reduction="none")
    torch.testing.assert_close(out["inverse"], ce[valid.reshape(-1)].mean(), atol=1e-3, rtol=1e-4)
    out["loss"].backward()
    assert all(p.grad is not None for p in model.parameters())
    matrices, _, rest = split_parameters(model, model.interface_layers())
    assert any(p is model.prototypes for p in rest) and all(p is not model.prototypes for p in matrices)


def test_thinking_slots_are_inputs_without_targets():
    """``scored`` drops slot positions from the prediction target, the anchor
    and SIGReg (they stay inputs), and from the token arm's CE; an all-valid
    ``scored`` is the default loss."""
    cfg = LatentConfig(anchor="prototype", sigreg_flat=True, span_weight=0.5, span_max=4, self_feed_passes=0, **SMALL)
    torch.manual_seed(0)
    model = LatentModel(cfg).eval()
    tokens = torch.randint(0, 256, (4, 20), generator=gen(51))
    valid = torch.ones_like(tokens, dtype=torch.bool)
    valid[1, 16:] = False
    scored = valid.clone()
    scored[:, 5:8] = False
    torch.manual_seed(1)
    base = model.loss(tokens, valid)
    torch.manual_seed(1)
    same = model.loss(tokens, valid, scored=valid)
    for k in ("pred", "inverse", "sigreg"):
        torch.testing.assert_close(same[k], base[k], rtol=0, atol=0)
    torch.manual_seed(1)
    out = model.loss(tokens, valid, scored=scored)
    e, mu = out["latents"].float(), out["predicted"].float()
    m = scored[:, 1:]
    torch.testing.assert_close(out["pred_tf"], (mu[:, :-1] - e[:, 1:]).square()[m].mean(), rtol=1e-5, atol=1e-6)
    logits = -0.5 * torch.cdist(e.reshape(-1, e.shape[-1]), model.prototypes.float()).square()
    ce = F.cross_entropy(logits, tokens.reshape(-1), reduction="none")
    torch.testing.assert_close(out["inverse"], ce[scored.reshape(-1)].mean(), atol=1e-3, rtol=1e-4)
    assert torch.isfinite(out["sigreg"]) and not torch.equal(out["sigreg"], base["sigreg"])
    lm = TokenLM(256, 32, 2, 2, 20)
    logits = lm(tokens[:, :-1]).float()
    tce = F.cross_entropy(logits.transpose(1, 2), tokens[:, 1:], reduction="none")
    torch.testing.assert_close(lm.loss(tokens, valid, scored=scored)["loss"], tce[m].mean(), rtol=1e-5, atol=1e-6)


def test_predictive_anchor_scores_every_pass_against_frozen_prototypes():
    cfg = LatentConfig(anchor="prototype", predictive_anchor_weight=1.0, self_feed_passes=1, **SMALL)
    model = LatentModel(cfg)
    tokens = torch.randint(0, 256, (4, 20), generator=gen(52))
    valid = torch.ones_like(tokens, dtype=torch.bool)
    valid[1, 12:] = False
    torch.manual_seed(0)
    out = model.loss(tokens, valid)
    # Recompute the teacher-forced pass's term by hand (pass 0 draws no randomness).
    e = model.encode(tokens, valid)
    mu, _ = model.predict(e, valid=valid)
    logits = -0.5 * torch.cdist(mu[:, :-1].reshape(-1, mu.shape[-1]), model.prototypes).square()
    ce = F.cross_entropy(logits, tokens[:, 1:].reshape(-1), reduction="none")
    tf = ce[valid[:, 1:].reshape(-1)].mean()
    assert out["predictive_anchor"] > 0
    model.zero_grad()
    out["predictive_anchor"].backward()
    assert model.prototypes.grad is None or not model.prototypes.grad.any()
    assert model.mu_proj.out.weight.grad.abs().sum() > 0
    # Two passes averaged; the teacher-forced one matches the hand computation.
    model.zero_grad()
    torch.manual_seed(0)
    only_tf = LatentModel(dataclasses.replace(cfg, self_feed_passes=0))
    only_tf.load_state_dict(model.state_dict())
    torch.testing.assert_close(only_tf.loss(tokens, valid)["predictive_anchor"], tf, atol=1e-3, rtol=1e-4)


def test_anchor_options_need_the_prototype_anchor():
    with pytest.raises(ValueError):
        LatentConfig(anchor_noise=0.4, **SMALL)
    with pytest.raises(ValueError):
        LatentConfig(predictive_anchor_weight=1.0, **SMALL)
    model = LatentModel(LatentConfig(anchor="prototype", anchor_noise=0.4, **SMALL))
    tokens = torch.randint(0, 256, (2, 12), generator=gen(53))
    valid = torch.ones_like(tokens, dtype=torch.bool)
    clean = model.eval().loss(tokens, valid)["inverse"]
    assert torch.equal(clean, model.loss(tokens, valid)["inverse"])  # eval scores clean latents
    model.train()
    noisy = [model.loss(tokens, valid)["inverse"] for _ in range(2)]
    assert not torch.equal(noisy[0], noisy[1])


def test_prototype_decoder_picks_the_nearest_prototype():
    from postraining.latent_jepa.model import PrototypeDecoder

    prototypes = torch.nn.Parameter(torch.randn(256, 16, generator=gen(60)))
    z = torch.randn(500, 16, generator=gen(61)) * 2
    nearest = torch.cdist(z, prototypes.detach()).argmin(-1)
    assert torch.equal(PrototypeDecoder(prototypes)(z).argmax(-1), nearest)


def test_contextual_encoder_and_predictor_are_causal():
    model = LatentModel(LatentConfig(encoder_window=0, target_detach=True, **SMALL)).eval()
    tokens = torch.randint(0, 256, (2, 20), generator=gen(9))
    changed = tokens.clone()
    changed[:, 11] = (changed[:, 11] + 1) % 256
    e, e2 = model.encode(tokens), model.encode(changed)
    assert torch.equal(e[:, :11], e2[:, :11]) and not torch.equal(e[:, 11:], e2[:, 11:])
    mu, _ = model.predict(e)
    mu2, _ = model.predict(e2)
    assert torch.equal(mu[:, :11], mu2[:, :11])


def test_contextual_arm_requires_target_detach():
    with pytest.raises(ValueError):
        LatentConfig(encoder_window=0, target_detach=False)


def test_kv_cache_matches_full_forward():
    model = LatentModel(LatentConfig(**SMALL)).eval()
    z = torch.randn(3, 15, 16, generator=gen(10))
    full, _ = model.predict(z)
    caches = model.new_caches()
    parts = [model.predict(z[:, :6], 0, caches)[0]]
    parts.append(model.predict(z[:, 6:9], 6, caches)[0])
    for j in range(9, 15):
        parts.append(model.predict(z[:, j : j + 1], j, caches)[0])
    torch.testing.assert_close(torch.cat(parts, 1), full, atol=1e-5, rtol=1e-5)


def test_rollout_is_its_own_full_forward():
    """The free-run's cached means equal one full predictor pass over
    [prompt latents, sampled latents]: no leakage and no cache drift."""
    task = SumTask(terms=3, write_every=1)
    model = LatentModel(LatentConfig(**SMALL)).eval()
    decoder = Decoder(16, 256).eval()
    numbers = task.sample(4, gen(11))
    run = rollout(model, decoder, task, numbers, noise_scale=1.0, generator=gen(12), max_completion=10)
    mu, _ = model.predict(torch.cat([run.prompt_latents, run.latents], 1))
    plen = task.prompt_length
    torch.testing.assert_close(run.means, mu[:, plen - 1 : plen - 1 + run.means.shape[1]], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(run.latents, run.means + run.noise)
    again = rollout(model, decoder, task, numbers, noise_scale=1.0, generator=gen(12), max_completion=10)
    assert torch.equal(again.latents, run.latents)


def test_bottleneck_rollout_feeds_the_encoding_of_its_decoded_text():
    """Each bottleneck mean is the predictor over the encoding of [prompt,
    decoded tokens so far]: only the tokens cross a step."""
    task = SumTask(terms=3, write_every=1)
    model = LatentModel(LatentConfig(**SMALL)).eval()
    decoder = Decoder(16, 256).eval()
    numbers = task.sample(4, gen(14))
    run = rollout(model, decoder, task, numbers, noise_scale=1.0, generator=gen(15), max_completion=10,
                  bottleneck=True)
    text = torch.cat([task.prompts(numbers), run.tokens], 1)
    mu, _ = model.predict(model.encode(text))
    plen = task.prompt_length
    torch.testing.assert_close(run.means, mu[:, plen - 1 : plen - 1 + run.means.shape[1]], atol=1e-5, rtol=1e-5)
    plain = rollout(model, decoder, task, numbers, noise_scale=1.0, generator=gen(15), max_completion=10)
    assert not torch.allclose(plain.means[:, 1:], run.means[:, 1:])


def test_token_rollout_matches_full_forward():
    task = SumTask(terms=3, write_every=1)
    lm = TokenLM(256, 32, 2, 2, 64).eval()
    numbers = task.sample(4, gen(13))
    tokens, _ = token_rollout(lm, task, numbers, temperature=0)
    prompts = task.prompts(numbers)
    seq = torch.cat([prompts, tokens], 1)
    greedy = lm(seq[:, :-1]).argmax(-1)[:, task.prompt_length - 1 :]
    live = torch.ones_like(tokens, dtype=torch.bool)
    live[:, 1:] = (tokens[:, :-1] != EOS).cumprod(1).bool()
    assert torch.equal(greedy[live], tokens[live])


def test_sigreg_separates_gaussian_from_shifted():
    torch.manual_seed(0)
    x = torch.randn(512, 4, 16)
    valid = torch.ones(512, 4, dtype=torch.bool)
    kw = dict(projections=256, knots=17, positions=4)
    gaussian = sigreg(x, valid, **kw)
    # Under N(0, I), E[n |ecf(t) - phi(t)|^2] = 1 - phi(t)^2 at every knot, so
    # the n-scaled statistic sits at its quadrature, not at zero.
    t = torch.linspace(0, 3, 17)
    trap = torch.full((17,), 2 * 3 / 16)
    trap[[0, -1]] = 3 / 16
    phi = torch.exp(-t.square() / 2)
    null = float((trap * phi * (1 - phi.square())).sum())
    assert abs(float(gaussian) / null - 1) < 0.15
    assert sigreg(x * 3 + 1, valid, **kw) > 50 * gaussian
    masked = valid.clone()
    masked[:, 0] = False  # an all-invalid position does not count
    assert torch.isfinite(sigreg(x, masked, **kw))


def test_masked_batchnorm_matches_batchnorm_on_valid_rows():
    torch.manual_seed(0)
    x = torch.randn(6, 10, 8)
    valid = torch.rand(6, 10) < 0.7
    mine, ref = MaskedBatchNorm(8), torch.nn.BatchNorm1d(8)
    out = mine(x, valid)
    torch.testing.assert_close(out[valid], ref(x[valid]), atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(mine.running_mean, ref.running_mean)
    torch.testing.assert_close(mine.running_var, ref.running_var)
    mine.eval(), ref.eval()
    torch.testing.assert_close(mine(x), ref(x.reshape(-1, 8)).view_as(x), atol=1e-5, rtol=1e-5)


def test_flat_sigreg_pools_every_valid_row():
    torch.manual_seed(0)
    valid = torch.rand(64, 32) < 0.8
    kw = dict(projections=256, knots=17, positions=32)

    def stat(x, **extra):
        torch.manual_seed(1)  # same random projections
        return sigreg(x, valid, **kw, **extra)

    x = torch.randn(1, 32, 16) * 0.9 + 0.4 * torch.randn(64, 32, 16)  # per-position offsets
    # Flat SIGReg sees only the pooled valid rows: permuting them across
    # (row, position) slots leaves it unchanged, but not the per-position test.
    moved = x.clone()
    moved[valid] = x[valid][torch.randperm(int(valid.sum()))]
    torch.testing.assert_close(stat(moved, flat=True), stat(x, flat=True))
    assert not torch.allclose(stat(moved), stat(x))
    # Invalid rows never count.
    poisoned = torch.where(valid[..., None], x, torch.full_like(x, 1e3))
    torch.testing.assert_close(stat(poisoned, flat=True), stat(x, flat=True))
    gaussian = torch.randn(64, 32, 16)
    assert stat(gaussian * 3 + 1, flat=True) > 50 * stat(gaussian, flat=True)


def test_span_terms_pick_the_tokens_between_their_latents():
    torch.manual_seed(0)
    task = SumTask(terms=4, write_every=2)
    model = LatentModel(LatentConfig(span_weight=0.5, span_max=8, span_pairs=16, **SMALL)).train()
    tokens, valid, _ = Corpus(task).batch(32, gen(30))
    captured = {}
    original = model.span_embed.forward

    def spy(window):
        captured["window"] = window
        return original(window)

    model.span_embed.forward = spy
    e = model.encode(tokens, valid)
    out = model.span_terms(tokens, valid, e)
    assert torch.isfinite(out["span_pred"]) and torch.isfinite(out["span_sigreg"])
    window = captured["window"].view(32, 16, 8)
    lengths = (window != PAD).sum(-1)
    assert set(lengths.unique().tolist()) <= {1, 2, 4, 8}
    # Every span is a contiguous run of a row's valid tokens followed by PAD.
    for r in range(32):
        row = tokens[r][valid[r]].tolist()
        for p in range(16):
            k = int(lengths[r, p])
            span = window[r, p, :k].tolist()
            assert (window[r, p, k:] == PAD).all()
            assert any(row[i : i + k] == span for i in range(1, len(row) - k + 1))
    assert LatentConfig(span_max=16).span_lengths == (1, 2, 4, 8, 16)
    with pytest.raises(ValueError):
        LatentConfig(span_max=12)


def test_digit_geometry_tells_a_number_line_from_a_simplex():
    from postraining.latent_jepa.bench import digit_geometry

    torch.manual_seed(0)
    digits = torch.arange(10).repeat(50)
    line = digits.float()[:, None] * torch.tensor([[1.0, 0.0]]) + 0.1 * torch.randn(500, 2)
    simplex = torch.eye(10)[digits] * 5 + 0.1 * torch.randn(500, 10)
    g_line, g_simplex = digit_geometry(line, digits), digit_geometry(simplex, digits)
    # Equal simplex distances leave only noise to correlate.
    assert g_line["numeric_corr"] > 0.95 and abs(g_simplex["numeric_corr"]) < 0.3
    assert g_line["separation"] > 5 and g_simplex["separation"] > 5
    circle = torch.stack([torch.cos(digits * 0.2 * torch.pi), torch.sin(digits * 0.2 * torch.pi)], -1)
    g_circle = digit_geometry(circle + 0.01 * torch.randn(500, 2), digits)
    assert g_circle["circular_corr"] > 0.95 and g_circle["circular_corr"] > g_circle["numeric_corr"]


@pytest.mark.parametrize("window, detach, extra", [(3, False, {}), (0, True, {}),
                                                    (3, False, {"sigreg_flat": True, "span_weight": 0.5,
                                                                "span_max": 8})])
def test_loss_is_finite_and_trains_every_part(window, detach, extra):
    torch.manual_seed(0)
    task = SumTask(terms=4, write_every=2)
    model = LatentModel(LatentConfig(encoder_window=window, target_detach=detach, **SMALL, **extra)).train()
    tokens, valid, _ = Corpus(task).batch(32, gen(14))
    out = model.loss(tokens, valid)
    out["loss"].backward()
    assert all(torch.isfinite(v).all() for v in out.values())
    for name, p in model.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), name


def test_run_rejects_changed_contract(tmp_path):
    tb = tmp_path / "events" / "r"
    run = Run(tmp_path / "r", {"stage": "x", "a": 1}, tb)
    run.save({"step": 3})
    run.close()
    again = Run(tmp_path / "r", {"stage": "x", "a": 1}, tb)
    assert again.resume()["step"] == 3
    again.close()
    with pytest.raises(SystemExit):
        Run(tmp_path / "r", {"stage": "x", "a": 2}, tb)


def test_run_writes_tensorboard_where_asked_and_pins_it(tmp_path):
    run = Run(tmp_path / "r", {"stage": "x"}, tmp_path / "events" / "r")
    run.log(1, {"loss": 1.0})
    run.close()
    assert any((tmp_path / "events" / "r").glob("events.out.tfevents.*"))
    Run(tmp_path / "r", {"stage": "x"}, tmp_path / "events" / "r").close()
    with pytest.raises(SystemExit):
        Run(tmp_path / "r", {"stage": "x"}, tmp_path / "elsewhere")


def test_run_defaults_tensorboard_into_its_own_directory_and_never_tb_logs(tmp_path):
    from postraining.latent_jepa.runs import main_checkout

    run = Run(tmp_path / "r", {"stage": "x"})
    run.log(1, {"loss": 1.0})
    run.close()
    assert any((tmp_path / "r" / "tensorboard").glob("events.out.tfevents.*"))
    assert json.loads((tmp_path / "r" / "manifest.json").read_text())["tensorboard"] == str(
        (tmp_path / "r" / "tensorboard").resolve())
    with pytest.raises(SystemExit):
        Run(tmp_path / "q", {"stage": "x"}, main_checkout() / "tb_logs" / "q")
    assert not (tmp_path / "q").exists() and not (main_checkout() / "tb_logs" / "q").exists()


def test_branched_rollout_shares_prefix_then_diverges():
    task = SumTask(terms=3, write_every=1)
    model = LatentModel(LatentConfig(**SMALL)).eval()
    decoder = Decoder(16, 256).eval()
    numbers = task.sample(3, gen(15))
    run = rollout(model, decoder, task, numbers, noise_scale=1.0, generator=gen(16), max_completion=10, group=4,
                  branch_at=3)
    z = run.latents.view(3, 4, *run.latents.shape[1:])
    assert torch.equal(run.numbers, numbers.repeat_interleave(4, 0))
    assert (z[:, :, :3] == z[:, :1, :3]).all() and (z[:, 1:, 3] != z[:, :1, 3]).any(-1).all()
    mu, _ = model.predict(torch.cat([run.prompt_latents, run.latents], 1))
    plen = task.prompt_length
    torch.testing.assert_close(run.means, mu[:, plen - 1 : plen - 1 + run.means.shape[1]], atol=1e-5, rtol=1e-5)


def test_forced_prefix_uses_common_random_numbers():
    task = SumTask(terms=3, write_every=1)
    model = LatentModel(LatentConfig(**SMALL)).eval()
    decoder = Decoder(16, 256).eval()
    numbers = task.sample(2, gen(17))
    prefix = torch.randn(2, 4, 16, generator=gen(18))
    a = rollout(model, decoder, task, numbers, noise_scale=1.0, generator=gen(19), max_completion=10, prefix=prefix,
                group=3)
    shifted = prefix.clone()
    shifted[:, -1] += 0.5
    b = rollout(model, decoder, task, numbers, noise_scale=1.0, generator=gen(19), max_completion=10,
                prefix=shifted, group=3)
    assert torch.equal(a.latents[:, :4], prefix.repeat_interleave(3, 0))
    width = min(a.noise.shape[1], b.noise.shape[1])
    assert torch.equal(a.noise[:, 4:width], b.noise[:, 4:width]) and (a.noise[:, :4] == 0).all()


def test_benches_run_end_to_end():
    from postraining.latent_jepa.bench import latent_bench, token_bench

    task = SumTask(terms=4, write_every=2)
    corpus = Corpus(task)
    model = LatentModel(LatentConfig(**SMALL))
    values, rows = latent_bench(model, Decoder(16, 256, 32), task, corpus, size=64, group=4, group_prompts=8)
    assert all(v == v for v in values.values()) and rows
    assert values["free_s0.2/mixed"] <= values["free_s0.2/any"]
    assert 0 <= values["readout_clean/predicted_partial_units"] <= 1
    proto = LatentModel(LatentConfig(anchor="prototype", sigreg_flat=True, **SMALL))
    values, rows = latent_bench(proto, Decoder(16, 256, 32), task, corpus, size=64, group=4, group_prompts=8)
    assert all(v == v for v in values.values())
    assert 0 <= values["proto_free_mean/accuracy"] <= 1 and 0 <= values["proto_readout_clean/encoder"] <= 1
    assert any(r["panel"] == "proto_free_mean" for r in rows)
    for s in (0.1, 0.8):
        noisy = {k: values[f"noisy_predicted_s{s:g}/{k}"] for k in ("exact", "neighbour", "digit")}
        assert noisy["exact"] + noisy["neighbour"] <= noisy["digit"] + 1e-6 <= 1 + 1e-6
    values, rows = token_bench(TokenLM(256, 32, 2, 2, 128), task, corpus, size=64, group=4, group_prompts=8)
    assert 0 <= values["greedy/accuracy"] <= 1 and rows
    assert 0 <= values["teacher_forced/answer_units"] <= 1


def test_noisy_digit_readout_separates_exact_neighbour_and_invalid():
    from postraining.latent_jepa.bench import digit_targets, noisy_digit_readout

    task = SumTask()
    tokens, valid = task.build(task.sample(16, gen(30)))
    target = tokens[:, 1:]
    mask = digit_targets(task, tokens, valid)["partial_digits"]
    decoder = Decoder(256, 256)
    with torch.no_grad():
        decoder.net.weight.copy_(torch.eye(256) * 10)
        decoder.net.bias.zero_()
    exact = F.one_hot(target, 256).float()
    off = F.one_hot(torch.where(target < 9, target + 1, target - 1), 256).float()
    values = noisy_digit_readout(decoder, task, tokens, valid, (0.01,), gen(31), exact=exact, off=off,
                                 invalid=F.one_hot(torch.full_like(target, 200), 256).float())
    assert mask.any()
    assert values["noisy_exact_s0.01/exact"] == 1 and values["noisy_exact_s0.01/neighbour"] == 0
    assert values["noisy_off_s0.01/exact"] == 0 and values["noisy_off_s0.01/neighbour"] == 1
    assert values["noisy_invalid_s0.01/digit"] == 0


def test_digit_targets_pick_written_digits():
    from postraining.latent_jepa.bench import digit_targets, teacher_forced_digits
    from postraining.latent_jepa.task import END_ANSWER, EQ, SEMI

    task = SumTask()
    numbers = task.sample(16, gen(24))
    tokens, valid = task.build(numbers)
    masks = digit_targets(task, tokens, valid)
    target = tokens[:, 1:]
    for r in range(16):
        ref = task.completion(numbers[r].tolist())
        units = [int(str(s)[-1]) for s in numbers[r].cumsum(0)[[i for i in range(1, task.terms)
                 if i % task.write_every == 0 or i == task.terms - 1]].tolist()]
        assert target[r][masks["partial_units"][r]].tolist() == units
        assert target[r][masks["answer_units"][r]].tolist() == [units[-1]]
        eqs = [j for j, t in enumerate(ref) if t == EQ]
        partials = [d for i, t in enumerate(ref) if t == SEMI for d in ref[max(j for j in eqs if j < i) + 1 : i]]
        assert target[r][masks["partial_digits"][r]].tolist() == partials
    assert ((target == END_ANSWER) & masks["answer_units"]).sum() == 0
    perfect = teacher_forced_digits(task, target, tokens, valid)
    assert all(v == 1.0 for v in perfect.values())


def test_answer_symbols_and_log_prob_normalize():
    from postraining.latent_jepa.critic import END, IGNORE, NULL_ANSWER, SLOTS, Critic, answer_symbols

    sym = answer_symbols([735, None, 12345, 7])
    assert sym[0].tolist() == [7, 3, 5, END, IGNORE] and sym[1].tolist() == [NULL_ANSWER] + [IGNORE] * 4
    assert sym[2, 0] == NULL_ANSWER and sym[3].tolist()[:2] == [7, END]
    critic = Critic(LatentConfig(**SMALL), hidden=16)
    h = torch.randn(2, 32)
    import itertools
    rows = [[NULL_ANSWER] + [IGNORE] * 4]
    for n in range(5):
        for d in itertools.product(range(10), repeat=n):
            rows.append(list(d) + [END] + [IGNORE] * (4 - n))
    seqs = torch.tensor(rows)
    # The grammar makes the head a distribution over exactly these strings.
    mass = critic.log_prob(h[:, None, :], seqs[None]).exp().sum(1)
    torch.testing.assert_close(mass, torch.ones(2), atol=1e-4, rtol=0)


def test_answer_codec_generalizes_the_head():
    """Any codec's grammar normalizes the head over its answers (a small
    alphabet, enumerated); byte answers encode their UTF-8 span."""
    import itertools

    from postraining.latent_jepa.critic import BYTES, IGNORE, AnswerCodec, Critic, byte_answer_symbols

    sym = byte_answer_symbols(["-3/4", None, "x" * 33, "é"])
    assert sym[0].tolist()[:5] == [*b"-3/4", BYTES.end] and (sym[0, 5:] == IGNORE).all()
    assert sym[1, 0] == BYTES.null and sym[2, 0] == BYTES.null
    assert sym[3].tolist()[:3] == [0xC3, 0xA9, BYTES.end]
    codec = AnswerCodec("tiny", 3, 2)
    critic = Critic(LatentConfig(**SMALL), hidden=16, codec=codec)
    rows = [[codec.null, IGNORE, IGNORE]]
    for n in (0, 1, 2):
        for d in itertools.product(range(3), repeat=n):
            rows.append(list(d) + [codec.end] + [IGNORE] * (2 - n))
    mass = critic.log_prob(torch.randn(2, 32)[:, None, :], torch.tensor(rows)[None]).exp().sum(1)
    torch.testing.assert_close(mass, torch.ones(2), atol=1e-5, rtol=0)
    with pytest.raises(ValueError):
        codec.encode([[3]])


def test_critic_diagonal_matches_forward_and_isolates_own_latent():
    from postraining.latent_jepa.critic import Critic

    torch.manual_seed(0)
    critic = Critic(LatentConfig(**SMALL), hidden=16).double()
    z = torch.randn(2, 9, 16, dtype=torch.double)
    live = z.clone().requires_grad_(True)
    h = critic.diagonal(z, live)
    torch.testing.assert_close(h, critic(z))
    w = torch.randn_like(h)
    (h * w).sum().backward()
    for p in range(9):
        zp = z.clone().requires_grad_(True)
        mask = torch.zeros(1, 9, 1, dtype=torch.double)
        mask[0, p] = 1
        # Full forward, gradient of output p only, w.r.t. input p only.
        out = critic(z + (zp - z) * mask)
        (out[:, p] * w[:, p]).sum().backward()
        torch.testing.assert_close(live.grad[:, p], zp.grad[:, p])


def test_role_positions_pick_the_right_tokens():
    from postraining.latent_jepa.env import Rollout, SumEnv
    from postraining.latent_jepa.task import ANSWER, EQ

    task = SumTask()
    numbers = task.sample(16, gen(22))
    tokens, valid = task.build(numbers)
    comp, cvalid = tokens[:, task.prompt_length :], valid[:, task.prompt_length :]
    ro = Rollout(numbers, None, None, None, None, None, comp, cvalid, None, [], 1, None)
    pos = SumEnv(task, Corpus(task)).role_positions(ro, gen(23))
    rows = torch.arange(16)
    assert (comp[rows, pos["silent_end"]] == EQ).all()
    assert (comp[rows, pos["partial_digit"]] < 10).all() and (comp[rows, pos["term_digit"]] < 10).all()
    before = [comp[r, : pos["partial_digit"][r]].tolist() for r in range(16)]
    assert all(EQ in b[-4:] for b in before)
    assert all(ANSWER in comp[r, : pos["answer_digit"][r]].tolist() for r in range(16))


def test_val_regions_partition_next_token_targets():
    from postraining.latent_jepa.pretrain import regions

    task = SumTask()
    tokens, valid, is_trace = Corpus(task).batch(16, gen(40))
    r = regions(task, valid, is_trace)
    total = r["completion"].long() + r["prompt"].long() + r["general"].long()
    assert torch.equal(total.bool(), valid[:, 1:]) and total.max() == 1
    # The first completion target is <think>, right after the prompt's '='.
    assert (tokens[:, 1:][r["completion"]].view(-1)[:1] == 13).all()
    assert not r["prompt"][~is_trace].any() and not r["general"][is_trace].any()


def _normuon_pair(seed, shapes, splits=()):
    from postraining.latent_jepa.optim import NorMuon

    torch.manual_seed(seed)
    params = [torch.nn.Parameter(torch.randn(*s)) for s in shapes]
    opt = NorMuon(params, lr=0.05, weight_decay=0.01, splits={params[i]: k for i, k in splits})
    return params, opt


def _normuon_steps(params, opt, steps, seed):
    g = gen(seed)
    for _ in range(steps):
        for p in params:
            p.grad = torch.randn(p.shape, generator=g)
        opt.step()


def test_normuon_split_rows_step_like_separate_matrices():
    fused, opt = _normuon_pair(0, [(12, 4)], splits=[(0, 3)])
    parts = [torch.nn.Parameter(fused[0].detach()[4 * i : 4 * (i + 1)].clone()) for i in range(3)]
    from postraining.latent_jepa.optim import NorMuon

    separate = NorMuon(parts, lr=0.05, weight_decay=0.01)
    g = gen(1)
    for _ in range(3):
        grad = torch.randn(12, 4, generator=g)
        fused[0].grad = grad
        for i, p in enumerate(parts):
            p.grad = grad[4 * i : 4 * (i + 1)].clone()
        opt.step()
        separate.step()
    assert torch.allclose(fused[0].detach(), torch.cat([p.detach() for p in parts]), atol=1e-5)


def test_normuon_first_update_is_orthogonal_up_to_lane_balance():
    from postraining.latent_jepa.optim import _normuon_update

    torch.manual_seed(2)
    zero = torch.tensor(0.0)
    for shape in ((16, 16), (32, 8), (8, 32)):
        grad = torch.randn(1, *shape)
        # Lanes run along the longer dimension (modded-nanogpt): rows of a tall
        # matrix, columns of a wide one.
        lane_dim = -1 if shape[0] >= shape[1] else -2
        lanes = (1, shape[0], 1) if lane_dim == -1 else (1, 1, shape[1])
        params = torch.zeros(1, *shape)
        new, _, second = _normuon_update(params, grad, torch.zeros_like(grad), torch.zeros(lanes),
                                         torch.tensor(0.95), torch.tensor(0.95), torch.tensor(1.0), zero)
        u = params - new
        assert second.shape == lanes and (second > 0).all()
        # Polar Express leaves a designed ripple band around the polar factor.
        sv = torch.linalg.svdvals(u[0] / max(1.0, shape[0] / shape[1]) ** 0.5)
        assert sv.min() > 0.5 and sv.max() < 1.5
        # Lanes leave with balanced norms; total norm is the orthogonal one.
        norms = u[0].norm(dim=lane_dim)
        assert norms.std() / norms.mean() < 0.05


def test_normuon_weight_decay_is_cautious():
    from postraining.latent_jepa.optim import _normuon_update

    torch.manual_seed(3)
    grad = torch.randn(1, 8, 8)
    params = torch.randn(1, 8, 8)
    args = (torch.zeros_like(grad), torch.zeros(1, 8, 1), torch.tensor(0.0), torch.tensor(0.95), torch.tensor(0.1))
    plain, _, _ = _normuon_update(params, grad, *args, torch.tensor(0.0))
    decayed, _, _ = _normuon_update(params, grad, *args, torch.tensor(2.0))
    step = params - plain
    same_sign = step * params >= 0
    # Decay touches exactly the entries whose step already shrinks them, at wd * lr * lr_eff.
    assert torch.allclose((plain - decayed)[same_sign], (2.0 * 0.1 * 0.1 * params)[same_sign], atol=1e-6)
    assert torch.equal(plain[~same_sign], decayed[~same_sign])


def test_normuon_state_round_trips():
    from postraining.latent_jepa.optim import NorMuon

    a, opt_a = _normuon_pair(3, [(8, 4), (8, 4), (4, 6)])
    _normuon_steps(a, opt_a, 2, 4)
    b = [torch.nn.Parameter(p.detach().clone()) for p in a]
    opt_b = NorMuon(b, lr=0.05, weight_decay=0.01)
    # As through a checkpoint: state_dict() hands out live references.
    opt_b.load_state_dict(copy.deepcopy(opt_a.state_dict()))
    _normuon_steps(a, opt_a, 2, 5)
    _normuon_steps(b, opt_b, 2, 5)
    assert all(torch.equal(x, y) for x, y in zip(a, b))


def test_split_parameters_routes_matrices_and_tables():
    from postraining.latent_jepa.optim import split_parameters

    lm = TokenLM(256, 32, 2, 2, 128)
    matrices, splits, rest = split_parameters(lm)
    names = {id(p): n for n, p in lm.named_parameters()}
    assert {names[id(p)] for p in rest} >= {"embed.weight", "body.pos"}
    assert all(p.ndim == 2 for p in matrices) and all(p.ndim == 1 or names[id(p)] in ("embed.weight", "body.pos")
                                                       for p in rest)
    assert len(splits) == 2 and all(k == 3 for k in splits.values())
    model = LatentModel(LatentConfig(**SMALL))
    for cfg in ({}, {"span_weight": 0.5, "span_max": 8}):
        model = LatentModel(LatentConfig(**SMALL, **cfg))
        matrices, splits, rest = split_parameters(model, model.interface_layers())
        chosen = {id(p) for p in matrices}
        for layer in model.interface_layers():
            assert id(layer.weight) not in chosen and any(p is layer.weight for p in rest)
        # What stays on NorMuon is hidden: Transformer blocks, projector inputs, inverse middle.
        names = {id(p): n for n, p in model.named_parameters()}
        hidden = {names[id(p)] for p in matrices}
        assert all(".blocks." in n or n in ("encoder_proj.inp.weight", "mu_proj.inp.weight", "span_proj.inp.weight",
                                            "inverse.3.weight") for n in hidden), hidden
        assert len(matrices) + len(rest) == len(list(model.parameters()))


def test_decoder_starts_from_the_pretraining_readout(tmp_path):
    from postraining.latent_jepa.decoder import load_latent
    from postraining.latent_jepa.runs import sha256_file

    task = SumTask()
    cfg = LatentConfig(**SMALL)
    model = LatentModel(cfg)
    probes = torch.nn.ModuleDict({k: Decoder(cfg.latent_dim, cfg.vocab, 32) for k in ("readout", "next")})
    contract = {"stage": "pretrain", "arm": "latent", "task": task.contract(), "config": dataclasses.asdict(cfg)}
    path = tmp_path / "final.pt"
    torch.save({"contract": contract, "model": model.state_dict(), "probes": probes.state_dict()}, path)
    path.with_name("final.pt.sha256").write_text(sha256_file(path))
    _, _, _, _, readout = load_latent(path, "cpu")
    decoder = Decoder(cfg.latent_dim, cfg.vocab, 32)
    decoder.load_state_dict(readout)
    z = torch.randn(5, cfg.latent_dim)
    assert torch.equal(decoder(z), probes["readout"](z))


def test_grader_is_the_frozen_prototypes_for_prototype_checkpoints():
    from postraining.latent_jepa.gate import load_grader
    from postraining.latent_jepa.model import PrototypeDecoder

    model = LatentModel(LatentConfig(anchor="prototype", **SMALL))
    grader, lineage = load_grader(None, model, torch.device("cpu"))
    assert isinstance(grader, PrototypeDecoder) and not grader.training and lineage == "pretrain_prototypes"
    z = torch.randn(7, SMALL["latent_dim"], generator=gen(70))
    torch.testing.assert_close(grader(z), PrototypeDecoder(model.prototypes)(z))
    # A copy: later changes to the model's prototypes do not move the grader.
    with torch.no_grad():
        model.prototypes.add_(1.0)
    assert not torch.allclose(grader(z), PrototypeDecoder(model.prototypes)(z))
    assert not any(p.requires_grad for p in grader.parameters())
    with pytest.raises(SystemExit):
        load_grader(Path("decoder.pt"), model, torch.device("cpu"))
    with pytest.raises(SystemExit):
        load_grader(None, LatentModel(LatentConfig(**SMALL)), torch.device("cpu"))


def test_encoder_last_position_matches_full_window_forward():
    """The windowed encoder computes only the last query in its final block;
    that is the full bidirectional forward's last position."""
    torch.manual_seed(0)
    encoder = Transformer(32, 2, 2, 3, causal=False)
    x = torch.randn(50, 3, 32)
    torch.testing.assert_close(encoder.last(x), encoder(x)[:, -1], rtol=1e-5, atol=1e-6)
    with pytest.raises(ValueError):
        Transformer(32, 2, 2, 3, causal=True).last(x)


def test_segment_layout_restarts_positions_and_blocks_attention():
    from postraining.latent_jepa.model import segment_layout

    segments = torch.tensor([[0, 0, 0, 1, 1, 2], [5, 5, 5, 5, 5, 5]])
    positions, mask = segment_layout(segments)
    assert positions.tolist() == [[0, 1, 2, 0, 1, 0], [0, 1, 2, 3, 4, 5]]
    assert mask.shape == (2, 1, 6, 6)
    assert mask[0, 0, 4].tolist() == [False, False, False, True, True, False]
    assert torch.equal(mask[1, 0], torch.ones(6, 6, dtype=torch.bool).tril())


def test_packed_segments_match_separate_sequences():
    """Two segments packed in one row give the encoder latents and
    predictions each gets alone, for the latent model and the token LM."""
    cfg = LatentConfig(vocab=264, pad_id=262, anchor="prototype", **SMALL)
    model = LatentModel(cfg).eval()
    a = torch.randint(0, 256, (1, 7), generator=gen(80))
    b = torch.randint(0, 256, (1, 5), generator=gen(81))
    a[0, 0] = b[0, 0] = 256
    packed = torch.cat([a, b], 1)
    segments = torch.tensor([[0] * 7 + [1] * 5])
    from postraining.latent_jepa.model import segment_layout

    positions, mask = segment_layout(segments)
    e = model.encode(packed, segments=segments)
    torch.testing.assert_close(e, torch.cat([model.encode(a), model.encode(b)], 1))
    mu, _ = model.predict(e, positions=positions, mask=mask)
    alone = torch.cat([model.predict(model.encode(a))[0], model.predict(model.encode(b))[0]], 1)
    torch.testing.assert_close(mu, alone, atol=1e-5, rtol=1e-5)
    lm = TokenLM(264, 32, 2, 2, 64).eval()
    positions, mask = segment_layout(segments)
    torch.testing.assert_close(lm(packed, positions=positions, mask=mask), torch.cat([lm(a), lm(b)], 1),
                               atol=1e-5, rtol=1e-5)
    valid = torch.ones_like(packed, dtype=torch.bool)
    model.train()
    out = model.loss(packed, valid, segments)
    assert torch.isfinite(out["loss"])


def test_self_feed_keeps_thinking_slot_inputs():
    """Fed passes replace an input with the previous prediction only where
    that prediction had a target: slot inputs stay their encodings."""
    cfg = LatentConfig(self_feed_passes=1, self_feed_fraction=1.0, **SMALL)
    torch.manual_seed(0)
    model = LatentModel(cfg).eval()
    tokens = torch.randint(0, 256, (3, 16), generator=gen(52))
    valid = torch.ones_like(tokens, dtype=torch.bool)
    scored = valid.clone()
    scored[:, 4:7] = False
    out = model.loss(tokens, valid, scored=scored)
    e = model.encode(tokens, valid)
    mu, _ = model.predict(e, valid=valid)
    inputs = torch.cat([e[:, :1], torch.where(scored[:, 1:, None], mu[:, :-1], e[:, 1:])], 1)
    fed, _ = model.predict(inputs, valid=valid)
    m = scored[:, 1:]
    torch.testing.assert_close(out["pred_fed"], (fed[:, :-1] - e[:, 1:]).square()[m].mean(), rtol=1e-5, atol=1e-6)
