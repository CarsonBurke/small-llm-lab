"""``think_necessity.py`` and ``text.episode_rollout``'s thought ablations:
forced or noise-free thoughts change only what they name, and every
Gaussian draw is still taken, so the answer draws stay the control's."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from postraining.latent_jepa.think_necessity import (METRICS, burn_thought_draws, derangement, holm, paired,
                                                       residual_swap, token_swap_sources, thoughts)
from postraining.tests.test_latent_jepa_rl import PROMPTS, gen, latent_model
from postraining.tests.test_latent_jepa_think_rl import K, envs, varied_std  # noqa: F401 (fixture)


def test_forcing_every_slot_to_its_own_thoughts_is_the_control(envs):
    _, env = envs
    model, decoder = latent_model()
    std = varied_std(model)
    control = env.rollout(model, decoder, PROMPTS, std=std, generator=gen(6), group=2)
    again = env.rollout(model, decoder, PROMPTS, std=std, generator=gen(6), group=2, think_forced=thoughts(control),
                        think_override=torch.ones(K, dtype=torch.bool))
    torch.testing.assert_close(again.latents, control.latents, rtol=0, atol=0)
    assert torch.equal(again.tokens, control.tokens)


def test_one_forced_slot_keeps_the_earlier_thoughts_and_every_draw(envs):
    _, env = envs
    model, decoder = latent_model()
    std = varied_std(model)
    control = env.rollout(model, decoder, PROMPTS, std=std, generator=gen(7), group=2)
    zero = torch.zeros_like(thoughts(control))
    ro = env.rollout(model, decoder, PROMPTS, std=std, generator=gen(7), group=2, think_forced=zero,
                     think_override=torch.arange(K) == 1)
    t, c = thoughts(ro), thoughts(control)
    torch.testing.assert_close(t[:, 0], c[:, 0], rtol=0, atol=0)
    assert (t[:, 1] == 0).all() and not torch.allclose(t[:, 2], c[:, 2])
    # Common random numbers: the same noise on every later draw, thoughts and answers.
    torch.testing.assert_close(ro.think_noise, control.think_noise, rtol=0, atol=0)
    width = min(ro.noise.shape[1], control.noise.shape[1])
    both = (ro.valid[:, :width] & control.valid[:, :width])
    torch.testing.assert_close(ro.noise[:, :width][both], control.noise[:, :width][both], rtol=0, atol=0)


def test_noise_free_thoughts_are_their_means_and_the_answer_draws_stay(envs):
    _, env = envs
    model, decoder = latent_model()
    std = varied_std(model)
    control = env.rollout(model, decoder, PROMPTS, std=std, generator=gen(8), group=2)
    ro = env.rollout(model, decoder, PROMPTS, std=std, generator=gen(8), group=2, thought_noise=False)
    torch.testing.assert_close(thoughts(ro), ro.think_means, rtol=0, atol=0)
    torch.testing.assert_close(ro.think_noise, control.think_noise, rtol=0, atol=0)
    assert not torch.allclose(thoughts(control), control.think_means)


def test_thought_ablations_are_validated(envs):
    plain, env = envs
    model, decoder = latent_model()
    z = torch.zeros(len(PROMPTS), K, model.cfg.latent_dim)
    for kw in ({"think_override": torch.ones(K, dtype=torch.bool)}, {"think_forced": z},
               {"think_forced": z, "think_override": torch.ones(K + 1, dtype=torch.bool)}):
        with pytest.raises(ValueError):
            env.rollout(model, decoder, PROMPTS, **kw)
    with pytest.raises(ValueError):
        plain.rollout(model, decoder, PROMPTS, thought_noise=False)


def test_derangement_moves_every_prompt_once():
    for n in (2, 7, 4608):
        d = derangement(n, 0)
        assert sorted(d.tolist()) == list(range(n)) and not (d == np.arange(n)).any()
    assert np.array_equal(derangement(50, 0), derangement(50, 0))


def test_paired_differences_and_their_strata():
    a = {"reward": [1.0, 0.0, 1.0, 0.0], "sampled_rewards": [[1, 0], [0, 0], [1, 1], [0, 1]]}
    b = {"reward": [0.0, 0.0, 1.0, 0.0], "sampled_rewards": [[0, 0], [0, 0], [1, 1], [0, 0]]}
    out = paired(a, b, ["x", "x", "y", "y"], np.random.default_rng(0), draws=200)
    assert out["deterministic"]["mean"] == pytest.approx(0.25)
    assert out["sampled"]["mean"] == pytest.approx(0.25)
    assert out["pass_at_samples"]["mean"] == pytest.approx(0.5)
    assert all(out[k]["lo"] <= out[k]["mean"] <= out[k]["hi"] for k in METRICS)


@pytest.mark.parametrize("decode_sample", [False, True])
def test_control_is_rl_decide_draw_for_draw_and_conditions_cover_every_slot(envs, decode_sample):
    from postraining.latent_jepa.rl import decide
    from postraining.latent_jepa.think_necessity import decide_all

    plain, env = envs
    model, decoder = latent_model()
    std = varied_std(model)
    ref = decide("latent", model, decoder, std, env, PROMPTS, 3, 11, None, decode_sample)
    out, diagnostics = decide_all(model, std, decoder, env, plain, PROMPTS, 3, 11, decode_sample)
    for key in ("answer", "reward", "sampled_answers", "sampled_rewards"):
        assert out["control"][key] == ref[key]
    assert set(out) == {"control", "mean", "answer_mean", "zero", "foreign", "no_think", "panel_mean", "token_swap", "residual_swap",
                        "std_x0.5", "std_x2", *(f"foreign_slot{j}" for j in range(K))}
    # Noise-free thoughts or answers leave the deterministic run (no noise) unchanged.
    assert out["mean"]["reward"] == out["control"]["reward"] == out["answer_mean"]["reward"] == out["std_x2"]["reward"]
    assert all(len(o["sampled_rewards"]) == len(PROMPTS) and all(len(s) == 3 for s in o["sampled_rewards"])
               for o in out.values())
    assert len(diagnostics["thought_tokens"]["slots"]) == K and diagnostics["thought_tokens"]["answer_distance"] > 0
    for key in ("deterministic", "sampled"):
        assert 0 <= diagnostics[key]["token_swap_coverage"] <= 1 and 0 <= diagnostics[key]["residual_swap_token_kept"] <= 1


def test_no_think_after_the_burned_thought_draws_takes_the_controls_answer_noise(envs):
    plain, env = envs
    model, decoder = latent_model()
    std = varied_std(model)
    control = env.rollout(model, decoder, PROMPTS, std=std, generator=gen(9), group=2)
    rows = len(PROMPTS) * 2
    aligned = plain.rollout(model, decoder, PROMPTS, std=std, group=2,
                            generator=burn_thought_draws(gen(9), rows, K, model.cfg.latent_dim, "cpu"))
    unaligned = plain.rollout(model, decoder, PROMPTS, std=std, generator=gen(9), group=2)
    width = min(aligned.noise.shape[1], control.noise.shape[1])
    both = aligned.valid[:, :width] & control.valid[:, :width]
    assert both.any()
    torch.testing.assert_close(aligned.noise[:, :width][both], control.noise[:, :width][both], rtol=0, atol=0)
    assert not torch.allclose(unaligned.noise[:, :width][both], control.noise[:, :width][both])


def test_noise_free_answers_are_their_means_and_the_thoughts_stay(envs):
    _, env = envs
    model, decoder = latent_model()
    std = varied_std(model)
    control = env.rollout(model, decoder, PROMPTS, std=std, generator=gen(10), group=2)
    ro = env.rollout(model, decoder, PROMPTS, std=std, generator=gen(10), group=2, answer_noise=False)
    torch.testing.assert_close(thoughts(ro), thoughts(control), rtol=0, atol=0)
    torch.testing.assert_close(ro.latents[ro.valid], ro.means[ro.valid], rtol=0, atol=0)
    width = min(ro.noise.shape[1], control.noise.shape[1])
    both = ro.valid[:, :width] & control.valid[:, :width]
    torch.testing.assert_close(ro.noise[:, :width][both], control.noise[:, :width][both], rtol=0, atol=0)
    with pytest.raises(ValueError):
        env.rollout(model, decoder, PROMPTS, answer_noise=False)


def test_token_swaps_keep_the_token_and_move_to_another_prompt():
    tokens = np.array([[3, 1], [3, 2], [4, 1], [3, 1], [5, 5], [4, 2]])
    for draws in (1, 2):
        src = token_swap_sources(tokens, draws, 0)
        rows = np.arange(len(tokens))
        for s in range(2):
            moved = src[:, s] != rows
            assert (tokens[src[:, s], s] == tokens[:, s]).all() and (rows[moved] % draws == src[moved, s] % draws).all()
            assert (rows[moved] // draws != src[moved, s] // draws).all() or draws == 1
            assert sorted(src[:, s].tolist()) == rows.tolist()  # a permutation
    src = token_swap_sources(tokens, 1, 0)
    assert src[4, 0] == 4 and (src[[0, 1, 3], 0] != [0, 1, 3]).all()  # a singleton class stays


def test_residual_swap_keeps_the_prototype_and_takes_the_foreign_residual():
    model, decoder = latent_model()
    protos = decoder.prototypes.float()
    z, zf = torch.randn(6, model.cfg.latent_dim, generator=gen(13)), torch.randn(6, model.cfg.latent_dim, generator=gen(14))
    out = residual_swap(decoder, z, zf)
    torch.testing.assert_close(out - protos[decoder(z).argmax(-1)], zf - protos[decoder(zf).argmax(-1)])


def test_holm_adjusts_step_down():
    adj = holm({"a": 0.01, "b": 0.04, "c": 0.03})
    assert adj == pytest.approx({"a": 0.03, "c": 0.06, "b": 0.06})


def test_paired_reports_each_modules_effect():
    a = {"reward": [1.0, 0.0, 1.0, 0.0], "sampled_rewards": [[1, 0], [0, 0], [1, 1], [0, 1]]}
    b = {"reward": [0.0, 0.0, 1.0, 0.0], "sampled_rewards": [[0, 0], [0, 0], [1, 1], [0, 0]]}
    out = paired(a, b, ["x", "x", "y", "y"], np.random.default_rng(0), draws=200)
    assert out["modules"]["x"]["deterministic"]["mean"] == pytest.approx(0.5)
    assert out["modules"]["y"]["sampled"]["mean"] == pytest.approx(0.25)
    assert out["modules"]["x"]["questions"] == 2
    assert out["deterministic"]["lo"] <= 0.25 <= out["deterministic"]["hi"] and 0 < out["deterministic"]["p"] <= 1


def test_a_scaled_sigma_draws_the_same_noise_at_the_scaled_size(envs):
    from postraining.latent_jepa.think_necessity import ScaledStd

    _, env = envs
    model, decoder = latent_model()
    std = varied_std(model)
    control = env.rollout(model, decoder, PROMPTS, std=std, generator=gen(12), group=2)
    ro = env.rollout(model, decoder, PROMPTS, std=ScaledStd(std, 2.0), generator=gen(12), group=2)
    torch.testing.assert_close(ro.think_noise, control.think_noise, rtol=0, atol=0)
    # The first thought's state is the prompt's: the same mean, twice the displacement.
    first = thoughts(ro)[:, 0] - ro.think_means[:, 0]
    torch.testing.assert_close(first, 2 * (thoughts(control)[:, 0] - control.think_means[:, 0]))
