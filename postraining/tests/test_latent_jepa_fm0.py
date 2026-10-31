"""FM0's laws, weights and lattice oracles on small hand-checked cases."""

from __future__ import annotations

import torch

from postraining.latent_jepa.env import TextEnv
from postraining.latent_jepa.fm0_law_gap_probe import best_path, cross_slot, gaussian_map, path_counts, resample_map, tilt_weights, weighted_laws
from postraining.latent_jepa.marginal import AnswerLattice, reference
from postraining.tests.test_latent_jepa_rl import PROMPTS, fixed_std, gen, latent_model
from postraining.tests.test_latent_jepa_text import corpus, fake_corpus


def lattice_two_spellings() -> AnswerLattice:
    """Gold of 2 bytes: tokens 1 then 2, or token 3 alone; 4 ends the answer."""
    return AnswerLattice(src=torch.tensor([[0, 1, 0]]), dst=torch.tensor([[1, 2, 2]]), token=torch.tensor([[1, 2, 3]]),
                         edge=torch.ones(1, 3, dtype=torch.bool), length=torch.tensor([2]), end_answer=4, max_length=2)


def test_lattice_oracles_count_spellings_and_take_the_likeliest():
    lattice = lattice_two_spellings()
    assert path_counts(lattice, 3).tolist() == [2.0]
    probs = torch.tensor([[[.0, .5, .1, .4, .0], [.0, .1, .5, .1, .3], [.1, .1, .1, .1, .6]]])
    logp, valid = probs.log(), torch.ones(1, 3, dtype=torch.bool)
    spelled_long, spelled_short = .5 * .5 * .6, .4 * .3
    assert abs(reference(logp, valid, lattice).item() - (spelled_long + spelled_short)) < 1e-6
    assert abs(best_path(logp, valid, lattice).item() - spelled_short) > 1e-3
    assert abs(best_path(logp, valid, lattice).item() - spelled_long) < 1e-6


def test_weights_favour_the_better_rows_and_an_empty_prompt_keeps_behaviour():
    q = torch.cat([torch.linspace(0, .5, 32)[None], torch.zeros(1, 32)]).double()
    w = tilt_weights(q)
    assert (w >= 0).all() and w[0, 15] > w[0, 8] and w[1].sum() == 0
    y = torch.randn(2, 32, 3, 4)
    delta, var, norm = weighted_laws(y, w)
    assert delta[1].abs().sum() == 0 and (var[1] == 1).all() and abs(norm[1].sum().item() - 1) < 1e-9


def test_gaussian_map_at_zero_delta_unit_variance_is_behaviour():
    mu, scale, eps = torch.zeros(4, 2), torch.ones(4, 2), torch.randn(4, 2)
    noise = gaussian_map(torch.zeros(2, 3, 2), None, 2, 1.0)
    assert torch.equal(noise("answer", mu, scale, eps), eps)


def test_resample_draws_only_the_slots_own_weighted_rows():
    y = torch.arange(24.).view(1, 4, 3, 2)
    norm = torch.tensor([[0., 1., 0., 0.]])
    noise = resample_map(y, norm, gen(0))
    mu, scale = torch.zeros(4, 2), torch.ones(4, 2)
    for j in range(3):
        assert torch.equal(noise("answer", mu, scale, None), y[0, 1, j].expand(4, 2))


def test_cross_slot_sees_shared_noise_and_its_null_does_not():
    torch.manual_seed(0)
    shared = torch.randn(4, 512)
    y = torch.zeros(4, 512, 2, 2)
    y[:, :, 0, 0] = y[:, :, 1, 0] = shared
    delta = torch.zeros(4, 2, 2)
    delta[:, :, 0] = 1
    real, null = cross_slot(y, delta, torch.full((4, 512), 1 / 512.), torch.ones(4, 2, dtype=torch.bool), gen(1))
    assert (real > .99).all() and null.abs().mean() < .2


def test_tilted_rollout_runs_on_the_probe_path(tmp_path):
    model, decoder = latent_model()
    model.eval()
    env = TextEnv(corpus(fake_corpus(tmp_path / "c"), slots=0), max_answer=6)
    lattice = env.answer_lattice(PROMPTS, 8, "cpu")
    std = fixed_std(model)
    with torch.no_grad():
        ro = env.rollout(model, decoder, PROMPTS, std=std, group=8, horizon=lattice.horizon, generator=gen(0))
        a = ro.noise.shape[1]
        delta = torch.zeros(len(PROMPTS), a, ro.noise.shape[2])
        same = env.rollout(model, decoder, PROMPTS, std=std, group=8, horizon=lattice.horizon, generator=gen(0),
                           noise_map=gaussian_map(delta, None, 8, 1.0))
    assert torch.equal(ro.latents, same.latents)
