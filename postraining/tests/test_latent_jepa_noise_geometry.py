"""``noise_geometry_probe``'s one-step noise cells: energy, geometry and the rollout hook."""

from __future__ import annotations

import torch

from postraining.latent_jepa.noise_geometry_probe import noise_cells, prototype_basis, structured, tangent, to_radius
from postraining.tests.test_latent_jepa_rl import PROMPTS, gen, latent_model
from postraining.tests.test_latent_jepa_think_rl import envs, varied_std  # noqa: F401 (fixture)


def draws(n=200000, k=16):
    g = torch.Generator().manual_seed(0)
    return torch.randn(n, k, generator=g), torch.randn(n, k, generator=g) + 2.0, torch.randn(32, k, generator=g)


def test_tangent_is_orthogonal_to_mu_and_keeps_energy():
    eps, mu, _ = draws()
    z = tangent(mu, 0.1, eps)
    assert ((z - mu) * mu).sum(-1).abs().max() < 1e-3
    assert abs(float((z - mu).square().sum(-1).mean()) / (0.01 * 16) - 1) < 0.01


def test_to_radius_is_exact():
    _, mu, _ = draws(100)
    torch.testing.assert_close(to_radius(mu, 3.0).norm(dim=-1), torch.full((100,), 3.0))


def test_structured_keeps_trace_and_concentrates_on_the_span():
    eps, mu, prototypes = draws()
    q = prototype_basis(mu, prototypes, 4)
    torch.testing.assert_close(q.transpose(1, 2) @ q, torch.eye(4).expand(len(q), 4, 4), atol=1e-4, rtol=0)
    z = structured(mu, 0.1, eps, q, 3.0)
    assert abs(float((z - mu).square().sum(-1).mean()) / (0.01 * 16) - 1) < 0.01
    inside = (q.transpose(1, 2) @ (z - mu)[..., None]).square().sum((1, 2)).mean() / (z - mu).square().sum(-1).mean()
    assert abs(float(inside) - 9 * 4 / (12 + 36)) < 0.01  # gain 3: 36 of the 48 units of variance
    off = structured(mu, 0.1, eps, q, 0.0)
    assert (q.transpose(1, 2) @ (off - mu)[..., None]).abs().max() < 1e-3


def test_rollout_hook_reproduces_the_policy_and_sees_every_step(envs):
    _, env = envs
    model, decoder = latent_model()
    std = varied_std(model)
    plain = env.rollout(model, decoder, PROMPTS, std=std, generator=gen(3), group=2)
    seen = set()

    def identity(kind, mu, scale, eps):
        seen.add(kind)
        return mu + scale * eps

    hooked = env.rollout(model, decoder, PROMPTS, std=std, generator=gen(3), group=2, noise_map=identity)
    assert seen == {"thought", "answer"}
    assert torch.equal(hooked.latents, plain.latents) and torch.equal(hooked.actions()[0], plain.actions()[0])


def test_every_cell_runs_through_a_rollout_with_and_without_thoughts(envs):
    plain, think = envs
    model, decoder = latent_model()
    std = varied_std(model)
    prototypes = decoder.prototypes.detach().float()
    for env, radius in ((plain, {"answer": 1.0}), (think, {"thought": 1.0, "answer": 1.0})):
        cells = noise_cells(prototypes, radius, rank=2)
        assert ("sphere_thought" in cells) == ("thought" in radius)
        base = env.rollout(model, decoder, PROMPTS, std=std, generator=gen(3), group=2)
        for name, noise_map in cells.items():
            ro = env.rollout(model, decoder, PROMPTS, std=std, generator=gen(3), group=2, noise_map=noise_map)
            assert torch.isfinite(ro.actions()[0]).all(), name
            assert name == "isotropic" or not torch.equal(ro.actions()[0], base.actions()[0]), name
