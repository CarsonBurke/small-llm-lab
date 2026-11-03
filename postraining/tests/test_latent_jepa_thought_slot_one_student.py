"""FM9's cross-fit targets never read a row's own fold, and its student learns a nonlinear direction a linear map cannot,
on CPU."""

from __future__ import annotations

import torch

from postraining.latent_jepa.thought_slot_one_dev import nearest, nearest_mean
from postraining.latent_jepa.thought_slot_one_student import cosine_loss, cross_fit_targets, fit_student


def test_cross_fit_targets_leave_out_the_rows_fold():
    torch.manual_seed(0)
    prompts, rows_per = 400, 3
    bank = torch.randn(prompts, 8)
    fold = torch.arange(prompts) % 4
    total = torch.nn.functional.one_hot(fold, 4).float()  # a target's mass on fold f says it read fold f
    mass = torch.ones(prompts)
    row_prompt = torch.arange(prompts).repeat_interleave(rows_per)
    h = bank[row_prompt] + .1 * torch.randn(len(row_prompt), 8)
    out = cross_fit_targets(h, row_prompt, fold, bank, total, mass, k=16, block=100)
    assert float(out[torch.arange(len(h)), fold[row_prompt]].abs().max()) == 0
    assert torch.allclose(out.sum(-1), torch.ones(len(h)))
    other = torch.nonzero(fold != 0).squeeze(1)
    first = torch.nonzero(fold[row_prompt] == 0).squeeze(1)[:5]
    assert torch.allclose(out[first], nearest_mean(other[nearest(h[first], bank[other], 16)], total, mass))


def test_cosine_loss_counts_a_zero_target_as_orthogonal():
    assert abs(float(cosine_loss(torch.ones(2, 3), torch.zeros(2, 3))) - 1) < 1e-6
    assert abs(float(cosine_loss(torch.ones(2, 3), 2 * torch.ones(2, 3)))) < 1e-6


def test_student_learns_a_direction_set_by_a_region_not_a_line():
    torch.manual_seed(1)
    x = torch.randn(6000, 6)
    region = (x[:, 0].abs() > .7).long()  # symmetric in x0: no linear map separates it
    t = torch.nn.functional.one_hot(region, 2).float() * 2 - 1
    train, val = torch.arange(5000), torch.arange(5000, 6000)
    student, curve = fit_student(x, t, train, val, torch.Generator().manual_seed(0), epochs=30, batch=500, lr=3e-3)
    assert max(curve) > .9
    w = torch.linalg.lstsq(torch.cat([x[train], torch.ones(5000, 1)], 1), t[train]).solution
    linear = 1 - float(cosine_loss(torch.cat([x[val], torch.ones(1000, 1)], 1) @ w, t[val]))
    assert linear < .6
    with torch.no_grad():
        assert abs(1 - float(cosine_loss(student(x[val]), t[val])) - max(curve)) < 1e-5
