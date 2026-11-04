"""FM9's cross-fit targets never read a row's own fold, and its student learns a nonlinear direction a linear map cannot
but can stall short of it on low-dimensional antipodal targets, on CPU."""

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


def region_problem():
    """Rows and 2-d targets whose sign is set by |x0| > .7: symmetric in x0, so no single line separates the region. A line
    can only get one arm right, which is a cosine of about .5, so .6 separates the plateau from a solved region."""
    torch.manual_seed(1)
    x = torch.randn(6000, 6)
    t = torch.nn.functional.one_hot((x[:, 0].abs() > .7).long(), 2).float() * 2 - 1
    return x, t, torch.arange(5000), torch.arange(5000, 6000)


def test_student_solves_a_region_from_about_half_its_inits_at_a_short_budget():
    # Measured on these data, inits and budget, 2026-11-03: 14 of 30 inits pass .9 and the rest sit on the plateau (job
    # 17103). The band is that count's 95% binomial interval. Below it the fit has lost the nonlinear solution; above it the
    # stall this file documents has gone, so the notes' FM9 recovery entry needs correcting.
    x, t, train, val = region_problem()
    best = []
    for init in range(30):
        torch.manual_seed(1000 + init)
        student, curve = fit_student(x, t, train, val, torch.Generator().manual_seed(init), epochs=30, batch=500, lr=3e-3)
        best.append(max(curve))
        with torch.no_grad():
            assert abs(1 - float(cosine_loss(student(x[val]), t[val])) - max(curve)) < 1e-5  # kept at its best held-out state
    solved = sum(b > .9 for b in best)
    assert 8 <= solved <= 20, sorted(best)
    assert min(best) > .45, sorted(best)  # the worst init still reaches the plateau
    w = torch.linalg.lstsq(torch.cat([x[train], torch.ones(5000, 1)], 1), t[train]).solution
    assert 1 - float(cosine_loss(torch.cat([x[val], torch.ones(1000, 1)], 1) @ w, t[val])) < .6


def test_student_can_stall_with_one_arm_antipodal_through_the_runs_budget():
    # The cosine's gradient vanishes at -1, so a row confidently wrong stops pulling. At the run's learning rate and step
    # count 6 of 30 inits still never pass .9 (job 17103); this is one. Not seen at the run's shape: see the test below.
    x, t, train, val = region_problem()
    student, curve = fit_student(x, t, train, val, torch.Generator().manual_seed(0), epochs=180, batch=500)
    assert max(curve) < .6
    pred = student(x[train]).detach().requires_grad_(True)
    cosine = torch.nn.functional.cosine_similarity(pred, t[train], dim=-1)
    pull = torch.autograd.grad(cosine.sum(), pred)[0].norm(dim=-1)
    wrong, right = cosine < -.9, cosine > .9
    assert .15 < float(wrong.float().mean()) < .35
    arm = x[train][wrong, 0]
    assert max(float((arm > .7).float().mean()), float((arm < -.7).float().mean())) > .9
    assert float(pull[wrong].mean()) < float(pull[right].mean())


def test_student_output_size_is_its_targets():
    # A one-column target would broadcast through the cosine against any fixed output size.
    for d in (1, 3):
        x, t = torch.randn(40, 5), torch.randn(40, d)
        student, _ = fit_student(x, t, torch.arange(30), torch.arange(30, 40), torch.Generator().manual_seed(0), epochs=1)
        assert student(x).shape == (40, d)


def test_student_fits_a_region_at_the_runs_shape_and_budget():
    # The run's row count, widths, folds and default fit arguments; the direction flips with a region of one projection.
    torch.manual_seed(0)
    rows = 245760
    x = torch.randn(rows, 128).half()
    across = torch.nn.functional.normalize(torch.randn(128), dim=0)
    direction = torch.nn.functional.normalize(torch.randn(64), dim=0)
    t = (((x.float() @ across).abs() > .7).float()[:, None] * 2 - 1) * direction
    fold = torch.arange(rows) // (32 * 32) % 4
    train, val = torch.nonzero(fold != 3).squeeze(1), torch.nonzero(fold == 3).squeeze(1)
    student, curve = fit_student(x, t, train, val, torch.Generator().manual_seed(0))
    assert max(curve) > .9
    design = torch.cat([x.float(), torch.ones(rows, 1)], 1)
    w = torch.linalg.lstsq(design[train], t[train]).solution
    assert 1 - float(cosine_loss(design[val] @ w, t[val])) < .6
    with torch.no_grad():
        assert abs(1 - float(cosine_loss(student(x[val]), t[val])) - max(curve)) < 1e-5
