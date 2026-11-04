from __future__ import annotations

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA kernels")

from postraining.latent_jepa.linear_ce import linear_cross_entropy, reference  # noqa: E402
from postraining.latent_jepa.model import prototype_ce  # noqa: E402


def _inputs(n, v, k, seed=0):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    x = (torch.randn(n, k, device="cuda", generator=gen) * 1.5).requires_grad_()
    w = torch.randn(v, k, device="cuda", generator=gen).requires_grad_()
    b = (torch.randn(v, device="cuda", generator=gen) * 3).requires_grad_()
    t = torch.randint(v, (n,), device="cuda", generator=gen)
    return x, w, b, t


@pytest.mark.parametrize("n,v,k", [(32768, 2048, 64), (1000, 264, 64), (77, 50, 16), (130, 300, 40)])
def test_linear_ce_matches_fp64_forward_and_backward(n, v, k):
    x, w, b, t = _inputs(n, v, k)
    g = torch.rand(n, device="cuda")
    ce = linear_cross_entropy(x, w, b, t)
    grads = torch.autograd.grad((ce * g).sum(), (x, w, b))
    leaves = [a.detach().double().requires_grad_() for a in (x, w, b)]
    ref = reference(*leaves, t).double()
    want = torch.autograd.grad((ref * g.double()).sum(), leaves)
    torch.testing.assert_close(ce.double(), ref, atol=3e-2, rtol=1e-3)  # TF32 dots
    for got, exp in zip(grads, want):
        assert float((got.double() - exp).abs().max() / exp.abs().max()) < 1e-2
    again = torch.autograd.grad((linear_cross_entropy(x, w, b, t) * g).sum(), (x, w, b))
    assert all(torch.equal(a, c) for a, c in zip(grads, again))


def test_frozen_weight_gets_no_gradient_and_prototype_ce_compiles():
    x, w, _, t = _inputs(4096, 300, 32)
    ce = prototype_ce(x.view(64, 64, 32), w.detach(), t.view(64, 64))
    (dx,) = torch.autograd.grad(ce.sum(), x)
    xd = x.detach().double().requires_grad_()
    logits = -0.5 * ((xd[:, None, :] - w.detach().double()[None]) ** 2).sum(-1)
    ref = torch.nn.functional.cross_entropy(logits, t, reduction="none")
    torch.testing.assert_close(ce.reshape(-1).double(), ref, atol=3e-2, rtol=1e-3)
    (want,) = torch.autograd.grad(ref.sum(), xd)
    assert float((dx.double() - want).abs().max() / want.abs().max()) < 1e-2  # TF32 dots
    compiled = torch.compile(lambda a, c: prototype_ce(a, c, t.view(64, 64)).sum(), dynamic=False)
    xs, ws = x.detach().requires_grad_(), w.detach().requires_grad_()
    gx, gw = torch.autograd.grad(compiled(xs.view(64, 64, 32), ws), (xs, ws))
    ex, ew = torch.autograd.grad(prototype_ce(xs.view(64, 64, 32), ws, t.view(64, 64)).sum(), (xs, ws))
    # Inductor forms the bias in its own order, which moves TF32 roundings.
    for got, want in ((gx, ex), (gw, ew)):
        assert float((got - want).abs().max() / want.abs().max()) < 1e-2
