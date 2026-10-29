from __future__ import annotations

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA kernels")

from postraining.latent_jepa.model import sigreg  # noqa: E402
from postraining.latent_jepa.sketch import reference_sketch, sketch  # noqa: E402

DT, KNOTS = 3 / 16, 17


def _inputs(g, n, m, seed=0):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    p = (torch.randn(g, n, m, device="cuda", generator=gen) * 1.5).requires_grad_()
    w = (torch.rand(g, n, device="cuda", generator=gen) > 0.2).float()
    return p, w / w.sum(1, keepdim=True)


@pytest.mark.parametrize("shape", [(1, 32768, 1024), (3, 1000, 70), (2, 63, 5)])
def test_sketch_matches_fp64_reference_forward_and_backward(shape):
    p, w = _inputs(*shape)
    gr = torch.randn(shape[0], shape[2], KNOTS, device="cuda")
    gi = torch.randn_like(gr)
    real, imag = sketch(p, w, DT, KNOTS)
    (real * gr + imag * gi).sum().backward()
    p64 = p.detach().double().requires_grad_()
    r64, i64 = reference_sketch(p64, w.double(), DT, KNOTS)
    (r64 * gr.double() + i64 * gi.double()).sum().backward()
    torch.testing.assert_close(real.double(), r64, atol=2e-6, rtol=0)
    torch.testing.assert_close(imag.double(), i64, atol=2e-6, rtol=0)
    scale = p64.grad.abs().max()
    assert float((p.grad.double() - p64.grad).abs().max() / scale) < 1e-5


def test_sketch_is_bitwise_repeatable():
    p, w = _inputs(1, 20000, 512)
    a = sketch(p, w, DT, KNOTS)
    b = sketch(p, w, DT, KNOTS)
    assert all(torch.equal(x, y) for x, y in zip(a, b))
    g1 = torch.autograd.grad(sum(x.sum() for x in a), p)[0]
    g2 = torch.autograd.grad(sum(x.sum() for x in sketch(p, w, DT, KNOTS)), p)[0]
    assert torch.equal(g1, g2)


@pytest.mark.parametrize("flat", [True, False])
def test_sigreg_on_cuda_matches_the_cpu_form_and_compiles(flat):
    torch.manual_seed(0)
    x = torch.randn(64, 40, 16, device="cuda")
    x[3] *= 3
    valid = torch.rand(64, 40, device="cuda") > 0.1
    kw = dict(projections=256, knots=KNOTS, positions=8, flat=flat)

    def run(device, fn=sigreg):
        torch.manual_seed(1)
        xx = x.to(device).clone().requires_grad_()
        value = fn(xx, valid.to(device), **kw)
        value.backward()
        return value.detach().cpu(), xx.grad.cpu()

    torch.manual_seed(1)
    cuda_value, cuda_grad = run("cuda")
    # The CPU form draws the same projections from the CPU generator, so
    # compare against the reference on CUDA instead: same draws, torch math.
    import postraining.latent_jepa.model as M

    original = M.sketch
    M.sketch = reference_sketch
    try:
        ref_value, ref_grad = run("cuda")
    finally:
        M.sketch = original
    torch.testing.assert_close(cuda_value, ref_value, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(cuda_grad, ref_grad, rtol=1e-4, atol=1e-7)
    # Inductor draws its own random numbers unless told to fall back to
    # eager's; the projections must be the same draws to compare.
    with torch._inductor.config.patch(fallback_random=True):
        compiled_value, compiled_grad = run("cuda", torch.compile(sigreg, dynamic=False))
    torch.testing.assert_close(compiled_value, cuda_value, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(compiled_grad, cuda_grad, rtol=1e-4, atol=1e-7)
