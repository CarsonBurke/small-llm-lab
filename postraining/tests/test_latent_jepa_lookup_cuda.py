from __future__ import annotations

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA kernels")

from postraining.latent_jepa import lookup  # noqa: E402
from postraining.latent_jepa.model import Embedding  # noqa: E402


def _index(n, rows, seed=0):
    """Skewed ids: one very frequent id (PAD-like), a few common, a long tail."""
    gen = torch.Generator().manual_seed(seed)
    index = torch.randint(rows, (n,), generator=gen)
    index[torch.rand(n, generator=gen) < 0.3] = rows - 2
    index[torch.rand(n, generator=gen) < 0.1] = 7
    return index.cuda()


@pytest.mark.parametrize("n,rows,dim", [(98304, 2048, 128), (5000, 264, 128), (777, 50, 40), (3, 2048, 128),
                                        (lookup.SEGMENT * 3 + 5, 17, 64)])
def test_lookup_backward_matches_fp64_index_add(n, rows, dim):
    index = _index(n, rows)
    grad = torch.randn(n, dim, device="cuda")
    got = lookup.lookup_backward(index, grad, rows)
    want = torch.zeros(rows, dim, dtype=torch.float64).index_add_(0, index.cpu(), grad.double().cpu())
    assert got.shape == (rows, dim) and got.dtype == torch.float32
    scale = want.abs().max().clamp(min=1)
    assert float((got.double().cpu() - want).abs().max() / scale) < 1e-5
    assert torch.equal(got, lookup.lookup_backward(index, grad, rows))


def test_embedding_gradient_on_cuda_matches_cpu_and_compiles():
    torch.manual_seed(0)
    emb = Embedding(300, 32)
    index = _index(4096, 300).view(64, 64)
    upstream = torch.randn(64, 64, 32)
    emb(index.cpu()).backward(upstream)
    cpu = emb.weight.grad.clone()
    emb = emb.cuda()
    emb.weight.grad = None
    torch.compile(lambda i: emb(i), dynamic=False)(index).backward(upstream.cuda())
    torch.testing.assert_close(emb.weight.grad.cpu(), cpu, rtol=1e-5, atol=1e-5)
