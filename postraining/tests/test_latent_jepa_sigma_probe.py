import torch

from postraining.latent_jepa import policy as P
from postraining.latent_jepa.sigma_probe import parse_args, surrogates


class Toy:
    """A rollout stand-in: T free actions z = mu + sigma(h) eps per row."""

    def __init__(self, mu, eps, z, valid):
        self.mu, self.eps, self.z, self.valid = mu, eps, z, valid

    def actions(self):
        return self.z, self.mu, self.eps, self.valid


def test_score_and_pathwise_agree_in_expectation():
    torch.manual_seed(0)
    B, T, k, D = 200_000, 2, 3, 4
    head = P.ThoughtStd(D, k, 0.5)
    with torch.no_grad():
        head.head.weight.normal_(0, 20.0)
        head.head.bias.add_(torch.tensor([0.3, -0.2, 0.1]))
    h = torch.randn(T, D).expand(B, T, D)
    mu = torch.randn(T, k).expand(B, T, k)
    target = torch.randn(T, k)
    with torch.no_grad():
        std = head(h)
    eps = torch.randn(B, T, k)
    z = mu + std * eps
    valid = torch.ones(B, T, dtype=torch.bool)
    valid[:, 1] = torch.rand(B) < 0.7  # a ragged horizon independent of the noise
    q = -((z - target) ** 2 * valid[..., None]).sum((1, 2))  # each action's own reward term
    d = -2 * (z - target) * std * valid[..., None]  # dq / d eps
    ro = Toy(mu, eps, z, valid)
    policy = lambda actor, std_head, r: (mu, std_head(h))  # noqa: E731
    score, pathwise = surrogates(head, ro, d, q - q.mean(), torch.ones(B), valid, policy, None)
    gs = torch.cat([g.flatten() for g in torch.autograd.grad(score, head.parameters(), retain_graph=True)])
    gp = torch.cat([g.flatten() for g in torch.autograd.grad(pathwise, head.parameters())])
    assert torch.nn.functional.cosine_similarity(gs, gp, 0) > 0.99
    assert torch.allclose(gs, gp, rtol=0.05, atol=0.05 * float(gp.abs().max()))


def test_blocks_must_split_batches():
    import pytest

    with pytest.raises(SystemExit):
        parse_args(["--checkpoint", "parent", "--pretrain", "x", "--out", "y", "--start", "0",
                    "--batches", "10", "--blocks", "4"])
