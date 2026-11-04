"""The latent arm's RL policy: one diagonal Gaussian draw per completion
latent, z = mu(h) + sigma(h) * eps, with both the mean and the standard
deviation functions of the predictor state h that produced them. There is
no second perturbation on top of the draw: the sampled z is the action that
is decoded, fed back and credited.

The parameterization follows the repository's main-lineage Gaussian actors:

- ``initial_std`` is the per-coordinate standard deviation at
  initialization, set directly (MLQ 15383 and earlier set a vector-level
  magnitude, initial_std * sqrt(k), as ``postraining/latent_thought.py``
  does; 0.8 there is 0.1 here at k = 64);
- the state dependence is the memory-write actor's sigma head
  (``postraining/memory_carry.py`` in the memory-write-actor worktree):
  sigma(h) = softplus(W unit_rms(h) / D + b) per coordinate, W zero and
  b = softplus^-1(initial_std), so a fresh policy is exactly the
  state-independent one; built without drawing from the global RNG, so
  every module constructed after it initializes as it would without it;
- sigma is trained by the return through the likelihood ratio only (no
  entropy target), and evaluation decides at the mean.
"""

from __future__ import annotations

import copy
import math

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.nn.utils import skip_init

POLICY_SCHEMA = "state_dependent_diagonal_gaussian_single_draw/v1"
_RMS_EPS = 1e-6


def softplus_inverse(value: float) -> float:
    """``x`` with ``softplus(x) = value`` (``value > 0``)."""
    if not (math.isfinite(value) and value > 0.0):
        raise ValueError("softplus takes only finite positive values")
    return value + math.log(-math.expm1(-value))


class ThoughtStd(nn.Module):
    """sigma(h) (..., k) from the predictor state h (..., D)."""

    def __init__(self, hidden: int, latent: int, initial_std: float):
        super().__init__()
        if not (math.isfinite(initial_std) and initial_std > 0.0):
            raise ValueError("the initial std must be finite and positive")
        self.initial_std = float(initial_std)
        self.head = skip_init(nn.Linear, hidden, latent)
        with torch.no_grad():
            self.head.weight.zero_()
            self.head.bias.fill_(softplus_inverse(self.initial_std))

    def forward(self, h: Tensor) -> Tensor:
        with torch.autocast(device_type=h.device.type, enabled=False):
            h = h.float()
            unit = h * torch.rsqrt(h.square().mean(-1, keepdim=True) + _RMS_EPS)
            return F.softplus(F.linear(unit, self.head.weight) / self.head.in_features + self.head.bias)

    def contract(self) -> dict:
        return {"schema": POLICY_SCHEMA, "initial_std": self.initial_std}


def log_prob(z: Tensor, mu: Tensor, std: Tensor) -> Tensor:
    """log N(z; mu, diag(std^2)) summed over the last dimension."""
    return (-0.5 * ((z - mu) / std).square() - std.log()).sum(-1) - 0.5 * z.shape[-1] * math.log(2 * math.pi)


def kl(mu_old: Tensor, std_old: Tensor, mu: Tensor, std: Tensor) -> tuple[Tensor, Tensor]:
    """KL(N(mu_old, std_old) || N(mu, std)) summed over the last dimension,
    split into its mean part sum (mu - mu_old)^2 / 2 std^2 and its scale
    part sum log(std / std_old) + std_old^2 / 2 std^2 - 1/2 (zero when the
    scales match)."""
    var = std.square()
    mean = ((mu - mu_old).square() / (2 * var)).sum(-1)
    scale = ((std / std_old).log() + std_old.square() / (2 * var) - 0.5).sum(-1)
    return mean, scale


VALUE_SCHEMA = "action_state_value_control_variate/v1"


class ActionValue(nn.Module):
    """The value control variate's critic: a logit of P(R = 1) from the
    actor's own state h (..., D) before each action (the latent arm's
    predictor state, the token arm's hidden state), read detached through
    the same unit-RMS normalization as the std head. A small MLP whose
    output layer is zero, so a fresh head predicts 1/2 everywhere and its
    value changes V_t - V_0 are zero: the leave-one-out baseline exactly.
    Its first layer is drawn from its own ``seed``, not the global RNG."""

    def __init__(self, hidden: int, width: int, seed: int):
        super().__init__()
        gen = torch.Generator().manual_seed(seed)
        self.inp, self.out = skip_init(nn.Linear, hidden, width), skip_init(nn.Linear, width, 1)
        bound = 1 / math.sqrt(hidden)
        with torch.no_grad():
            self.inp.weight.copy_(torch.empty(width, hidden).uniform_(-bound, bound, generator=gen))
            self.inp.bias.zero_()
            self.out.weight.zero_()
            self.out.bias.zero_()

    def forward(self, h: Tensor) -> Tensor:
        with torch.autocast(device_type=h.device.type, enabled=False):
            h = h.detach().float()
            unit = h * torch.rsqrt(h.square().mean(-1, keepdim=True) + _RMS_EPS)
            return self.out(F.gelu(self.inp(unit)))[..., 0]

    def contract(self) -> dict:
        return {"schema": VALUE_SCHEMA, "state_dim": self.inp.in_features, "width": self.inp.out_features}


Q_SCHEMA = "action_q_state_baseline/v1"


class ActionQ(nn.Module):
    """The Q baseline's critic (``--baseline q``), the drill's sampled
    baseline (MLQ 14165) on Gaussian actions: Q(s_t, z_t) = c(s_t) +
    u(s_t) . eps_t, with eps_t = (z_t - mu_t) / sigma_t the action's
    standardized noise. E_pi[eps_t] = 0, so c(s_t) = E_pi Q(s_t, .) exactly:
    the state baseline. u only takes the share of the return explained by
    the action itself out of c's regression target; it never reaches the
    actor. It reads the actor's detached state through the value head's
    form; the output layer is zero, so a fresh head predicts 0 everywhere.
    Its first layer is drawn from its own ``seed``, not the global RNG."""

    def __init__(self, hidden: int, latent: int, width: int, seed: int):
        super().__init__()
        gen = torch.Generator().manual_seed(seed)
        self.inp, self.out = skip_init(nn.Linear, hidden, width), skip_init(nn.Linear, width, 1 + latent)
        bound = 1 / math.sqrt(hidden)
        with torch.no_grad():
            self.inp.weight.copy_(torch.empty(width, hidden).uniform_(-bound, bound, generator=gen))
            self.inp.bias.zero_()
            self.out.weight.zero_()
            self.out.bias.zero_()

    def forward(self, h: Tensor, eps: Tensor) -> tuple[Tensor, Tensor]:
        """(c, Q) at states h (..., D) and standardized noise eps (..., k)."""
        with torch.autocast(device_type=h.device.type, enabled=False):
            h = h.detach().float()
            unit = h * torch.rsqrt(h.square().mean(-1, keepdim=True) + _RMS_EPS)
            out = self.out(F.gelu(self.inp(unit)))
            c = out[..., 0]
            return c, c + (out[..., 1:] * eps.detach().float()).sum(-1)

    def contract(self) -> dict:
        return {"schema": Q_SCHEMA, "state_dim": self.inp.in_features, "latent_dim": self.out.out_features - 1,
                "width": self.inp.out_features}


BACKBONE_Q_SCHEMA = "copied_actor_backbone_linear_q/v1"
# The modules of the latent model a state before an action reads: the
# encoder that computes the forced prompt latents and the predictor.
BACKBONE_MODULES = ("embed", "encoder", "encoder_proj", "predictor_in", "predictor")


class BackboneQ(nn.Module):
    """The Q baseline's critic (``--baseline q``): its own copy of the
    pretrained actor's encoder and predictor, every parameter trainable and
    none shared with the actor, and a linear projection of its own
    predictor state s_t before each action to Q(s_t, z_t) = c(s_t) +
    u(s_t) . eps_t, with eps_t = (z_t - mu_t) / sigma_t the action's
    standardized noise as the rollout drew it (``Rollout.actions``'s
    noise, N(0, I) by construction). E_pi[eps_t] = 0, so
    c(s_t) = E_pi Q(s_t, .) exactly: only c enters the baseline, and u takes
    the share of the return the action itself explains out of c's
    regression target.

    ``forward`` runs the critic's own contextual pass on a rollout: its
    encoder recomputes the forced prompt latents from the prompt tokens, and
    its predictor reads them and the recorded actions (data, detached), so
    s_t is the causal column that produced mu_t in the actor: the prompt and
    the earlier actions, never the action at t, the gold answer or the
    future. The projection is zero, so a fresh critic predicts 0 everywhere
    and its baseline is the group's (MaxRL's) level exactly. The backbone
    stays in eval mode: its BatchNorm keeps the pretrained running
    statistics, as the actor's does."""

    def __init__(self, model: nn.Module):
        super().__init__()
        self.backbone = copy.deepcopy(model)
        for name in [n for n in self.backbone._modules if n not in BACKBONE_MODULES]:
            delattr(self.backbone, name)
        for name in [n for n in self.backbone._parameters if n not in BACKBONE_MODULES]:
            delattr(self.backbone, name)
        self.backbone.requires_grad_(True)
        dim, latent = model.cfg.dim, model.cfg.latent_dim
        self.head = skip_init(nn.Linear, dim, 1 + latent)
        with torch.no_grad():
            self.head.weight.zero_()
            self.head.bias.zero_()
        self.eval()

    def train(self, mode: bool = True):
        if mode:
            raise ValueError("the critic's backbone runs in eval mode (its BatchNorm keeps the running statistics)")
        return super().train(False)

    def interface_layers(self) -> tuple[nn.Linear, ...]:
        """``LatentModel.interface_layers`` of the copied modules, and the head."""
        return self.backbone.encoder_proj.out, self.backbone.predictor_in, self.head

    def states(self, ro) -> Tensor:
        """(B, K + A, D) the critic's state before each of ``ro.actions``."""
        from .critic import sequence
        from .model import padded_layout

        prompt = ro.prompt_latents if ro.prompt_tokens is None else ro.forced_latents(self.backbone, per_group=True)
        z, key_valid, _ = sequence(prompt, ro.prompt_valid, ro.latents.detach(), ro.valid)
        positions, mask = padded_layout(key_valid[:, :-1], self.backbone.cfg.max_len)
        h = self.backbone.predictor(self.backbone.predictor_in(z[:, :-1]), 0, None, positions, mask)
        return ro.action_outputs(h)

    def forward(self, ro, eps: Tensor) -> tuple[Tensor, Tensor]:
        """(c, Q), both (B, K + A), on ``ro``'s actions with standardized noise eps (B, K + A, k)."""
        c, _, q = self.values(ro, eps)
        return c, q

    def values(self, ro, eps: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """(c, u, Q): c and Q (B, K + A), u (B, K + A, k), Q = c + u . eps."""
        h = self.states(ro)
        with torch.autocast(device_type=h.device.type, enabled=False):
            out = self.head(h.float())
            c, u = out[..., 0], out[..., 1:]
            return c, u, c + (u * eps.detach().float()).sum(-1)

    def contract(self) -> dict:
        return {"schema": BACKBONE_Q_SCHEMA, "modules": list(BACKBONE_MODULES), "state_dim": self.head.in_features,
                "latent_dim": self.head.out_features - 1, "head": "linear_zero_init"}


def check_critic_copy(critic: BackboneQ, source: nn.Module, actor: nn.Module) -> int:
    """Raise unless every critic backbone parameter and buffer equals
    ``source``'s (the pretrained checkpoint it was copied from) and no critic
    tensor shares storage with ``source`` or the live ``actor``. Returns the
    number of parameters checked."""
    for name, b in critic.backbone.named_buffers():
        if not torch.equal(b, source.get_buffer(name)):
            raise ValueError(f"critic buffer {name} differs from the pretrained actor's")
    sources = dict(source.named_parameters())
    foreign = {t.untyped_storage().data_ptr() for m in (source, actor) for t in (*m.parameters(), *m.buffers())}
    count = 0
    for name, p in critic.backbone.named_parameters():
        if not torch.equal(p, sources[name]):
            raise ValueError(f"critic {name} differs from the pretrained actor's")
        count += 1
    for name, t in (*critic.named_parameters(), *critic.named_buffers()):
        if t.untyped_storage().data_ptr() in foreign:
            raise ValueError(f"critic {name} shares storage with the actor")
    return count
