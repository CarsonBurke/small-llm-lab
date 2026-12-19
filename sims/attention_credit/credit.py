"""Credit rules: how a read's loss gradient is turned into a score update.

For one query row with attention ``a = softmax(s)``, output ``y = sum_j a_j v_j``,
and ``g_j = dL/da_j = delta . v_j``, the exact score gradient is

    dL/ds_j = a_j (g_j - gbar),   gbar = sum_m a_m g_m.

Write ``A_j = -(g_j - gbar)`` in nats per token: the first-order loss decrease
from moving all of the head's mass onto key j. The exact gradient is then
``-a_j A_j``, the ``pi(a) A(a)`` form behind credit ratcheting. Each rule
replaces it with something else:

``vanilla``
    The exact gradient.
``uniform_natural``
    Natural gradient in score space: ``g - mean_j g``, the minimum-norm
    solution of ``(diag a - a a^T) dS = a (g - gbar)``. Every key is credited
    at full strength whatever its attention.
``rownorm``
    The exact gradient rescaled to unit norm per row. A control: posterior
    rules give a row with a buried key an O(1) update instead of O(a A), so
    some of any gain could come from reweighting rows rather than from how
    credit is spread across keys within a row.
``posterior``
    Cross-entropy against a posterior over keys. The observed label ``y``
    gives ``r(y) = softmax(log a + beta A(y))``, the posterior that treats
    ``A_j`` as key j's log-likelihood ratio. ``calibration`` sets what it is
    compared with:

    * ``none``: ``dS = a - r(y)``. Its mean is not zero at a calibrated optimum:
      ``E[r] != a`` once ``A`` is noisy (Jensen), which favours noisy keys.
    * ``gaussian``: ``r`` uses ``log a + beta A - beta^2 sigma^2 / 2``, with
      ``sigma^2`` the variance of ``A_j`` over labels drawn from the model.
      That makes each numerator unbiased for zero-mean Gaussian ``A``, but the
      normaliser is random too, so the ratio is still biased (it over-corrects).
    * ``expected``: ``dS = E_{y'~p}[r(y')] - r(y)``, with p the model's own
      prediction. This is the CE gradient's own form, ``E_p[e_y'] - e_y``, with
      the one-hot replaced by a posterior over keys. Its mean under p is zero
      exactly, so a calibrated model is stationary; as beta -> 0 it is beta
      times the exact gradient (``E_p[A] = 0``), and for a buried key that one
      label singles out it tends to ``-(1 - p(y))``, CE's target-logit gradient.
    * ``sampled``: as ``expected`` with the mean replaced by K labels drawn from
      p. Still exactly zero-mean when calibrated; in a deep model each sample
      costs one extra backward pass.

    As beta -> 0 every variant is beta times the exact gradient.

    ``prior_power`` (tau) tempers the prior: ``r = softmax(tau log a + beta A)``.
    tau = 1 takes the read weight as the prior belief about which key is
    useful, so a key buried at log-odds -m needs ``beta A > m`` before it gains,
    and a head that has saturated on a shortcut (m of tens of nats) never
    switches. tau < 1 decouples the credit's prior from the read: at tau = 0
    the target is ``softmax(beta A)`` whatever a is, and as beta -> 0 the
    update tends to beta times ``uniform_natural``'s. The calibrated forms stay
    exactly zero-mean under the model's prediction at any tau; tau != 1 is
    only allowed with them, because ``a - r`` with a prior other than a has no
    fixed point at a calibrated model.

    ``probe_bonus`` (kappa) splits the prior from the read: a belief/probe
    split. The read, and so the output, stays ``a``; the credit's prior becomes
    ``e = softmax(tau log a + kappa sigma)``, with ``sigma_j^2 = Var_{y~p}
    A_j(y)`` how much key j's usefulness depends on which plausible label is
    true. A key the head is uncertain about is examined by the credit without
    being read harder. With the expected calibration the update stays exactly
    zero-mean under p, so the probe changes which keys are tested, not where a
    calibrated model sits.

``scout``
    The exact gradient plus a pull toward keys a separate scorer expects to
    help: ``(softmax(tau log a) - softmax(tau log a + beta s_hat)) / N``,
    where ``s_hat`` is the scout's prediction of each key's advantage, fitted
    across rows by uniform-weight regression (scout.py). It decouples a buried
    key's credit from its read weight (tau < 1) without trusting one row's
    noisy advantages.

Query-side rules act on ``dL/dq`` instead and leave score gradients exact:

``natq``
    The article's natural-gradient query update. The Fisher of the attention
    row with respect to q is ``F = (1/d) sum_j a_j (k_j - kbar)(k_j - kbar)^T``;
    the update is ``(F + lambda I)^{-1} g`` with ``lambda = c tr(F) / d``, plus
    a 1e-6 floor for rows whose attention has collapsed onto a single key.
    ``norm_restore`` rescales each token's update to the original norm, which
    is what the article ran; it depends on the gradient, so the rule is no
    longer linear in it.

The exact counterfactual rule, ``marg``, is a loss rather than a backward
override and lives in ``model.py``: ``-log sum_j a_j p(y | head reads only j)``,
whose score gradient is ``a - posterior`` with the exact (not first-order)
counterfactual likelihood of each key. ``marg_scores_only`` keeps the read and
everything after it trained by the ordinary loss and lets the counterfactual
train only the scores, so credit is decoupled from read strength.
``marg_top``/``marg_sample`` evaluate only the most attended keys plus a
uniform importance-weighted sample of the rest: probe reads.

Three channels (NOTES 2026-11-13). A softmax weight does three jobs: it is the
belief the read uses, it gates its key's score gradient (exploration), and it
gates what the values and readout learn about the key (the evaluator). The
posterior rules failed from scratch through a fourth effect: their departure
from the exact gradient tells every row to push its floor keys lower, which in
shared W_q, W_k can only be done by raising the head's temperature, so every
head sharpens. Two pieces separate the channels:

* ``credit_orth`` projects, per row, the rule's departure from the exact
  gradient off the row's centred scores, the only direction through which a
  score update changes the head's scale. Exploration may move where a head
  looks; only the real loss moves how much it commits. The projection is linear
  with label-free coefficients, so a calibrated rule stays zero-mean.
* ``eval_weight`` trains the evaluator independently of belief: for each head
  and query, the model's own readout is fitted to the label from single reads
  ``resid - c_h + W_o v_z`` of candidate keys z, each weighted equally rather
  than by attention. The candidates are the most attended keys plus a uniform
  sample, a function of x only. It has no direct score gradient: only the
  values, W_o and the readout learn from it (resid and the other heads are
  detached; embeddings must be frozen, since they also feed keys). It trains
  through the lock, so an evaluator arm is released from a state whose values
  and readout differ from the other rules'. In a locked state the readout
  has only ever read the incumbent, so a buried answer explains the label
  barely better than the current read (likelihood ratio about 1.08): no credit
  rule can amplify evidence the evaluator cannot compute.
* ``eval_mix`` adds the restricted mixture ``-log sum_{z in S}
  softmax_S(s)_z p(y | read z)`` on the scores alone (the likelihoods
  detached), whose score gradient is the prior minus the posterior over the
  candidates. S depends on x only, so nothing leaks from the label (choosing S
  from it, as hindsight did, would). Its fixed point is the soft read's only
  where the renormalised mixture over S is the model's predictive, i.e. where
  keys outside S carry no mass that matters: true for retrieve and local at
  their optimum, not for spread attention early on.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import torch

from .ensemble import by_member
from .task import TASKS

TASK_IDS = {name: i for i, name in enumerate(TASKS)}

SCORE_RULES = ("vanilla", "uniform_natural", "rownorm", "posterior", "scout")
CALIBRATIONS = ("none", "gaussian", "expected", "sampled")
NATQ_DAMPING_FLOOR = 1e-6


@dataclass(frozen=True)
class CreditSpec:
    score_rule: str = "vanilla"
    beta: float = 1.0
    prior_power: float = 1.0
    calibration: str = "none"
    calibration_samples: int = 1
    natq: bool = False
    natq_damping: float = 0.1
    natq_norm_restore: bool = True
    marg_weight: float = 0.0
    marg_scores_only: bool = False
    marg_top: int = 0
    marg_sample: int = 0
    attn_supervision: float = 0.0
    # Belief/probe split (``probe`` in the module docstring): kappa, the weight
    # of each key's label uncertainty in the credit's prior.
    probe_bonus: float = 0.0
    # Which queries the score rule acts on; the others get the exact gradient.
    # "retrieve" tells whether a rule's damage reaches other tasks through the
    # weights they share.
    credit_tasks: str = "all"
    # Mixture scout (mixture.py): distillation weight of head 0 toward the
    # scout, its target, and whether the scout's prior is locked too.
    mix_distill: float = 0.0
    mix_target: str = "posterior"
    mix_lock: bool = False
    # Temperature-orthogonal credit (``credit_orth`` in the module docstring):
    # the rule's departure from the exact gradient loses, per row, its
    # component along the row's centred scores.
    credit_orth: bool = False
    # Level-set guard (guard.py): the departure from the exact gradient leaves
    # the backward and is stepped separately, orthogonal to the exact momentum.
    credit_guard: bool = False
    # Belief-independent evaluator (``eval_*`` in the module docstring): weight
    # of the single-read loss over each head's candidate keys (the ``eval_top``
    # most attended plus ``eval_sample`` uniform others), and of the restricted
    # mixture on the scores over the same candidates.
    eval_weight: float = 0.0
    eval_top: int = 8
    eval_sample: int = 24
    eval_mix: float = 0.0

    def __post_init__(self) -> None:
        if self.score_rule not in SCORE_RULES:
            raise ValueError(f"unknown score_rule {self.score_rule!r}")
        if self.calibration not in CALIBRATIONS:
            raise ValueError(f"unknown calibration {self.calibration!r}")
        if self.calibration != "none" and self.score_rule != "posterior":
            raise ValueError("calibration only applies to the posterior rule")
        if not 0.0 <= self.prior_power <= 1.0:
            raise ValueError("prior_power must be in [0, 1]")
        if self.prior_power != 1.0 and self.calibration not in ("expected", "sampled") and self.score_rule != "scout":
            raise ValueError("prior_power != 1 needs the expected or sampled calibration, or the scout rule")
        if self.score_rule == "scout" and (self.marg_weight > 0 or self.attn_supervision > 0):
            # Their gradients would enter the advantages the scout is fitted to.
            raise ValueError("the scout rule takes no extra attention losses")
        if self.calibration_samples < 1:
            raise ValueError("calibration_samples must be positive")
        if self.marg_scores_only and self.marg_weight <= 0:
            raise ValueError("marg_scores_only needs a positive marg_weight")
        if self.probe_bonus < 0 or (self.probe_bonus > 0 and self.calibration != "expected"):
            # The bonus needs every label's advantage, and only a calibrated
            # rule stays zero-mean with a prior other than the read.
            raise ValueError("probe_bonus must be non-negative and needs the expected calibration")
        if self.credit_tasks not in ("all", "retrieve"):
            raise ValueError(f"unknown credit_tasks {self.credit_tasks!r}")
        if self.mix_distill < 0 or self.mix_target not in ("posterior", "prior"):
            raise ValueError("mix_distill must be non-negative and mix_target posterior or prior")
        if self.mix_lock and self.mix_distill == 0:
            raise ValueError("mix_lock needs a mixture scout (mix_distill > 0)")
        if (self.marg_top > 0) != (self.marg_sample > 0):
            raise ValueError("sampled marg needs both marg_top and marg_sample")
        if (self.credit_orth or self.credit_guard) and self.score_rule != "posterior":
            raise ValueError("credit_orth and credit_guard act on a posterior rule's departure from the exact gradient")
        if self.eval_weight < 0 or self.eval_mix < 0:
            raise ValueError("eval_weight and eval_mix must be non-negative")
        if self.eval_mix > 0 and self.eval_weight == 0:
            # Without the evaluator the restricted mixture is marg_scores on
            # reads the readout was never trained on (its known failure).
            raise ValueError("eval_mix needs the evaluator (eval_weight > 0)")
        if self.eval_weight > 0 and (self.eval_top < 1 or self.eval_sample < 1):
            raise ValueError("the evaluator needs eval_top and eval_sample >= 1")

    @property
    def needs_label_advantages(self) -> bool:
        """Whether the rule needs A_j(y') for labels other than the observed one."""
        return self.calibration != "none"

    def to_dict(self) -> dict:
        return asdict(self)


PRESETS: dict[str, CreditSpec] = {
    "vanilla": CreditSpec(),
    "uniform_natural": CreditSpec(score_rule="uniform_natural"),
    "rownorm": CreditSpec(score_rule="rownorm"),
    "natq": CreditSpec(natq=True, natq_norm_restore=True),
    "natq_linear": CreditSpec(natq=True, natq_norm_restore=False),
    "posterior": CreditSpec(score_rule="posterior"),
    "posterior_gauss": CreditSpec(score_rule="posterior", calibration="gaussian"),
    "posterior_cal": CreditSpec(score_rule="posterior", calibration="expected"),
    "posterior_cal_s1": CreditSpec(score_rule="posterior", calibration="sampled", calibration_samples=1),
    "posterior_cal_half": CreditSpec(score_rule="posterior", calibration="expected", prior_power=0.5),
    "posterior_cal_flat": CreditSpec(score_rule="posterior", calibration="expected", prior_power=0.0),
    "posterior_probe1": CreditSpec(score_rule="posterior", calibration="expected", prior_power=0.5, probe_bonus=1.0),
    "posterior_probe3": CreditSpec(score_rule="posterior", calibration="expected", prior_power=0.5, probe_bonus=3.0),
    "posterior_cal_half_ret": CreditSpec(
        score_rule="posterior", calibration="expected", prior_power=0.5, credit_tasks="retrieve"
    ),
    "mix_post": CreditSpec(mix_distill=1.0),
    "mix_post_locked": CreditSpec(mix_distill=1.0, mix_lock=True),
    "mix_prior": CreditSpec(mix_distill=1.0, mix_target="prior"),
    "mix_prior_locked": CreditSpec(mix_distill=1.0, mix_target="prior", mix_lock=True),
    "posterior_probe10": CreditSpec(score_rule="posterior", calibration="expected", prior_power=0.5, probe_bonus=10.0),
    "scout": CreditSpec(score_rule="scout", beta=8.0, prior_power=0.0),
    "scout_half": CreditSpec(score_rule="scout", beta=8.0, prior_power=0.5),
    "posterior_cal_half_orth": CreditSpec(
        score_rule="posterior", calibration="expected", prior_power=0.5, credit_orth=True
    ),
    "posterior_cal_half_guard": CreditSpec(
        score_rule="posterior", calibration="expected", prior_power=0.5, credit_guard=True
    ),
    "posterior_cal_half_orth_guard": CreditSpec(
        score_rule="posterior", calibration="expected", prior_power=0.5, credit_orth=True, credit_guard=True
    ),
    "evaluator": CreditSpec(eval_weight=1.0),
    "evaluator_mix": CreditSpec(eval_weight=1.0, eval_mix=1.0),
    "evaluator_orth": CreditSpec(
        score_rule="posterior", calibration="expected", prior_power=0.5, credit_orth=True, eval_weight=1.0
    ),
    "marg": CreditSpec(marg_weight=1.0),
    "marg_scores": CreditSpec(marg_weight=1.0, marg_scores_only=True),
    "marg_scores_k32": CreditSpec(marg_weight=1.0, marg_scores_only=True, marg_top=8, marg_sample=24),
    "oracle_attn": CreditSpec(attn_supervision=1.0),
}


@dataclass
class CreditState:
    """Per-forward inputs and telemetry shared with the backward rules.

    ``tokens`` converts the mean-loss gradient into per-token nats: it counts
    one member's tokens, since each member's loss is its own mean (an ensemble
    sums them). ``members`` is the ensemble size, so telemetry can be kept per
    member; rows are folded member-major (model.py, "Ensembles"). ``sigma2``
    (gaussian calibration) or ``baseline`` (expected and sampled calibration)
    is filled after the logits exist, before backward runs. ``relevant`` and
    ``task`` let the backward record how much of each row's update lands on
    the keys that carry the answer.
    """

    spec: CreditSpec
    tokens: int
    members: int = 1
    relevant: torch.Tensor | None = None  # (B, Q, T)
    task: torch.Tensor | None = None  # (Q,)
    sigma2: torch.Tensor | None = None  # (B, H, Q, T)
    baseline: torch.Tensor | None = None  # (B, H, Q, T)
    # Scout (scout.py): its prediction, set in the forward, and the observed
    # first-order advantages it is fitted to, kept by the backward.
    scout_pred: torch.Tensor | None = None  # (B, H, Q, T)
    keep_advantage: bool = False
    advantage: torch.Tensor | None = None  # (B, H, Q, T)
    telemetry: dict[str, torch.Tensor] = field(default_factory=dict)
    # Sparse attention: the keys each row reads (B, H, Q, T). Posterior rules
    # spread credit over these only; unread keys have no score to credit.
    read_mask: torch.Tensor | None = None
    # Belief/probe split: kappa * sigma_j added to the credit's log-prior, set
    # with the baseline (model.fill_calibration).
    probe: torch.Tensor | None = None  # (B, H, Q, T)
    departure: torch.Tensor | None = None  # (B, H, Q, T) the guarded rule's departure from the exact gradient
    # Mixture scout (mixture.py): its log prior (B, Q, T) and every label's
    # single-key log-likelihood (B, Q, T, C), set in the forward.
    mix_log_prior: torch.Tensor | None = None
    mix_loglik: torch.Tensor | None = None


def log_posterior(
    a: torch.Tensor, advantage: torch.Tensor, beta: float, prior_power: float, read: torch.Tensor | None = None,
    probe: torch.Tensor | None = None,
) -> torch.Tensor:
    """log softmax(tau log a + beta A) over keys; ``advantage`` may carry extra label dims before the keys.
    ``read`` (sparse attention) marks the keys the row reads; the others get no
    posterior mass (-inf), whatever their advantage. A read key whose weight
    underflows keeps the 1e-30 floor, so a tempered prior can still credit it."""
    logits = prior_power * a.clamp_min(1e-30).log() + beta * advantage
    if probe is not None:  # (B, H, Q, T); advantage may carry a label dim before the keys
        logits = logits + (probe.unsqueeze(-2) if logits.dim() > probe.dim() else probe)
    if read is not None:
        logits = logits.masked_fill(~read.unsqueeze(-2) if logits.dim() > read.dim() else ~read, float("-inf"))
    return torch.log_softmax(logits, dim=-1)


def posterior(
    a: torch.Tensor, advantage: torch.Tensor, beta: float, prior_power: float, read: torch.Tensor | None = None,
    probe: torch.Tensor | None = None,
) -> torch.Tensor:
    """softmax(tau log a + probe + beta A) over keys (``log_posterior``)."""
    return log_posterior(a, advantage, beta, prior_power, read, probe).exp()


def score_update(
    a: torch.Tensor, grad_a: torch.Tensor, state: CreditState, scores: torch.Tensor | None = None
) -> torch.Tensor:
    update = rule_update(a, grad_a, state)
    if state.spec.credit_orth:
        if scores is None:
            raise RuntimeError("credit_orth needs the scores")
        update = temperature_orthogonal(update, a * (grad_a - (a * grad_a).sum(-1, keepdim=True)), scores)
    if state.spec.credit_tasks == "all":
        return update
    if state.task is None:
        raise RuntimeError("credit_tasks needs the batch's task per query")
    on = (state.task == TASK_IDS[state.spec.credit_tasks]).view(1, 1, -1, 1)
    return torch.where(on, update, a * (grad_a - (a * grad_a).sum(-1, keepdim=True)))


def temperature_orthogonal(update: torch.Tensor, exact: torch.Tensor, scores: torch.Tensor) -> torch.Tensor:
    """``exact + x_perp``: the rule's departure ``x = update - exact`` without
    its component along the row's centred scores. Scaling a head's W_q or W_k
    by (1 + eps) moves every score by eps * s, so the component removed is
    exactly what the departure would contribute to the head's temperature."""
    s = scores - scores.mean(-1, keepdim=True)
    x = update - exact
    coef = (x * s).sum(-1, keepdim=True) / (s * s).sum(-1, keepdim=True).clamp_min(1e-30)
    return exact + x - coef * s


def rule_update(a: torch.Tensor, grad_a: torch.Tensor, state: CreditState) -> torch.Tensor:
    spec = state.spec
    gbar = (a * grad_a).sum(-1, keepdim=True)
    if spec.score_rule == "vanilla":
        return a * (grad_a - gbar)
    if spec.score_rule == "uniform_natural":
        return grad_a - grad_a.mean(-1, keepdim=True)
    if spec.score_rule == "scout":
        if state.scout_pred is None:
            raise RuntimeError("the scout rule needs the scout's prediction from the forward")
        log_prior = spec.prior_power * a.clamp_min(1e-30).log()
        pull = torch.softmax(log_prior, -1) - torch.softmax(log_prior + spec.beta * state.scout_pred.detach(), -1)
        return a * (grad_a - gbar) + pull / state.tokens
    if spec.score_rule == "rownorm":
        exact = a * (grad_a - gbar)
        return exact / exact.norm(dim=-1, keepdim=True).clamp_min(1e-30) / state.tokens
    advantage = -(grad_a - gbar) * state.tokens
    if spec.calibration == "gaussian":
        if state.sigma2 is None:
            raise RuntimeError("gaussian calibration needs sigma2 before backward")
        advantage = advantage - 0.5 * spec.beta * state.sigma2
    r = posterior(a, advantage, spec.beta, spec.prior_power, state.read_mask, state.probe)
    if spec.calibration in ("expected", "sampled"):
        if state.baseline is None:
            raise RuntimeError(f"{spec.calibration} calibration needs a baseline before backward")
        return (state.baseline - r) / state.tokens
    return (a - r) / state.tokens


class CreditSoftmax(torch.autograd.Function):
    @staticmethod
    def forward(ctx, scores: torch.Tensor, state: CreditState) -> torch.Tensor:
        a = torch.softmax(scores, dim=-1)
        ctx.save_for_backward(a, scores)
        ctx.state = state
        return a

    @staticmethod
    def backward(ctx, grad_a: torch.Tensor):
        a, scores = ctx.saved_tensors
        state: CreditState = ctx.state
        rule = score_update(a, grad_a, state, scores=scores)
        d_scores = rule
        if state.spec.credit_guard:
            # The departure leaves the backward for the guard's own step (guard.py).
            d_scores = a * (grad_a - (a * grad_a).sum(-1, keepdim=True))
            state.departure = (rule - d_scores).detach()
        if state.keep_advantage:
            gbar = (a * grad_a).sum(-1, keepdim=True)
            state.advantage = (-(grad_a - gbar) * state.tokens).detach()
        if state.relevant is not None:
            record_credit(a, grad_a, rule, state)  # the rule's credit, guarded or not
        return d_scores, None


class SplitTemperatureSoftmax(torch.autograd.Function):
    """Read at the head's learned temperature, assign direction credit at a
    fixed reference one (``ModelConfig.qk_credit_scale``).

    With qk_norm the score is beta_h * cos(q_i, k_j). Its two factors carry two
    different things. beta_h is how sure the head is; the direction (which keys
    the cosines rank first) is where it looks. The read and beta_h's gradient
    are exact: a = softmax(beta_h cos), and beta_h moves only by what the loss
    says about confidence. The cosines' gradient is the exact one evaluated at
    the reference temperature,

        dL/dcos_j := beta_h e_j (A_j - sum_m e_m A_m),  e = softmax(beta_ref cos),

    where A_j = dL/da_j. While the head is no sharper than the reference
    (beta_h = beta_ref) this is the exact gradient. Once it is sharper, a key it
    has buried still gets the credit it would get at the reference temperature,
    so confidence does not shut off learning about where else to look, and
    confidence itself is never capped. The departure cannot reach beta_h.
    """

    @staticmethod
    def forward(ctx, cos: torch.Tensor, beta: torch.Tensor, beta_ref: float, state: CreditState | None) -> torch.Tensor:
        a = torch.softmax(beta * cos, dim=-1)
        ctx.save_for_backward(a, cos, beta)
        ctx.beta_ref, ctx.state = beta_ref, state
        return a

    @staticmethod
    def backward(ctx, grad_a: torch.Tensor):
        a, cos, beta = ctx.saved_tensors
        exact = a * (grad_a - (a * grad_a).sum(-1, keepdim=True))  # dL/d(beta cos)
        e = torch.softmax(ctx.beta_ref * cos, dim=-1)
        d_cos = beta * e * (grad_a - (e * grad_a).sum(-1, keepdim=True))
        d_beta = (exact * cos).sum((-1, -2), keepdim=True)
        state = ctx.state
        if state is not None and state.relevant is not None:
            record_credit(a, grad_a, d_cos / beta, state)
        return d_cos, d_beta, None, None


TIE_TOLERANCE = 1e-9  # relative: values this close are ties, whatever rounding did to them


def rank_against(x: torch.Tensor, ref: torch.Tensor, others: torch.Tensor) -> torch.Tensor:
    """Fraction of ``others`` keys whose ``x`` is at least ``ref`` (ties count
    against ``ref``). Keys holding the same token tie exactly in exact
    arithmetic, so the comparison allows a relative tolerance: otherwise a rank
    would depend on float rounding, which differs between devices and
    ensemble sizes."""
    tol = TIE_TOLERANCE * x.abs().amax(-1, keepdim=True)
    hits = (x >= ref[..., None] - tol).to(x.dtype) * others.to(x.dtype)
    return hits.sum(-1) / others.to(x.dtype).sum(-1).clamp_min(1)


def update_share(update: torch.Tensor, on: torch.Tensor, members: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Each row's share of its L1 score update that lands on ``on``, and whether the
    row has an update at all. A row whose update is zero in exact arithmetic
    (the sampled calibration's label equal to the observed one) carries only
    rounding, so it is excluded rather than given a share of noise. "Zero" is
    relative to the member's largest row."""
    mag = update.abs()
    total = mag.sum(-1)
    rows = by_member(total, members)
    scale = rows.flatten(1).amax(1).view(-1, *[1] * (rows.dim() - 1))
    return (mag * on).sum(-1) / total.clamp_min(1e-30), (rows > TIE_TOLERANCE * scale).flatten(0, 1)


def record_credit(a: torch.Tensor, grad_a: torch.Tensor, d_scores: torch.Tensor, state: CreditState) -> None:
    """Per-query telemetry on how a row's credit treats its answer keys.

    * ``answer_share``: fraction of the row's absolute score update on them,
      over rows that have an update.
    * ``answer_adv``: their mean first-order advantage, nats per token.
    * ``answer_adv_rank``: the fraction of other keys whose advantage is at
      least as large (ties count against it). 0 means the sampled label
      singles the answer out, so a sharper credit rule could act on it; 0.5
      or more means one token's evidence cannot tell it apart, and no
      per-row rule can.
    * ``answer_lift``: their mean log mass under the posterior
      ``softmax(tau log a + beta A)`` at the spec's beta and prior power. A
      buried key escapes only once ``beta A`` beats ``-tau log a``. Rules with
      different beta or tau report it on different scales. Under sparse
      attention, over the answer keys the row read, and over rows that read one.
      The advantage rank is then against the other read keys; neither matches
      the unmasked values that sparse runs logged before the read mask.
    * ``scout_answer_rank`` and ``scout_pull_share`` (scout rule): the rank of
      the answer key under the scout's prediction, and the scout term's share
      of the row's L1 score update.

    Each is (E, Q): one mean per member and query.
    """
    with torch.no_grad():
        rel = state.relevant[:, None].to(a.dtype)  # (B, 1, Q, T)
        n_rel = rel.sum(-1)  # (B, 1, Q)
        has = (n_rel > 0).expand(-1, a.shape[1], -1)
        n_rel = n_rel.clamp_min(1)
        share, moved = update_share(d_scores, rel, state.members)
        gbar = (a * grad_a).sum(-1, keepdim=True)
        adv = -(grad_a - gbar) * state.tokens  # (B, H, Q, T)
        answer_adv = (adv * rel).sum(-1) / n_rel
        others = 1 - rel
        if state.read_mask is not None:  # rank among the keys the row read
            others = others * state.read_mask.to(a.dtype)
        rank = rank_against(adv, answer_adv, others)
        logpost = log_posterior(a, adv, state.spec.beta, state.spec.prior_power, state.read_mask, state.probe)
        rel_read = rel if state.read_mask is None else rel * state.read_mask.to(a.dtype)
        n_read = rel_read.sum(-1)
        lift = (logpost.masked_fill(rel_read == 0, 0.0) * rel_read).sum(-1) / n_read.clamp_min(1)

        E = state.members

        def mean_over(x: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:  # per member and query
            w = by_member(rows.to(x.dtype), E)
            return (by_member(x, E) * w).sum(dim=(1, 2)) / w.sum(dim=(1, 2)).clamp_min(1)

        def by_query(x: torch.Tensor) -> torch.Tensor:  # over rows that have an answer key
            return mean_over(x, has)

        state.telemetry["answer_share_by_query"] = mean_over(share, moved)
        state.telemetry["answer_adv_by_query"] = by_query(answer_adv)
        state.telemetry["answer_adv_rank_by_query"] = by_query(rank)
        state.telemetry["answer_lift_by_query"] = mean_over(lift, (n_read > 0).expand_as(lift))
        if state.scout_pred is not None:
            pred = state.scout_pred.detach()
            pred_answer = (pred * rel).sum(-1) / n_rel
            scout_rank = rank_against(pred, pred_answer, others)
            state.telemetry["scout_answer_rank_by_query"] = by_query(scout_rank)
            exact_update = a * (grad_a - gbar)
            exact = exact_update.abs().sum(-1)
            pull = (d_scores - exact_update).abs().sum(-1)
            state.telemetry["scout_pull_share_by_query"] = by_query(pull / (pull + exact).clamp_min(1e-30))


def natural_query_update(
    q: torch.Tensor, k: torch.Tensor, grad_q: torch.Tensor, damping: float, norm_restore: bool
) -> torch.Tensor:
    """(F + lambda I)^{-1} grad_q per query row. q, grad_q: (B,H,Q,d); k: (B,H,T,d)."""
    d = q.shape[-1]
    a = torch.softmax(q @ k.transpose(-1, -2) / d**0.5, dim=-1)  # (B, H, Q, T)
    kbar = a @ k  # (B, H, Q, d)
    weighted = a[..., None] * k[:, :, None]  # (B, H, Q, T, d)
    second = weighted.transpose(-1, -2) @ k[:, :, None]  # (B, H, Q, d, d)
    fisher = (second - kbar[..., :, None] * kbar[..., None, :]) / d
    trace = fisher.diagonal(dim1=-2, dim2=-1).sum(-1)
    # The article's relative damping vanishes when a row collapses onto one
    # key (F = 0); the absolute floor keeps the solve defined there.
    lam = damping * trace / d + NATQ_DAMPING_FLOOR
    eye = torch.eye(d, dtype=q.dtype, device=q.device)
    system = fisher + lam[..., None, None] * eye
    out = torch.linalg.solve(system, grad_q[..., None])[..., 0]
    if norm_restore:
        out = out * grad_q.norm(dim=-1, keepdim=True) / out.norm(dim=-1, keepdim=True).clamp_min(1e-30)
    return out


class NaturalQuery(torch.autograd.Function):
    """Identity on q whose backward applies the attention-row Fisher preconditioner."""

    @staticmethod
    def forward(ctx, q: torch.Tensor, k: torch.Tensor, damping: float, norm_restore: bool):
        ctx.save_for_backward(q.detach(), k.detach())
        ctx.damping = damping
        ctx.norm_restore = norm_restore
        return q.clone()

    @staticmethod
    def backward(ctx, grad_q: torch.Tensor):
        q, k = ctx.saved_tensors
        update = natural_query_update(q, k, grad_q, ctx.damping, ctx.norm_restore)
        return update, None, None, None
