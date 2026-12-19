"""Routed sparse attention, and counterfactual credit for the clusters it skips.

The baseline follows Native-LSA (Kubicek et al., arXiv 2610.42147, Sec. 3.4).
Each head clusters its own keys; a query scores every cluster's centroid,
keeps the ``top_k`` best, and attends to their keys plus a local window (the
last ``window`` positions, which also hold the local task's key). "We stop the
gradient through the selection": a key outside the selection gets no
attention, so its score gets no gradient, and the router has no parameters of
its own. It moves only because the shared projections move.

Clustering (``clustering``):

* ``kmeans``: spherical k-means on each head's L2-normalised keys, recomputed
  every forward. LSA clusters the attention's own keys by content (Ward's
  method); k-means is the cheaper stand-in with the same property: clusters
  follow the keys as they learn.
* ``block``: contiguous blocks of positions (NSA, MoBA, SAS). Fixed budget, no
  content structure.

The router logit of cluster b is ``q . c_b / sqrt(d)`` with ``c_b`` the mean
key of its members. That is the mean of its members' attention scores, so
``softmax`` over clusters is the cluster-level analogue of attention. LSA
compares a normalised query with a normalised centroid. That choice matters for
its kernels, not for credit here.

Counterfactual credit (``router="counterfactual"``) stores each cluster's
mean value ``mu_b`` beside its centroid. After the sparse read ``y_h`` of head
h, with ``g = dL/dy_h``,

    u_b(y) = -g(y) . (mu_b - y_h)

is the first-order loss decrease from moving all of the head's mass onto
cluster b's mean value. It is the advantage ``A_j`` of ``credit.py``, computed
for a summary instead of a key. For every label y it factors as
``(G[y] - p . G) . (mu_b - y_h)`` with ``G`` the readout Jacobian, as in
``CreditSim.label_jacobian``. The router is trained by ``posterior_cal``'s
rule at cluster level: CE of ``pi = softmax(router logits)`` against the
posterior ``rho(y) = softmax(log pi + beta u(y))``, calibrated by replacing the
CE prediction with ``E_{y'~p}[rho(y')]``:

    dL/dr = E_{y'~p}[rho(y')] - rho(y).

Its mean under the model's own prediction p is exactly zero, so a calibrated
model is stationary. The uncalibrated form, ``pi - rho(y)``, is biased toward
clusters whose utility is noisy (Jensen; see credit.py), which is what a naive
"push the positive-u clusters" rule does. As beta -> 0 the update is beta times
``-pi_b (u_b - sum_c pi_c u_c)``, the score gradient a dense head would send to
cluster b at cluster resolution. With roughly uniform attention within a
cluster, ``pi_b u_b`` is about ``sum_{j in b} a_j A_j``: at small beta the rule
restores the dense gradient to skipped keys and inherits its ``a_j A_j``
ratchet. It escapes only when ``beta u_b`` beats ``-log pi_b``, about
``log n_clusters``. The gradient reaches the query, and every member key
through the centroid, so it trains the shared projections that both the router
and attention use.

Regret-adaptive budget (``budget="regret"``). The proposal's regret
``R = max_{b not in S} u_b - max_{b in S} u_b`` needs the label. At inference
there is none, so this uses its expectation under the model's own prediction,

    R_hat(q) = E_{y~p}[max_{b not in S} u_b(y) - max_{b in S} u_b(y)],

computed on a provisional read through the ``k_min`` best clusters. Each u_b
has mean zero under p, so R_hat is a first-order value of information: how much
the model expects some excluded cluster to beat what it already reads. Rows are
ranked by R_hat within the batch, and the top fraction get ``k_max`` clusters,
the rest ``k_min``. The fraction is set so that the mean budget equals
``top_k`` (to within one row's rounding), so the arm is compared with the fixed
arm at matched compute in clusters; with k-means, cluster sizes vary, so the
attended keys can differ (``router_keys`` records them). The ranking pools every
head and query of the batch, as a batch-level compute budget would: a row's
budget depends on its batch-mates, and queries the window already answers can
take wide beams too. Extra clusters come from the router's ranking: a wider
beam, not a flatter attention.

Learned router (``router="learned"``). The router gets parameters of its own:
per-head query and key projections ``W_rq``, ``W_rk`` on the read's detached
query and key features (the outputs of ``ln_q`` and ``ln_k``), initialised as
copies of attention's ``wq`` and ``wk``. Its cluster logit is

    r_b = W_rq q_in . mean_{j in b} W_rk k_j / sqrt(dh) + log n_b,

with ``n_b`` the cluster's size: attention's cluster log-mass grows with the
number of keys in it, and the offset gives the router that term for free. The
router loss reaches only ``W_rq`` and ``W_rk``, so it cannot take a share of
attention's gradient, which is how the counterfactual router failed at large
beta (it shares ``wq`` and ``wk``).

Its target is what attention does with what it reads. For the selected set S,
attention's mass on cluster b, renormalised over S, is

    m^S_b = sum_{j in b} a_j / sum_{c in S} sum_{j in c} a_j = softmax_S(l)_b,
    l_b = logsumexp_{j in b} s_j,

attention's exact cluster log-mass: it does not depend on which other clusters
were read, so it carries no estimation error, only a restriction to S. The
loss is the listwise CE ``-sum_{b in S} m^S_b log softmax_S(r)_b``. If the
router can represent ``r = l + c`` that minimises every subset's term at once
(Luce's choice axiom), so the fixed point does not depend on how S is drawn and
no importance weights are needed. A Horvitz-Thompson correction would be needed
only to estimate the full softmax's normaliser, and would make the estimate a
ratio with variance that grows as ``1 / P(b in S)``. When the router cannot
represent ``l`` (a mean centroid is not a logsumexp), the selection
distribution decides which pairs of clusters are compared, so it decides the
compromise; telemetry ``router_fit`` reports the KL that remains.

Exploration (``explore="gumbel"``). In training, the selection is a
Plackett-Luce sample without replacement: the ``top_k`` largest of
``r_b / temperature + Gumbel noise`` (Gumbel-top-k), from per-member CPU
streams, so the draws depend only on the seed. An explored cluster is read, so
its keys get the exact attention gradient, and their mass becomes the router's
target on that row. A learned router is fitted to attention's cluster masses,
so at temperature 1 it samples clusters about in proportion to the mass
attention would put on them: the clusters attention cannot yet rank get read
often, and a cluster that holds the read stays in it. ``explore="slot"`` keeps
the greedy top k - 1 and draws the last cluster from the router's softmax over
the rest mixed with a uniform floor. Evaluation uses the deterministic top-k.

Hindsight exploration (``explore="hindsight"``). Routing is a latent choice,
and training has what evaluation lacks: the label. The last slot is drawn from
the label's posterior over clusters, ``softmax_b(logsumexp_{j in b} beta
A_j(y))`` on the provisional read of the greedy top k - 1, mixed with a uniform
floor: the read is sampled from the posterior, as EM samples a latent from it,
while the router (the prior) still learns only attention's read mass. It is a
proposal, not a gradient: attention's update is the exact gradient of the read
it got, so the label decides what is read, never how it is credited.
Evaluation reads the router's top k and sees no label.

``explore="oracle"`` is that idea's bound: training reads every answer
cluster, as the oracle router does, and evaluation reads the router's top k.
It separates what a training-time selection can buy from what routing at
evaluation needs.

Chunk posteriors (``target="posterior"``, ``chunk_credit``). The earlier
chunk signals were weak for two reasons: the counterfactual router scored a
cluster by a first-order move onto its mean value (diluted by the cluster's
size, and off-distribution), and the mass target copies attention, so it can
never lead it. Here each chunk c gets its exact likelihood

    L_c(y) = p(y | head h reads chunk c alone, other heads unchanged),

where reading c alone is the head's own softmax restricted to c's keys
(``chunk_reads``): the read the selection would produce if c were all it
read, through the full nonlinear readout. The window is one more component.
It needs every key's score, so it is training-time dense compute; evaluation
routes as before. With a prior pi over chunks the posterior is

    rho_c(y) = softmax_c(tau log pi_c + log L_c(y)),

and at tau = 1 the update ``pi - rho(y)`` on the prior's logits is the exact
gradient of the mixture likelihood ``-log sum_c pi_c L_c(y)`` with L held
fixed, REALM's retriever gradient. Its mean is zero under the mixture's own
predictive, not under the model's p, so where the two differ its error
persists across steps (presets ``*_raw``). ``calibration="expected"`` uses
``E_{y'~p}[rho(y')] - rho(y)`` instead, which is zero-mean under p at any tau,
and also subtracts the chance holders of tokens the model already predicts;
tau < 1 needs it (presets ``*_half``).

* ``target="posterior"``: the prior is the learned router's softmax over every
  non-empty cluster, read or not, and each component reads its cluster
  together with the window, as every sparse read does: a query the window
  already answers gets equal likelihoods and no update, rather than a target
  made of chance holders. The router is trained toward the chunks that explain
  the label, not toward attention's current mass, so it can lead attention. ``y`` is not visible at evaluation; the router learns
  ``E[rho | x]``, so a chunk that explains y by chance (a holder of token y) is
  noise it averages away, while the binding's chunk is a function of x.
* ``chunk_credit``: the prior is attention's own mass on the read clusters and
  the window, and the update acts on their log-masses. It is the posterior
  ("CE-like") credit rule at chunk level, with exact rather than first-order
  evidence, aimed at the ratchet inside the read.

``router="oracle"`` always includes the clusters holding the answer keys and
fills the rest of the budget by router rank, both in training and evaluation.
If the answer spans more than ``top_k`` clusters, the row's budget grows to
hold them all. It bounds what any router could reach at this budget and
clustering.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace

import torch
import torch.nn.functional as F
from torch import nn

from .credit import rank_against
from .ensemble import EnsembleLinear, by_member, member_means

CLUSTERINGS = ("kmeans", "block")
ROUTERS = ("stopgrad", "oracle", "exact", "counterfactual", "learned")
TARGETS = ("mass", "utility", "posterior")
SUMMARIES = ("mean", "bound")
EXPLORATIONS = ("none", "gumbel", "slot", "hindsight", "oracle")
EXPLORE_SEED_OFFSET = 40_000_009  # the selection's Gumbel stream, apart from the model's
BUDGETS = ("fixed", "regret")
CALIBRATIONS = ("expected", "none")
EMPTY_LOGIT = -1e9  # finite, so a zero update times an empty cluster's logit stays zero


@dataclass(frozen=True)
class SparseSpec:
    clustering: str = "kmeans"
    n_clusters: int = 32
    top_k: int = 4
    window: int = 1
    kmeans_iters: int = 4
    router: str = "stopgrad"
    beta: float = 1.0
    calibration: str = "expected"
    router_weight: float = 1.0
    budget: str = "fixed"
    k_min: int = 2
    k_max: int = 8
    target: str = "mass"  # learned router: attention's read mass, or the counterfactual utilities
    summary: str = "mean"  # learned router's cluster summary: mean key, or a per-dimension max/min bound
    explore: str = "none"
    temperature: float = 1.0
    explore_floor: float = 0.5  # slot exploration: the uniform share of the sampled slot's distribution
    # Chunk posteriors (module docstring, "Chunk posteriors"): the prior's power
    # tau, and the weight of the chunk credit on attention inside the read.
    prior_power: float = 1.0
    chunk_credit: float = 0.0

    def __post_init__(self) -> None:
        if self.clustering not in CLUSTERINGS:
            raise ValueError(f"unknown clustering {self.clustering!r}")
        if self.router not in ROUTERS:
            raise ValueError(f"unknown router {self.router!r}")
        if self.budget not in BUDGETS:
            raise ValueError(f"unknown budget {self.budget!r}")
        if self.calibration not in CALIBRATIONS:
            raise ValueError(f"unknown calibration {self.calibration!r}")
        if self.explore not in EXPLORATIONS:
            raise ValueError(f"unknown exploration {self.explore!r}")
        if not 1e-3 <= self.temperature <= 1e3:
            raise ValueError("temperature must be in [1e-3, 1e3]")
        if self.explore != "none" and self.router == "oracle":
            raise ValueError("the oracle fixes the selection; it has nothing to explore")
        if self.target not in TARGETS:
            raise ValueError(f"unknown router target {self.target!r}")
        if self.summary not in SUMMARIES:
            raise ValueError(f"unknown cluster summary {self.summary!r}")
        if not 0.0 <= self.prior_power <= 1.0 or self.chunk_credit < 0:
            raise ValueError("prior_power must be in [0, 1] and chunk_credit non-negative")
        uses_posterior = self.target == "posterior" or self.chunk_credit > 0
        if self.prior_power != 1.0 and not (uses_posterior and self.calibration == "expected"):
            # m - rho(y) with a prior other than m has no fixed point at a calibrated model (credit.py).
            raise ValueError("a tempered chunk prior needs a chunk posterior with expected calibration")
        if self.router != "learned" and (self.target, self.summary) != ("mass", "mean"):
            raise ValueError("target and summary choose how the learned router is trained and scores clusters")
        if self.explore != "none" and self.explore != "gumbel" and self.budget == "regret":
            raise ValueError(f"{self.explore} exploration needs a fixed budget")
        if self.explore in ("slot", "hindsight") and (self.top_k < 2 or not 0.0 <= self.explore_floor <= 1.0):
            raise ValueError("slot exploration needs top_k >= 2 and explore_floor in [0, 1]")
        if not 1 <= self.top_k <= self.n_clusters:
            raise ValueError("top_k must be in [1, n_clusters]")
        if self.window < 1:
            raise ValueError("the window must hold at least the last position")
        if self.budget == "regret" and not 1 <= self.k_min <= self.top_k <= self.k_max <= self.n_clusters:
            raise ValueError("the regret budget needs 1 <= k_min <= top_k <= k_max <= n_clusters")
        if self.budget == "regret" and self.router == "oracle":
            raise ValueError("the oracle fixes the selection; it has no budget to adapt")

    def to_dict(self) -> dict:
        return asdict(self)


def _presets() -> dict[str, SparseSpec]:
    arms = {
        "lsa": SparseSpec(),
        "oracle": SparseSpec(router="oracle"),
        "cf": SparseSpec(router="counterfactual"),
        "cf_uncal": SparseSpec(router="counterfactual", calibration="none"),
        "regret": SparseSpec(budget="regret"),
        "cf_regret": SparseSpec(router="counterfactual", budget="regret"),
        "exact": SparseSpec(router="exact"),
        "exact_slot": SparseSpec(router="exact", explore="slot"),
        "lsa_slot": SparseSpec(explore="slot"),
        "lsa_gumbel": SparseSpec(explore="gumbel"),
        "learn": SparseSpec(router="learned"),
        "learn_gumbel": SparseSpec(router="learned", explore="gumbel"),
        "learn_slot": SparseSpec(router="learned", explore="slot"),
        "learn_bound_slot": SparseSpec(router="learned", summary="bound", explore="slot"),
        "learn_utility_slot": SparseSpec(router="learned", target="utility", explore="slot"),
        "learn_gumbel_regret": SparseSpec(router="learned", explore="gumbel", budget="regret"),
        "lsa_hindsight": SparseSpec(explore="hindsight", explore_floor=0.1),
        "learn_hindsight": SparseSpec(router="learned", explore="hindsight", explore_floor=0.1),
        "lsa_oracle_train": SparseSpec(explore="oracle"),
        "learn_oracle_train": SparseSpec(router="learned", explore="oracle"),
        # Chunk posteriors: "_raw" is the uncalibrated mixture gradient (tau 1),
        # the plain name calibrated at tau 1, "_half" calibrated at tau 0.5.
        "learn_post_raw": SparseSpec(router="learned", target="posterior", calibration="none"),
        "learn_post": SparseSpec(router="learned", target="posterior"),
        "learn_post_half": SparseSpec(router="learned", target="posterior", prior_power=0.5),
        "lsa_chunk_raw": SparseSpec(chunk_credit=1.0, calibration="none"),
        "lsa_chunk": SparseSpec(chunk_credit=1.0),
        "lsa_chunk_half": SparseSpec(chunk_credit=1.0, prior_power=0.5),
        "oracle_chunk_raw": SparseSpec(router="oracle", chunk_credit=1.0, calibration="none"),
        "oracle_chunk": SparseSpec(router="oracle", chunk_credit=1.0),
        "oracle_chunk_half": SparseSpec(router="oracle", chunk_credit=1.0, prior_power=0.5),
        "learn_post_chunk": SparseSpec(router="learned", target="posterior", chunk_credit=1.0),
    }
    out = {}
    for clustering in CLUSTERINGS:
        prefix = "sparse" if clustering == "kmeans" else "block"
        for arm, spec in arms.items():
            out[f"{prefix}_{arm}"] = replace(spec, clustering=clustering)
    return out


SPARSE_PRESETS: dict[str, SparseSpec] = _presets()
SPARSE_FIELDS = tuple(SparseSpec.__dataclass_fields__)


@dataclass
class Routing:
    """One forward's selection, shared by the attention mask, the router loss and telemetry."""

    members: torch.Tensor  # (B, H, K, T) one-hot cluster membership; window keys belong to none
    counts: torch.Tensor  # (B, H, K)
    logits: torch.Tensor  # (B, H, Q, K) router logits; carry a gradient for the counterfactual and learned routers
    selected: torch.Tensor  # (B, H, Q, K) bool, the clusters read (sampled when exploring)
    attend: torch.Tensor  # (B, H, Q, T) bool: selected keys plus the window
    mu: torch.Tensor  # (B, H, K, dh) mean value per cluster, detached
    budget: torch.Tensor  # (B, H, Q) clusters granted
    regret: torch.Tensor | None = None  # (B, H, Q) R_hat on the provisional read
    answer_selected: torch.Tensor | None = None  # (B, Q) best head's fraction of answer keys attended
    greedy_answer_selected: torch.Tensor | None = None  # (B, Q) the same for the unexplored top-k, when exploring
    raw_scores: torch.Tensor | None = None  # (B, H, Q, T) every key's score, detached; set by the model


def cluster_keys(k: torch.Tensor, spec: SparseSpec) -> torch.Tensor:
    """One-hot membership (B, H, K, T) of every non-window key. Computed without gradient."""
    B, H, T, _ = k.shape
    K, n = spec.n_clusters, T - spec.window
    if n < K:
        raise ValueError(f"{n} clusterable keys cannot fill {K} clusters")
    with torch.no_grad():
        if spec.clustering == "block":
            assign = (torch.arange(n, device=k.device) * K // n).expand(B, H, n)
        else:
            x = F.normalize(k[:, :, :n].detach(), dim=-1)
            init = torch.linspace(0, n - 1, K, device=k.device).round().long()
            c = x[:, :, init]
            for _ in range(spec.kmeans_iters):
                onehot = F.one_hot((x @ c.transpose(-1, -2)).argmax(-1), K).to(x.dtype)  # (B, H, n, K)
                sums = onehot.transpose(-1, -2) @ x
                # An emptied cluster keeps its centroid; it may win keys back.
                c = torch.where(onehot.sum(-2)[..., None] > 0, F.normalize(sums, dim=-1), c)
            assign = (x @ c.transpose(-1, -2)).argmax(-1)
        members = F.one_hot(assign, K).to(k.dtype).transpose(-1, -2)  # (B, H, K, n)
        return F.pad(members, (0, spec.window))


def cluster_utilities(g: torch.Tensor, mu: torch.Tensor, heads: torch.Tensor) -> torch.Tensor:
    """u_b(y) = (G[y] - p.G) . (mu_b - y_h) for every label and cluster, (B, H, Q, C, K)."""
    shift = mu[:, :, None] - heads[..., None, :]  # (B, H, Q, K, dh)
    return g @ shift.transpose(-1, -2)


def expected_regret(u: torch.Tensor, selected: torch.Tensor, valid: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
    """E_{y~p}[max_{b not in S} u_b(y) - max_{b in S} u_b(y)], (B, H, Q)."""
    neg = torch.finfo(u.dtype).min
    sel = selected[..., None, :]
    out_ = (valid[..., None, :] & ~sel)
    best_out = u.masked_fill(~out_, neg).amax(-1)
    best_in = u.masked_fill(~sel, neg).amax(-1)
    r = torch.where(out_.any(-1), best_out - best_in, torch.zeros_like(best_out))
    return (p[:, None] * r).sum(-1)


def allocate_budget(regret: torch.Tensor, spec: SparseSpec, members: int = 1) -> torch.Tensor:
    """k_max clusters for the rows with the largest regret, k_min for the rest;
    mean top_k. Each member's batch is ranked on its own."""
    flat = by_member(regret, members).flatten(1)
    n = flat.shape[1]
    span = spec.k_max - spec.k_min
    n_wide = 0 if span == 0 else round(n * (spec.top_k - spec.k_min) / span)
    budget = torch.full_like(flat, spec.k_min, dtype=torch.long)
    if n_wide:
        budget.scatter_(1, flat.topk(n_wide, dim=1).indices, spec.k_max)
    return budget.view(regret.shape)


def cluster_extremes(x: torch.Tensor, members: torch.Tensor, window: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-dimension max and min of each cluster's members, (B, H, K, d) each;
    zero for empty clusters. ``q . k <= sum_i max(q_i hi_i, q_i lo_i)`` for every
    member k, so the bound tracks a cluster's best key, not its mean (Quest,
    Tang et al. 2024). Gradients reach the extreme members."""
    B, H, K, T = members.shape
    n = T - window
    idx = members[..., :n].argmax(-2)[..., None].expand(B, H, n, x.shape[-1])
    src = x[:, :, :n]
    base = x.new_zeros(B, H, K, x.shape[-1])
    hi = base.scatter_reduce(2, idx, src, "amax", include_self=False)
    lo = base.scatter_reduce(2, idx, src, "amin", include_self=False)
    return hi, lo


def cluster_log_mass(scores: torch.Tensor, members: torch.Tensor, window: int) -> torch.Tensor:
    """``logsumexp_{j in b} s_j`` per query and cluster, (B, H, Q, K), each
    cluster shifted by its own best score so none underflows however far it
    sits below the row's best. Empty clusters are left for the caller to mask."""
    B, H, K, T = members.shape
    n = T - window
    Q = scores.shape[2]
    idx = members[..., :n].argmax(-2)[:, :, None].expand(B, H, Q, n)
    src = scores[..., :n]
    top = src.new_zeros(B, H, Q, K).scatter_reduce(-1, idx, src, "amax", include_self=False)
    shifted = (src - top.gather(-1, idx)).exp()
    return src.new_zeros(B, H, Q, K).scatter_add(-1, idx, shifted).clamp_min(1).log() + top


CHUNK_READ_ELEMENTS = 1 << 24  # elements per slice of chunk_reads' weighted values


@torch.no_grad()
def chunk_reads(
    scores: torch.Tensor, v: torch.Tensor, members: torch.Tensor, window: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """What each head would read from each chunk alone, with its own attention
    restricted to that chunk: ``sum_{j in c} softmax_c(s)_j v_j``, (B, H, Q, K + 1,
    dh), and each chunk's log-mass ``logsumexp_{j in c} s_j``, (B, H, Q, K + 1).
    Component K is the window. Empty clusters read zero at log-mass -inf.

    The weighted values are scattered to their clusters a slice of rows at a
    time, so memory stays bounded at ``CHUNK_READ_ELEMENTS`` whatever the batch.
    """
    B, H, K, T = members.shape
    n = T - window
    Q, dh = scores.shape[2], v.shape[-1]
    assign = members[..., :n].argmax(-2)  # (B, H, n)
    idx = assign[:, :, None].expand(B, H, Q, n)
    src = scores[..., :n]
    top = src.new_zeros(B, H, Q, K).scatter_reduce(-1, idx, src, "amax", include_self=False)
    w = (src - top.gather(-1, idx)).exp()  # (B, H, Q, n), 1 at each cluster's best key
    z = w.new_zeros(B, H, Q, K).scatter_add(-1, idx, w)
    num = w.new_zeros(B, H, Q, K, dh)
    rows = max(1, CHUNK_READ_ELEMENTS // (H * Q * n * dh))
    for r in range(0, B, rows):
        part = w[r : r + rows, ..., None] * v[r : r + rows, :, None, :n]  # (b, H, Q, n, dh)
        num[r : r + rows].scatter_add_(-2, idx[r : r + rows, ..., None].expand_as(part), part)
    clusters = num / z.clamp_min(torch.finfo(w.dtype).tiny)[..., None]
    local = torch.softmax(scores[..., n:], -1) @ v[:, :, n:]  # (B, H, Q, dh)
    log_mass = torch.where(z > 0, z.clamp_min(torch.finfo(w.dtype).tiny).log() + top, float("-inf"))
    reads = torch.cat([clusters, local[..., None, :]], -2)
    return reads, torch.cat([log_mass, torch.logsumexp(scores[..., n:], -1, keepdim=True)], -1)


def with_window(reads: torch.Tensor, log_mass: torch.Tensor) -> torch.Tensor:
    """Each cluster read together with the window, as every sparse read is:
    the softmax over both is the two reads mixed by their masses. (B, H, Q, K, dh)."""
    share = torch.sigmoid(log_mass[..., :-1] - log_mass[..., -1:])[..., None]  # 0 for an empty cluster
    return share * reads[..., :-1, :] + (1 - share) * reads[..., -1:, :]


@torch.no_grad()
def chunk_read_logp(model, fwd, reads: torch.Tensor) -> torch.Tensor:
    """``log p(y | head h's read replaced by reads[..., c, :], other heads
    unchanged)`` for every label, (B, H, Q, K', C). Exact through the nonlinear
    readout, not first order. The reads come from every key's score
    (``routing.raw_scores``), so they cover clusters the selection skipped:
    training-time dense compute."""
    B, H, Q, K1, dh = reads.shape
    out = model.head_out(reads.reshape(B, H, Q * K1, dh), detach=True).view(B, H, Q, K1, -1)
    resid = fwd.resid.detach()[:, None, :, None] - fwd.contrib.detach()[:, :, :, None] + out
    return torch.log_softmax(model.frozen_readout(resid), -1)


def chunk_update(
    log_prior: torch.Tensor, loglik: torch.Tensor, targets: torch.Tensor, p: torch.Tensor, valid: torch.Tensor,
    prior_power: float, calibrated: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Gradient on a softmax's logits from a chunk posterior, and the posterior.

    ``rho(y) = softmax_c(tau log pi_c + log L_c(y))`` over ``valid`` components,
    with ``log_prior`` = log pi (B, H, Q, K') and ``loglik`` = log L (B, H, Q, K',
    C). Uncalibrated at tau = 1, ``pi - rho(y)`` is the exact gradient of the
    mixture likelihood ``-log sum_c pi_c L_c(y)`` (REALM's retriever gradient),
    and already zero-mean under the mixture's own predictive. Calibrated, it is
    ``E_{y'~p}[rho(y')] - rho(y)``, zero-mean under the model's prediction p at
    any tau (credit.py, ``posterior``). Returns both (B, H, Q, K')."""
    neg = float("-inf")
    logits = (prior_power * log_prior)[..., None] + loglik  # (B, H, Q, K', C)
    rho_all = torch.softmax(logits.masked_fill(~valid[..., None], neg), -2)
    B, H, Q, K1, C = rho_all.shape
    rho = rho_all.gather(-1, targets[:, None, :, None, None].expand(B, H, Q, K1, 1))[..., 0]
    base = (p[:, None, :, None, :] * rho_all).sum(-1) if calibrated else log_prior.exp() * valid
    return base - rho, rho


class SparseRouter(nn.Module):
    """Attached to ``CreditSim.router``; the model calls ``route`` in its forward and
    ``credit_loss`` adds ``loss``. Only the learned router holds parameters: its
    own query and key projections, copied from ``model``'s at construction.
    ``model`` also supplies the ensemble's seeds, for the exploration streams."""

    def __init__(self, spec: SparseSpec, model):
        super().__init__()
        self.spec = spec
        self.members = model.members
        self.n_heads, self.d_head = model.cfg.n_heads, model.cfg.d_head
        if spec.router == "learned":
            E, d, H, dh = model.members, model.cfg.d_model, self.n_heads, self.d_head
            self.wq = EnsembleLinear(E, d, H * dh, bias=False)
            self.wk = EnsembleLinear(E, d, H * dh, bias=False)
            with torch.no_grad():
                self.wq.weight.copy_(model.wq.weight)
                self.wk.weight.copy_(model.wk.weight)
        self.explore_gens = (
            [torch.Generator().manual_seed(s + EXPLORE_SEED_OFFSET) for s in model.seeds]
            if spec.explore not in ("none", "oracle") else None
        )

    def cluster_logits(
        self, qin: torch.Tensor, kin: torch.Tensor, q: torch.Tensor, k: torch.Tensor, members: torch.Tensor,
        counts: torch.Tensor,
    ) -> torch.Tensor:
        """Router logits (B, H, Q, K), empty clusters at EMPTY_LOGIT. They carry a
        gradient only for the routers that are trained: the counterfactual one
        into attention's q and k, the learned one into its own projections only.
        The exact router's logits are attention's cluster log-mass, from every
        key's score: a bound that spends dense compute."""
        spec = self.spec
        B, H, T, dh = k.shape
        Q = q.shape[2]
        empty = counts == 0
        size = counts.clamp_min(1)[..., None]
        if spec.router == "learned":
            rq = self.wq(qin.detach()).view(B, Q, H, dh).transpose(1, 2)
            rk = self.wk(kin.detach()).view(B, T, H, dh).transpose(1, 2)
            if spec.summary == "mean":
                logits = rq @ ((members @ rk) / size).transpose(-1, -2) / dh**0.5 + size.log().transpose(-1, -2)
            else:
                hi, lo = cluster_extremes(rk, members, spec.window)
                rq = rq[..., None, :]
                logits = torch.maximum(rq * hi[:, :, None], rq * lo[:, :, None]).sum(-1) / dh**0.5
        elif spec.router == "exact":
            with torch.no_grad():
                logits = cluster_log_mass(q @ k.transpose(-1, -2) / dh**0.5, members, spec.window)
        else:
            with torch.set_grad_enabled(spec.router == "counterfactual" and torch.is_grad_enabled()):
                logits = q @ ((members @ k) / size).transpose(-1, -2) / dh**0.5
        return logits.masked_fill(empty[:, :, None], EMPTY_LOGIT)

    def gumbel(self, shape: torch.Size, device: torch.device) -> torch.Tensor:
        """Standard Gumbel noise, each member's rows from its own CPU stream."""
        rows = (shape[0] // self.members, *shape[1:])
        draws = [torch.empty(rows).exponential_(generator=g) for g in self.explore_gens]
        return -torch.cat(draws).clamp_min(torch.finfo(torch.float32).tiny).log().to(device)

    def explore_priority(
        self, logits: torch.Tensor, greedy_rank: torch.Tensor, budget: torch.Tensor, valid: torch.Tensor,
        slot_scores: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Priorities whose top ``budget`` is the explored selection.

        ``gumbel``: ``logits / temperature`` plus Gumbel noise, so the top k is a
        Plackett-Luce sample without replacement (Gumbel-top-k). ``slot`` and
        ``hindsight``: the greedy top k - 1, plus one cluster drawn from the rest
        by ``(1 - floor) softmax(slot_scores / temperature) + floor * uniform``,
        so every cluster is read with probability at least
        ``floor / (n_valid - k + 1)`` however far it is buried. ``slot_scores``
        are the router logits (``slot``) or the label's posterior scores
        (``hindsight``, see ``hindsight_scores``). Empty clusters are never chosen.
        """
        spec = self.spec
        noise = self.gumbel(logits.shape, logits.device)
        if spec.explore == "gumbel":
            return logits / spec.temperature + noise
        slot_scores = logits if slot_scores is None else slot_scores
        keep = (greedy_rank < budget[..., None] - 1) & valid
        rest = valid & ~keep
        sampled = torch.softmax((slot_scores / spec.temperature).masked_fill(~rest, float("-inf")), -1)
        uniform = rest / rest.sum(-1, keepdim=True).clamp_min(1)
        mix = ((1 - spec.explore_floor) * sampled + spec.explore_floor * uniform).log()
        priority = torch.where(rest, mix + noise, float("-inf"))
        return torch.where(keep, float("inf"), priority)

    @torch.no_grad()
    def hindsight_scores(
        self, model, batch, xq: torch.Tensor, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
        members: torch.Tensor, attend: torch.Tensor,
    ) -> torch.Tensor:
        """Cluster scores of the label's posterior over what to read next, (B, H, Q, K).

        On the provisional read ``attend`` (the greedy top k - 1), every key's
        first-order advantage under the observed label is ``A_j(y) = (G[y] -
        p.G) . (v_j - y_h)`` (model.advantage_factors). Read as a log-likelihood
        ratio, a cluster's evidence that it holds what explains y is
        ``logsumexp_{j in b} beta A_j(y)``: dominated by its best key, not
        diluted by its mean. The row constant ``(G[y] - p.G) . y_h`` cancels in
        the softmax over clusters, so it is dropped. Training only: it reads the
        label, as every gradient does; evaluation never calls it.
        """
        dh = k.shape[-1]
        scores = (q @ k.transpose(-1, -2) / dh**0.5).masked_fill(~attend, float("-inf"))
        heads = torch.softmax(scores, -1) @ v
        resid = xq + model.head_out(heads).sum(1)
        p = torch.softmax(model.readout(resid), -1)
        g = model.label_jacobian(resid, p)  # (B, H, Q, C, dh)
        B, H, Q, C, _ = g.shape
        gy = g.gather(-2, batch.targets[:, None, :, None, None].expand(B, H, Q, 1, dh))[..., 0, :]
        advantage = gy @ v.detach().transpose(-1, -2)  # (B, H, Q, T)
        return cluster_log_mass(self.spec.beta * advantage, members, self.spec.window)

    def route(
        self, model, batch, xq: torch.Tensor, qin: torch.Tensor, kin: torch.Tensor, q: torch.Tensor, k: torch.Tensor,
        v: torch.Tensor,
    ) -> Routing:
        spec = self.spec
        B, H, T, dh = k.shape
        K = spec.n_clusters
        members = cluster_keys(k, spec)
        counts = members.sum(-1)
        empty = counts == 0
        mu = (members @ v.detach()) / counts.clamp_min(1)[..., None]
        logits = self.cluster_logits(qin, kin, q, k, members, counts)
        rank_logits = logits.detach()
        Q = q.shape[2]
        budget = torch.full((B, H, Q), spec.top_k, dtype=torch.long, device=k.device)
        if spec.router == "oracle":
            holds = (batch.relevant[:, None].to(k.dtype) @ members.transpose(-1, -2)) > 0  # (B, H, Q, K)
            rank_logits = rank_logits.masked_fill(holds, float("inf"))
            budget = torch.maximum(budget, holds.sum(-1))
        valid = ~empty[:, :, None].expand(B, H, Q, K)

        def ranks(x: torch.Tensor) -> torch.Tensor:
            order = x.argsort(-1, descending=True)
            rank = torch.empty_like(order)
            rank.scatter_(-1, order, torch.arange(K, device=k.device).expand_as(order))
            return rank

        greedy_rank = ranks(rank_logits)
        explores = spec.explore != "none" and self.training

        def attend_for(budget: torch.Tensor, rank: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            selected = (rank < budget[..., None]) & valid
            attend = (selected.to(k.dtype) @ members) > 0
            attend[..., T - spec.window :] = True
            return selected, attend

        rank = greedy_rank
        if explores and spec.explore == "oracle":
            # A bound: training reads every answer cluster (as router "oracle"), evaluation the router's top k.
            holds = (batch.relevant[:, None].to(k.dtype) @ members.transpose(-1, -2)) > 0
            rank = ranks(rank_logits.masked_fill(holds, float("inf")))
            budget = torch.maximum(budget, holds.sum(-1))
        elif explores:
            slot_scores = None
            if spec.explore == "hindsight":
                _, provisional = attend_for(budget - 1, greedy_rank)
                slot_scores = self.hindsight_scores(model, batch, xq, q, k, v, members, provisional)
            rank = ranks(self.explore_priority(rank_logits, greedy_rank, budget, valid, slot_scores))

        regret = None
        if spec.budget == "regret":
            with torch.no_grad():
                selected, attend = attend_for(torch.full((B, H, Q), spec.k_min, dtype=torch.long, device=k.device), rank)
                scores = (q @ k.transpose(-1, -2) / dh**0.5).masked_fill(~attend, float("-inf"))
                heads = torch.softmax(scores, -1) @ v
                contrib = model.head_out(heads)
                resid = xq + contrib.sum(1)
                p = torch.softmax(model.readout(resid), -1)
                u = cluster_utilities(model.label_jacobian(resid, p), mu, heads)
                regret = expected_regret(u, selected, valid, p)
                budget = allocate_budget(regret, spec, model.members)
        selected, attend = attend_for(budget, rank)

        answer_selected = greedy_answer_selected = None
        if batch.relevant is not None:
            rel = batch.relevant[:, None]

            def answer_fraction(attend: torch.Tensor) -> torch.Tensor:  # best head's, (B, Q)
                frac = (attend & rel).sum(-1) / rel.sum(-1).clamp_min(1)
                return frac.max(1).values.to(k.dtype)

            answer_selected = answer_fraction(attend)
            # A regret budget is set on the explored provisional read, so the
            # greedy counterfactual would need its own; it is reported only for fixed budgets.
            if explores and spec.budget == "fixed":
                greedy_answer_selected = answer_fraction(attend_for(torch.full_like(budget, spec.top_k), greedy_rank)[1])
        return Routing(members, counts, logits, selected, attend, mu, budget, regret, answer_selected,
                       greedy_answer_selected)

    def loss(self, model, fwd, batch, state, credit: bool = True) -> torch.Tensor:
        """The trained routers' losses (zero for the others), plus telemetry: the
        counterfactual router's update on its utilities, the learned router's
        listwise CE against attention's mass over the clusters it read, or its
        update toward the chunk posterior; and, with ``credit``, the chunk credit
        on attention."""
        spec, routing = self.spec, fwd.routing
        p = torch.softmax(fwd.logits.detach(), -1)  # (B, Q, C)
        g = model.label_jacobian(fwd.resid, p)
        u = cluster_utilities(g, routing.mu, fwd.heads.detach())  # (B, H, Q, C, K)
        B, H, Q, C, K = u.shape
        idx = batch.targets[:, None, :, None, None].expand(B, H, Q, 1, K)
        u_obs = u.gather(-2, idx)[..., 0, :]  # (B, H, Q, K)
        self._record(routing, u_obs, batch, state, spec.beta)
        loss = fwd.logits.new_zeros(())
        chunk_credit = credit and spec.chunk_credit > 0
        if spec.target == "posterior" or chunk_credit:
            reads, log_mass = chunk_reads(routing.raw_scores, fwd.v.detach(), routing.members, spec.window)
            if spec.target == "posterior":
                loglik = chunk_read_logp(model, fwd, with_window(reads, log_mass))  # (B, H, Q, K, C)
                loss = loss + self.posterior_loss(routing, loglik, batch, p, state)
            if chunk_credit:
                loglik = chunk_read_logp(model, fwd, reads)  # (B, H, Q, K + 1, C), the window alone last
                loss = loss + spec.chunk_credit * self.chunk_credit_loss(fwd, loglik, batch, p, state)
        if spec.router == "learned" and spec.target == "mass":
            return loss + self.read_loss(fwd.attn, routing, state)
        if spec.router != "counterfactual" and not (spec.router == "learned" and spec.target == "utility"):
            return loss
        # The counterfactual update, on attention's q and k (counterfactual) or
        # on the learned router's own projections (target "utility").
        log_prior = torch.log_softmax(routing.logits.detach(), -1)
        rho = torch.softmax(log_prior + spec.beta * u_obs, -1)
        if spec.calibration == "expected":
            base = (p[:, None, :, :, None] * torch.softmax(log_prior[..., None, :] + spec.beta * u, -1)).sum(-2)
        else:
            base = log_prior.exp()
        update = (base - rho) / state.tokens
        # Zero-valued, so the reported loss stays the CE; its gradient on the logits is the update.
        logits = routing.logits
        return loss + spec.router_weight * (update * (logits - logits.detach())).sum()

    def posterior_loss(self, routing: Routing, loglik: torch.Tensor, batch, p: torch.Tensor, state) -> torch.Tensor:
        """The learned router's update toward the chunk posterior over every
        cluster, read or not (module docstring, "Chunk posteriors"). ``loglik``
        is each cluster read with the window, (B, H, Q, K, C). Zero-valued; its
        gradient on the router logits is ``chunk_update``'s, per token."""
        spec = self.spec
        valid = (routing.counts > 0)[:, :, None].expand_as(routing.logits)
        log_prior = torch.log_softmax(routing.logits.detach().masked_fill(~valid, float("-inf")), -1)
        update, rho = chunk_update(
            log_prior, loglik, batch.targets, p, valid, spec.prior_power, spec.calibration == "expected"
        )
        self._record_posterior(routing, loglik, rho, valid, batch, state, "router")
        logits = routing.logits
        return spec.router_weight * ((update / state.tokens) * (logits - logits.detach())).sum()

    def chunk_credit_loss(self, fwd, loglik: torch.Tensor, batch, p: torch.Tensor, state) -> torch.Tensor:
        """Chunk credit on attention inside the read: the components are the read
        clusters and the window, attention's mass on them ``m_c`` is the prior,
        and the update ``chunk_update(log m, log L)`` acts on their log-masses
        ``l_c = logsumexp_{j in c} s_j``. Key j of component c gets ``a_j (1 -
        rho_c / m_c)`` uncalibrated: the gradient of ``-log sum_c m_c L_c(y)``
        through the chunk masses with each ``L_c`` held fixed (it also depends
        on attention within the chunk; that path is dropped), a mixture over
        chunks whose components are read whole, not one key at a time. The scores carry it straight to q and k, beside the
        rule that credits them for the CE loss. Zero-valued."""
        spec, routing = self.spec, fwd.routing
        n = routing.members.shape[-1] - spec.window
        # Masked to the read, with gradient. Unread keys go to 0 rather than
        # -inf: an all -inf cluster's log-mass is nan, and nan survives a zero
        # gradient through exp. Selection takes whole clusters, so every read
        # cluster is finite and the unread ones are masked below.
        scores = fwd.scores.masked_fill(~routing.attend, 0.0)
        l = torch.cat([
            cluster_log_mass(scores, routing.members, spec.window).masked_fill(~routing.selected, float("-inf")),
            torch.logsumexp(scores[..., n:], -1, keepdim=True),
        ], -1)  # (B, H, Q, K + 1)
        read = torch.cat([routing.selected, torch.ones_like(routing.selected[..., :1])], -1)
        log_prior = torch.log_softmax(l.detach(), -1)
        update, rho = chunk_update(
            log_prior, loglik, batch.targets, p, read, spec.prior_power, spec.calibration == "expected"
        )
        self._record_posterior(routing, loglik[..., :-1, :], rho[..., :-1], routing.selected, batch, state, "chunk")
        l = l.masked_fill(~read, 0.0)
        return ((update / state.tokens) * (l - l.detach())).sum()

    @staticmethod
    @torch.no_grad()
    def _record_posterior(
        routing: Routing, loglik: torch.Tensor, rho: torch.Tensor, valid: torch.Tensor, batch, state, prefix: str,
    ) -> None:
        """Per-query telemetry on a chunk posterior over clusters:

        * ``<prefix>_post_rank``: fraction of other valid clusters whose ``log
          L_c(y)`` is at least the answer cluster's (ties against it): 0 means
          the exact chunk likelihood singles the answer out in this row;
        * ``<prefix>_post_mass``: the posterior's total mass on answer clusters.

        Rows whose answer is in no valid cluster are left out. For the chunk
        credit the valid clusters are the read ones, so its telemetry is
        conditioned on the answer's cluster having been read."""
        B, H, Q, K, C = loglik.shape
        ll = loglik.gather(-1, batch.targets[:, None, :, None, None].expand(B, H, Q, K, 1))[..., 0]
        holds = ((batch.relevant[:, None].to(ll.dtype) @ routing.members.transpose(-1, -2)) > 0) & valid
        n_hold = holds.sum(-1)
        ll = ll.masked_fill(~valid, 0.0)
        answer = (ll * holds).sum(-1) / n_hold.clamp_min(1)
        rank = rank_against(ll, answer, valid & ~holds)
        mass = (rho * holds).sum(-1)
        E = state.members
        w = by_member((n_hold > 0).to(ll.dtype), E)

        def by_query(x: torch.Tensor) -> torch.Tensor:
            return (by_member(x, E) * w).sum(dim=(1, 2)) / w.sum(dim=(1, 2)).clamp_min(1)

        state.telemetry[f"{prefix}_post_rank_by_query"] = by_query(rank)
        state.telemetry[f"{prefix}_post_mass_by_query"] = by_query(mass)

    @staticmethod
    def read_loss(attn: torch.Tensor, routing: Routing, state) -> torch.Tensor:
        """Listwise CE of the router's softmax over the read clusters S against
        attention's mass on them, renormalised over S (module docstring, "Learned
        router"). Each member's mean over rows, summed over members. A row whose
        read clusters hold no mass in float (attention all on the window) has no
        target and contributes zero; one read cluster gives a zero gradient."""
        sel = routing.selected
        mass = (attn.detach() @ routing.members.transpose(-1, -2)) * sel  # (B, H, Q, K)
        total = mass.sum(-1, keepdim=True)
        target = mass / total.clamp_min(torch.finfo(mass.dtype).tiny)
        has = (total[..., 0] > 0).to(mass.dtype)
        logp = torch.log_softmax(routing.logits.masked_fill(~sel, float("-inf")), -1).masked_fill(~sel, 0.0)
        ce = -(target * logp).sum(-1) * has
        with torch.no_grad():
            entropy = -(target * target.clamp_min(torch.finfo(mass.dtype).tiny).log()).sum(-1)
            E = state.members
            fit = by_member((ce - entropy * has).detach(), E)  # KL(m^S || pi^S) per row
            w = by_member(has, E)
            state.telemetry["router_fit_by_query"] = (fit.sum(dim=(1, 2)) / w.sum(dim=(1, 2)).clamp_min(1))
            state.telemetry["router_target_rows_by_query"] = w.mean(dim=(1, 2))
        return member_means(ce, E).sum()

    @staticmethod
    @torch.no_grad()
    def _record(routing: Routing, u_obs: torch.Tensor, batch, state, beta: float) -> None:
        """Per-query telemetry, the cluster analogues of credit.record_credit:

        * ``router_answer_u``: mean utility of the clusters holding answer keys, nats/token;
        * ``router_answer_rank``: the fraction of other clusters whose utility is at
          least that (ties count against it): 0.5 or more and one label cannot tell
          the answer's cluster apart;
        * ``router_answer_lift``: their log mass under ``softmax(log pi + beta u)``;
        * ``router_answer_logit_rank``: the same rank by router logit, which
          decides the selection: below ``top_k / n_clusters`` the answer is read;
        * ``router_answer_selected``, ``router_budget`` (clusters), ``router_keys``
          (attended keys), and ``router_regret`` when the budget adapts;
        * ``router_greedy_selected`` when exploring: the answer fraction the
          unexplored top-k would have read, which is what evaluation reads.
        """
        holds = (batch.relevant[:, None].to(u_obs.dtype) @ routing.members.transpose(-1, -2)) > 0
        valid = (routing.counts > 0)[:, :, None].expand_as(holds)
        n_hold = holds.sum(-1)
        answer_u = (u_obs * holds).sum(-1) / n_hold.clamp_min(1)
        others = valid & ~holds
        rank = rank_against(u_obs, answer_u, others)
        # Empty clusters sit at EMPTY_LOGIT, which would set rank_against's tie tolerance.
        logits = routing.logits.detach().masked_fill(~valid, 0.0)
        answer_logit = (logits * holds).sum(-1) / n_hold.clamp_min(1)
        logit_rank = rank_against(logits, answer_logit, others)
        has = (n_hold > 0).to(u_obs.dtype)
        log_post = torch.log_softmax(torch.log_softmax(routing.logits.detach(), -1) + beta * u_obs, -1)
        lift = (log_post * holds).sum(-1) / n_hold.clamp_min(1)

        E = state.members
        w = by_member(has, E)

        def by_query(x: torch.Tensor) -> torch.Tensor:  # per member, mean over rows whose answer is in some cluster
            return (by_member(x, E) * w).sum(dim=(1, 2)) / w.sum(dim=(1, 2)).clamp_min(1)

        def mean_rows(x: torch.Tensor) -> torch.Tensor:  # (E * B, [H,] Q) -> (E, Q)
            x = by_member(x.to(u_obs.dtype), E)
            return x.mean(dim=tuple(range(1, x.dim() - 1)))

        tel = state.telemetry
        tel["router_answer_u_by_query"] = by_query(answer_u)
        tel["router_answer_lift_by_query"] = by_query(lift)
        tel["router_answer_rank_by_query"] = by_query(rank)
        tel["router_answer_logit_rank_by_query"] = by_query(logit_rank)
        tel["router_answer_selected_by_query"] = mean_rows(routing.answer_selected)
        tel["router_budget_by_query"] = mean_rows(routing.budget)
        tel["router_keys_by_query"] = mean_rows(routing.attend.sum(-1))
        if routing.greedy_answer_selected is not None:
            tel["router_greedy_selected_by_query"] = mean_rows(routing.greedy_answer_selected)
        if routing.regret is not None:
            tel["router_regret_by_query"] = mean_rows(routing.regret)
