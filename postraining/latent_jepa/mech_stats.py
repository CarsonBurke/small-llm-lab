"""Paired tests, Holm, bootstrap CIs and the pre-registered MDE for the
mechanism study's causal jobs (docs/latent_jepa/latent_jepa_thought_mechanism_plan_20261029.md
§5.3, §5.3a). CPU only.

A causal contrast compares two conditions on the same recipients: a (N,)
0/1 outcome under each (for example "the answer equals the exact
counterfactual" under the probe-subspace swap and under the random-subspace
swap). The test is the exact McNemar test on the discordant recipients,
two-sided. Holm-Bonferroni runs over the job's pre-registered family.
"""

from __future__ import annotations

import numpy as np
from scipy import stats


def mcnemar(a: np.ndarray, b: np.ndarray) -> dict:
    """Exact two-sided McNemar test of paired 0/1 outcomes a against b."""
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    if a.shape != b.shape:
        raise ValueError("paired outcomes have one entry per recipient each")
    up, down = int((a & ~b).sum()), int((~a & b).sum())
    n = up + down
    p = 1.0 if n == 0 else float(stats.binomtest(up, n, 0.5).pvalue)
    return {"n": int(a.size), "a_rate": float(a.mean()) if a.size else float("nan"),
            "b_rate": float(b.mean()) if b.size else float("nan"),
            "difference": float(a.mean() - b.mean()) if a.size else float("nan"),
            "a_only": up, "b_only": down, "p": p}


def holm(pvalues: list[float], alpha: float = 0.05) -> tuple[list[float], list[bool]]:
    """Holm-adjusted p-values and rejections at ``alpha``."""
    p = np.asarray(pvalues, dtype=np.float64)
    m = len(p)
    order = np.argsort(p, kind="stable")
    adjusted = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[i]))
        adjusted[i] = running
    return adjusted.tolist(), (adjusted <= alpha).tolist()


def bootstrap_difference(a: np.ndarray, b: np.ndarray, strata: np.ndarray, rng: np.random.Generator,
                         draws: int = 2000) -> tuple[float, float]:
    """95% CI of mean(a - b), resampling recipients within strata."""
    diff = np.asarray(a, np.float64) - np.asarray(b, np.float64)
    groups = [np.flatnonzero(strata == s) for s in np.unique(strata)]
    boots = np.empty(draws)
    for t in range(draws):
        boots[t] = np.concatenate([diff[g[rng.integers(0, len(g), len(g))]] for g in groups]).mean()
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return float(lo), float(hi)


def cluster_bootstrap_difference(a: np.ndarray, b: np.ndarray, clusters: np.ndarray, rng: np.random.Generator,
                                 draws: int = 2000) -> tuple[float, float]:
    """95% CI of mean(a - b), resampling whole clusters (recipients that share
    a donor are not independent)."""
    diff = np.asarray(a, np.float64) - np.asarray(b, np.float64)
    ids, inverse = np.unique(clusters, return_inverse=True)
    sums = np.bincount(inverse, diff, len(ids))
    sizes = np.bincount(inverse, minlength=len(ids)).astype(np.float64)
    pick = rng.integers(0, len(ids), (draws, len(ids)))
    boots = sums[pick].sum(1) / sizes[pick].sum(1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return float(lo), float(hi)


def mcnemar_power(n: int, p0: float, delta: float, alpha: float) -> float:
    """Exact power of the two-sided McNemar test at level ``alpha`` with n
    recipients, the control rate p0 and the treatment rate p0 + delta,
    the two conditions' outcomes independent across recipients' pairs.
    Positively correlated paired outcomes, the usual case for two swaps of
    one recipient, have fewer discordant pairs and so more power."""
    p1 = p0 + delta
    p10, p01 = p1 * (1 - p0), p0 * (1 - p1)
    pd = p10 + p01
    if pd <= 0:
        return 0.0
    q = p10 / pd
    power = 0.0
    nd = np.arange(n + 1)
    weights = stats.binom.pmf(nd, n, pd)
    for d, w in zip(nd, weights):
        if w < 1e-12 or d == 0:
            continue
        # the smallest k with a two-sided p <= alpha (k discordant toward a)
        k = np.arange(d + 1)
        lower = stats.binom.cdf(k, d, 0.5)
        upper = stats.binom.sf(k - 1, d, 0.5)
        reject = np.minimum(1.0, 2 * np.minimum(lower, upper)) <= alpha
        power += w * float(stats.binom.pmf(k[reject], d, q).sum())
    return power


def mde(n: int, p0: float, alpha: float, power: float = 0.8, step: float = 0.0025) -> float:
    """The smallest rate difference the exact McNemar test detects with
    ``power`` at level ``alpha`` (nan when none up to 1 - p0)."""
    delta = step
    while p0 + delta <= 1:
        if mcnemar_power(n, p0, delta, alpha) >= power:
            return delta
        delta += step
    return float("nan")
