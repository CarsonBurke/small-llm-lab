#!/usr/bin/env python3
"""Deterministic scalar estimator audit; no model, learning, or sampled rollouts.

For a fixed history and z ~ N(mu, sigma), compare estimates of the mean
parameter's reward gradient. All critic functions below are prescribed analytic
functions. The hybrid uses a stop-gradient residual in its score term.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


PROXIES = {
    "increasing_sigmoid": {"slope": 4.0, "offset": 0.0},
    "decreasing_sigmoid": {"slope": -4.0, "offset": 0.0},
    "constant_half": {"slope": 0.0, "offset": 0.0},
}


def normal_pdf(value):
    return np.exp(-np.asarray(value) ** 2 / 2) / math.sqrt(2 * math.pi)


def true_mean_gradient(mu: float, sigma: float, threshold: float) -> float:
    if sigma <= 0:
        raise ValueError("sigma must be positive")
    return float(normal_pdf((threshold - mu) / sigma) / sigma)


def quadrature(mu=0.0, sigma=1.0, threshold=0.0, order=256, cutoff=10.0):
    """Gaussian integration, split at the reward discontinuity.

    Missing mass outside +/-cutoff standard deviations is reported, never
    renormalized. Splitting makes each reward-side integrand smooth.
    """
    if sigma <= 0 or order < 8 or cutoff <= 0:
        raise ValueError("invalid quadrature parameters")
    boundary = (threshold - mu) / sigma
    knots = sorted(set([-cutoff, max(-cutoff, min(cutoff, boundary)), cutoff]))
    nodes, weights = np.polynomial.legendre.leggauss(order)
    eps_parts, weight_parts = [], []
    for lo, hi in zip(knots, knots[1:]):
        eps = (hi - lo) / 2 * nodes + (hi + lo) / 2
        eps_parts.append(eps)
        weight_parts.append(weights * (hi - lo) / 2 * normal_pdf(eps))
    eps, probability_weights = np.concatenate(eps_parts), np.concatenate(weight_parts)
    z = mu + sigma * eps
    return z, eps / sigma, probability_weights


def critic(z, slope, offset):
    logit = slope * z + offset
    q = np.exp(-np.logaddexp(0.0, -logit))
    derivative = slope * q * (1 - q)
    return q, derivative


def moments(estimates, weights, truth):
    mean = float(weights @ estimates)
    second = float(weights @ np.square(estimates))
    return {"mean": mean, "bias": mean - truth,
            "variance": max(0.0, second - mean * mean),
            "mean_squared_error_single_action": second - 2 * truth * mean + truth * truth}


def trajectory_length_counterexample():
    """Enumerate all nine two-rollout groups, with no sampled randomness.

    One categorical stochastic decision chooses a deterministic continuation.
    Later nodes have zero score. Two positive-reward choices differ only in
    trajectory length; a reward gradient should treat them equally.
    """
    probabilities = np.full(3, 1 / 3)
    rewards, lengths = np.array([0.0, 1.0, 1.0]), np.array([1, 2, 10])
    scores = np.eye(3) - probabilities[None, :]
    fixed_rows, random_actions = np.zeros(3), np.zeros(3)
    for first in range(3):
        for second in range(3):
            actions = [first, second]
            values = rewards[actions]
            advantages = values - values.mean()
            numerator = (advantages[:, None] * scores[actions]).sum(0)
            probability = probabilities[first] * probabilities[second]
            fixed_rows += probability * numerator / 2
            random_actions += probability * numerator / lengths[actions].sum()
    truth = probabilities * (rewards - probabilities @ rewards)
    per_length = rewards / lengths
    per_length_gradient = probabilities * (per_length - probabilities @ per_length)
    return {"probabilities": probabilities.tolist(), "terminal_rewards": rewards.tolist(),
            "trajectory_lengths": lengths.tolist(), "group": 2, "enumerated_groups": 9,
            "true_expected_terminal_reward_gradient": truth.tolist(),
            "group_centered_fixed_trajectory_mean": fixed_rows.tolist(),
            "group_centered_random_valid_action_mean": random_actions.tolist(),
            "true_expected_reward_divided_by_length_gradient": per_length_gradient.tolist(),
            "own_group_mean_gradient_factor": 0.5,
            "interpretation": "Random total-action normalization changes gradient direction, not just scale, and is not the reward/length objective either."}


def analyze(mu=0.0, sigma=1.0, threshold=0.0, order=256, cutoff=10.0):
    z, score, weights = quadrature(mu, sigma, threshold, order, cutoff)
    reward = (z > threshold).astype(float)
    truth = true_mean_gradient(mu, sigma, threshold)
    pure_score = moments(score * reward, weights, truth)
    proxies = {}
    for name, config in PROXIES.items():
        q, dq_dz = critic(z, **config)
        # This is an explicitly evaluated gradient estimator. If expressed as
        # a torch surrogate, detach R-q inside score*(R-q); do not differentiate
        # that product through q a second time.
        pathwise = dq_dz
        residual = score * (reward - q)
        hybrid = pathwise + residual
        proxies[name] = {
            "critic": {**config, "formula": "sigmoid(slope*z + offset); zero slope gives 0.5"},
            "pathwise_only": moments(pathwise, weights, truth),
            "score_residual_only": moments(residual, weights, truth),
            "hybrid": moments(hybrid, weights, truth),
            "hybrid_variance_over_pure_score": float(moments(hybrid, weights, truth)["variance"] / pure_score["variance"]),
        }
    return {
        "schema": "latent_jepa_critic_estimator_proxy/v1",
        "purpose": "deterministic analytic correctness/variance proxy; no training or efficacy evidence",
        "distribution": {"mu": mu, "sigma": sigma, "threshold": threshold,
                         "reward": "1{z > threshold}", "gradient_parameter": "Gaussian mean mu"},
        "integration": {"method": "Gauss-Legendre split at reward threshold", "order_per_interval": order,
                        "standard_deviation_cutoff": cutoff, "retained_probability_mass": float(weights.sum()),
                        "omitted_probability_mass_bound": math.erfc(cutoff / math.sqrt(2))},
        "true_mean_gradient": truth,
        "pure_score": pure_score,
        "proxies": proxies,
        "trajectory_length_counterexample": trajectory_length_counterexample(),
        "identity": "E[q'(z) + (z-mu)/sigma^2 * (R(z)-q(z))] = d E[R(z)] / d mu",
        "assumptions": [
            "Fixed history and Gaussian mean parameter; sigma is fixed.",
            "q is differentiable, integrable, and has vanishing Gaussian boundary terms.",
            "q has no separate mu dependence here; its fitted parameters are held fixed for the actor gradient.",
            "The score residual is stop-gradient; differentiating it through q changes the estimator.",
            "The action in the score log-probability is recorded/detached; a reparameterized action there cancels the mean score gradient.",
            "Critic parameters are held fixed, while the pathwise branch preserves its derivative with respect to the current action.",
            "The identity holds in expectation over current Gaussian actions, not for every individual action.",
            "A learned V baseline is neither constructed nor required.",
        ],
        "limits": [
            "Three hand-prescribed scalar functions are not fitted critics or evidence of actual RL performance.",
            "Only one stochastic node at a fixed history; actor parameter gradients also need the chain rule.",
            "An autoregressive sequence needs all relevant stochastic-node scores, terminal reward, and consistent state/action bookkeeping.",
            "Data-dependent length normalization or masking can change the desired objective; this proxy does not validate the current RL reducer.",
            "Unbiasedness does not ensure variance reduction: an inaccurate critic can make the hybrid noisier than pure score.",
            "Pure pathwise differentiation of the discontinuous reward is zero almost everywhere and misses the decoder-boundary term.",
            "No gate criterion or historical gate decision is modified by this analysis.",
        ],
    }


def render(result):
    lines = ["# Critic gradient estimators on a discontinuous scalar reward", "",
             "This is a deterministic mathematical proxy, with no model execution, training, sampled rollouts, or learned V baseline. It does not establish a usable critic for the actual language model.", "",
             "At a fixed history, z is Gaussian with mean 0 and standard deviation 1. Reward is 1 when z > 0. Its expected reward has mean-gradient 1/sqrt(2*pi), even though the sampled hard reward has derivative zero almost everywhere.", "",
             "A smooth critic supplies a surrogate derivative. Its sign and size can be wrong. A score-residual correction restores the Gaussian mean-gradient in expectation:", "",
             "hybrid = q'(z) + (z-mu)/sigma^2 * stop_gradient(R(z)-q(z)).", "",
             "An actor surrogate maximized for a fixed recorded action z0 and noise eps is q(mu+sigma*eps) + log_pi_mu(z0) * stop_gradient(R(z0)-q(z0)). Keep z0 detached in log_pi, the entire residual detached, and critic parameters fixed while retaining its action derivative.", "",
             "Gaussian integration by parts makes E[q'] equal E[score*q], so the critic-dependent expectation cancels. This does not make a single action estimate correct or guarantee lower variance.", "",
             f"True gradient: {result['true_mean_gradient']:.10f}. Pure score mean: {result['pure_score']['mean']:.10f}; variance: {result['pure_score']['variance']:.10f}.", "",
             "| Prescribed critic | Pathwise mean | Pathwise bias | Hybrid mean | Hybrid variance | Variance / pure score |",
             "|---|---:|---:|---:|---:|---:|"]
    for name, proxy in result["proxies"].items():
        p, h = proxy["pathwise_only"], proxy["hybrid"]
        lines.append(f"| {name} | {p['mean']:.8f} | {p['bias']:+.8f} | {h['mean']:.8f} | {h['variance']:.8f} | {proxy['hybrid_variance_over_pure_score']:.3f} |")
    lines += ["", "The decreasing critic gives a negative pure-pathwise mean despite a positive true reward gradient. The hybrid corrects the mean, while its variance can be worse than pure score. The constant critic is prescribed algebra, not a trained state-value baseline.", "",
              "Integration uses Gauss-Legendre quadrature split at the threshold, truncated at ten standard deviations without renormalizing. The omitted probability mass is below " + f"{result['integration']['omitted_probability_mass_bound']:.3g}.", "",
              "## Applicability limits", ""]
    lines += [f"- {value}" for value in result["limits"]]
    lines += ["", "## Implementation conditions", ""]
    lines += [f"- {value}" for value in result["assumptions"]]
    counterexample = result["trajectory_length_counterexample"]
    lines += ["", "## Random trajectory-length normalization changes the objective", "",
              "A separate exact enumeration uses a uniform three-action categorical policy. Its actions choose deterministic trajectories with terminal rewards [0,1,1] and lengths [1,2,10]; later nodes have zero score. Enumerating all nine groups of two gives:", "",
              "- True expected terminal-reward logit gradient: " + str(counterexample["true_expected_terminal_reward_gradient"]),
              "- Own-group-centered estimator averaged over fixed trajectory rows: " + str(counterexample["group_centered_fixed_trajectory_mean"]),
              "- The same estimator divided by realized total valid actions: " + str(counterexample["group_centered_random_valid_action_mean"]), "",
              "Own-group centering contributes the known constant factor (G-1)/G = 1/2 when rollouts are conditionally independent. The random action denominator instead gives different updates to the equally rewarded short and long choices. Its gradient is not parallel to the reward gradient and also differs from the gradient of expected reward divided by each trajectory's length. Use fixed-row averaging of per-trajectory sums for terminal-reward score contributions; per-action normalization remains appropriate for separately defined KL telemetry and supervised token CE. This enumerated bug does not establish how much it affected any completed run."]
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    result = analyze()
    result["source_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "analysis.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    (args.output / "report.md").write_text(render(result))
    print(args.output / "report.md")


if __name__ == "__main__":
    main()
