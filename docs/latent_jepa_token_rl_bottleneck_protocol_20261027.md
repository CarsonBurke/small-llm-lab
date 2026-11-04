# Token RL bottleneck: why score RL degrades the stronger token parent (2026-10-27)

User-authorized investigation (cagents ae9de3e4, e8808c15). The goal is a stable token RL recipe
that is a fair reference for the latent arm, not a crippled one, and an honest latent-vs-token
comparison. The failed token recipe (MLQ15191, culled at iteration 1000) and its run directory
stay as they are.

## Facts from saved artifacts (checked, no model run)

Both arms come from the same corpus (`latent_tokens_mathmix_v1`, manifest 05833c16…) and the
same pretraining budget: 90k steps, batch 256, NorMuon/AdamW. They are different models:
- token LM: 6 layers × 128, 2048 vocab;
- latent: 2-layer encoder (window 3) plus a 4-layer predictor, 64-d latents, frozen prototype
  decoder, zero thought slots.

The one-pass RL runs share the plan (768,000 prompts, seed 0), 64 prompts × 8 samples per
iteration, a per-action KL target of 0.02 and one actor epoch.

| | token score t=0.5 (MLQ15191) | latent score s=0.05 (MLQ15184) |
|---|---|---|
| parent, 4,608-prompt dev panel | 38.69% (greedy) | 20.99% (mean latent) |
| dev panel at iteration 1000 | 25.89% (culled) | 22.29% |
| dev panel at 12,000 | — | 26.13% |
| mean per-action KL, iterations 1-1000 | 0.0171 | 0.0202 |
| evaluated-policy flip rate per iteration (argmax changes at rollout states) | 0.0172 | 0.00165 |
| actor learning rate | about 1.4e-4 | about 1e-5 |
| train reward, iteration 10 → 1000 | 0.39 → about 0.25 (its own t=0.5 objective) | 0.21 → 0.22 |
| mixed groups at the start | 0.31 | 0.18 |
| wall seconds per iteration | 0.060 | 0.044 |

Earlier with-replacement runs, 4 actor epochs per batch, KL 0.02 (non-onepass, historical):
- token score: 40.45 → 34.20% greedy at 1000;
- token SFT on gold answers: 40.45 → 40.80%, with dips to 35.6%.

Readings (checked):
- Numerically equal KL is not an equal step in the evaluated policy. The token arm changes about
  10× more greedy decisions per iteration.
- The token arm falls on its own sampling objective (t=0.5 train reward), so a mismatch
  between training temperature and greedy evaluation cannot be the whole cause.
- The token parent is far stronger. At matched updates the token arm still scores higher in
  absolute terms (25.89% vs 22.29% at 1000), and the intact token parent (38.69%) beats the
  final latent (26.13%). Absolute accuracies compare models, not RL methods.

## Hypotheses

- **H1, step response.** At the parent, a step of KL 0.02 along the score update lowers the
  expected reward. Two variants:
  - **H1n (noise):** the noise in the update is the cause; a cleaner direction at the same KL
    helps.
  - **H1c (curvature):** the step is too large even along the exact gradient.
- **H2, objective mismatch.** Raising the t=0.5 expected reward does not raise greedy accuracy.
- **H3, estimator defect.** The update's expectation is not the gradient of the expected reward.

## Exact expected reward

Reward is exact match on the decoded answer string, so the expected reward of a prompt at
temperature t is the probability of the completions that decode to the gold string:
- `<answer>` is part of the prompt;
- the completion is the answer's ids, then `</answer>`.

Under the byte vocabulary that sequence is unique. Under the BPE vocabulary,
p_t(canonical gold ids + `</answer>`) is a lower bound, and the gap is measured against sampled
reward at the parent.

J_t(θ) = mean over prompts of p_t(gold | prompt) is then deterministic: no sampling noise. Its
gradient is the exact policy gradient. The group-mean score update's expectation is
−((G−1)/G)·∇J_t on the batch's prompts.

## Diagnostic: `postraining/latent_jepa/token_step_response.py` (frozen parent, nothing trained)

**Prompts.**
- Gradient batches: the plan's first K = 64 batches of 64 prompts, the prompts the one-pass runs
  saw first, drawn with the training's per-iteration seeds.
- Evaluation set: 4,096 prompts from the eligible train pool outside the 768,000-prompt plan
  (disjoint from the plan, dev and sealed). **Neither dev nor sealed is used.**

**Source-level estimator correctness (H3).** Per batch, the score gradient g_k is compared with
the exact −((G−1)/G)·∇J_t(P_k) on the same prompts. Reported:
- the cosine and projection ratio of their means over K;
- the exact noise variance tr Var(g − c∇J) and the exact one-batch SNR |c∇J|² / tr Var;
- the cosine predicted from that SNR, sqrt(K·snr / (1 + K·snr)), against the measured cosine.

**Directions.** All are normalized as an Adam step would be, d = mean(g over the pool) /
(sqrt(v) + 1e-8), with v the mean of g² over all K batches (one normalizer per temperature).
The pools are:
- 1 batch (Adam's first-step regime): 8 replicates;
- 4 batches: 8 replicates;
- 16 batches (about the noise level of Adam with β1 = 0.9, an effective 19 batches, i.e. the
  training's own update): 4 replicates;
- 64 batches: 1;
- the exact −∇J over the 64 batches' prompts (the infinite-batch limit): 1;
- the gold-answer SFT gradient over 16 batches: 1 reference.

**Step sizes.** Each direction is scaled to a per-action KL of 0.02 (the failed recipe),
0.005, 0.00125 and 0.0003125 (×1/4 steps). KL is measured as the trust region measures it: on
the rollout states of the pool's last batch, at the sampling temperature.

**Temperatures.** t = 0.5 (the failed recipe) and t = 1.0. The parent's sampled t=1 bench
accuracy (42.6%) exceeded its greedy accuracy (40.5%).

**Per step, on the evaluation set** (paired against the parent):
- ΔJ_0.5 and ΔJ_1.0;
- Δ greedy accuracy;
- the greedy flip rate on the parent's greedy states;
- the KL-batch flip rate.

Uncertainty:
- for replicated pools, the across-replicate mean and its SE (the direction's own noise
  dominates);
- for single directions, a prompt bootstrap.

**At the parent:** J_t against sampled reward at t on the evaluation set (4 samples per
prompt), giving the BPE canonical-tokenization gap.

## Predictions, written before the diagnostic runs

- **P0 (H3 false):** for the summed score gradients against the summed target −c∇J
  (c = (G−1)/G):
  - the projection ratio has a batch-bootstrap CI95 that contains 1 and excludes 0;
  - the measured cosine is within 0.1 of the cosine the exact SNR predicts.

  A failure stops the token RL work until the estimator is fixed. Under BPE, a canonical gap of
  more than 2% of J is reported as a qualification of this check.
- **P1 (H1):** at t = 0.5 and KL 0.02, the 16-batch directions have mean ΔJ_0.5 < 0. The size
  should be comparable to the training's early slope, about −0.003 per iteration.
- **P2:** at t = 0.5, ΔJ along the 16-batch directions rises as KL falls, and is positive at the
  two smallest KLs.
- **P3 (H1n vs H1c):** at KL 0.02, ΔJ rises with pool size, and the exact direction is positive
  (H1n). If the exact direction is also negative at 0.02, the step is too large even noise-free
  (H1c).
- **P4 (H2):** for the 64-batch and exact directions, Δ greedy has the sign of ΔJ_t at small KL.

## Decision rules for the token training run, fixed now

- **Stop, if P0 fails:** no token RL run; the estimator gets fixed first.
- **Step size:** κ* is the grid KL that maximizes the mean ΔJ_t of the 16-batch directions
  (the training's own noise level) at the run's temperature. Its mean − 2 SE must be > 0. If no
  grid KL qualifies but the exact direction is positive at some KL, the bottleneck is update
  noise at this batch size, and a larger-batch recipe is designed in an amendment, not guessed
  here.
- **Temperature:** t = 0.5 is kept (single factor against the failed recipe) unless, at each
  temperature's κ*, the 16-batch directions at t = 1.0 give a larger Δ greedy than at t = 0.5 by
  more than 2 SE combined.
- **The run:** token score, one-pass plan, 12,000 iterations, the chosen κ* and t, otherwise the
  failed recipe's settings and cull rule. Bench every 500 iterations, saving per-prompt dev
  outcomes.
- **Endpoint:** the paired dev-panel change from the intact token parent (iteration 0
  outcomes), with module-stratified CI95.
- **Also reported:** the matched decoded step (flip rate per iteration) against the latent arm's
  0.00165.

**Latent vs token comparison.** Each arm's paired change from its own parent on the same 4,608
dev prompts, plus:
- the fraction of the parent's wrong prompts fixed and of its right prompts broken (headroom);
- exposure (prompts, rollouts, accepted updates);
- wall time per iteration;
- the decoded step rate.

Absolute accuracies are reported as model quality, not as an RL-method comparison. The sealed
split is not used for any selection; it is reported once per final run, descriptively, and is no
longer pristine for the arms already compared on it.

**Transcripts.** Matched dev prompts are rendered from the saved per-prompt outcomes (no model
runs). Each row shows the gold answer and the decoded answers of the token parent, the failed
recipe at 1000, the new token run's final, the latent parent and the latent finals.
