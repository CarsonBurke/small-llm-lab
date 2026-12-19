# Attention credit sim

A small test bed for credit ratcheting in softmax attention ("Stuck in a
Loop", hyperstition.cc, 2026-09-09) and for candidate fixes. One run is a
one-layer attention reader with a nonlinear readout, about 60k trainable
parameters, and takes about a minute on one CPU thread. The generator knows every
target's Bayes-optimal distribution, so loss is reported as excess over the
optimum and soft and hard gradients can be compared exactly.

Sweeps go through `mlq` like every other local job, one at a time. With
`--device cuda` a sweep runs its grid points one after another in one process
on the GPU; with `--device cpu` (the default) it hides the GPU and uses a pool
of `--workers` single-threaded processes. Each process peaks near 1 GiB, so
keep the pool small and never run several pools at once: concurrent CPU pools
once pushed the machine to load 95 and 31 GiB of swap. `run()` on cpu raises
if CUDA was initialised, so a CPU run never opens a context on the shared card
outside `mlq`.

## What it reproduces

The score gradient of key j is `a_j (g_j - gbar) = -a_j A_j`: attention times
advantage, so a useful key that starts buried gets little update. Under Adam a
small but consistent gradient still moves its own parameters at full rate, so
the ratchet needs competition for shared parameters. With trainable one-hot
embeddings every cue has its own Adam-normalised rows and retrieval is solved
in about 200 steps at any context length (`calib_v1`). The faithful regime
uses frozen, superposed random embeddings (`train_embeddings false`), so all
learning happens in shared projections, as in a layer that reads a residual
stream. There:

* retrieval stalls in a way that grows with distractors and cues, while an
  attention-supervised control (`oracle_attn`) finds the same solution in
  200-300 steps, so the stall is search, not capacity (`calib_v2`);
* `local_shortcut` gives a positional read that answers half the retrieval
  queries and is found first;
* `decoys` add, per binding, a key whose previous token is a sibling of the
  cue (cosine `sibling_similarity`) and whose value matches the answer with
  probability `decoy_match`: a similar-looking, correlated, never-better key.
  A rule that trusts single-token advantages should keep reading it.
* label noise (`label_noise`) and Zipf-distributed content make per-token
  advantages of distractor keys noisy, which is what NATQ amplified.

Task types: `retrieve` (cue -> value, one buried key), `local` (last token,
found by position), `average` (target drawn from several marked values; the
right read is a calibrated spread).

## Credit rules (`credit.py`)

| preset | update |
|---|---|
| `vanilla` | exact gradient |
| `rownorm` | exact gradient, unit norm per row (control for row reweighting) |
| `uniform_natural` | score-space natural gradient, every key at full strength |
| `natq` / `natq_linear` | the article's query-side Fisher preconditioner, with and without per-token norm restore |
| `posterior` | `a - r(y)`, `r = softmax(log a + beta A)`: CE against a posterior over keys (biased at a calibrated optimum) |
| `posterior_gauss` | numerator variance correction (still biased after normalisation) |
| `posterior_cal` | `E_{y'~p}[r(y')] - r(y)`: CE's own form with the one-hot replaced by a key posterior; exactly zero-mean when the model is calibrated |
| `posterior_cal_s1` | the same with one sampled label (one extra backward in a deep model) |
| `marg` / `marg_scores` | exact counterfactual mixture likelihood `-log sum_j a_j p(y | read j)`; `_scores` trains only the scores with it |
| `marg_scores_k32` | the same on the 8 most attended keys plus 24 importance-sampled others |
| `oracle_attn` | supervised retrieval attention on head 0 (feasibility control) |
| `posterior_probe{1,3,10}` | `posterior_cal` at tau 0.5 with `kappa * sigma_j` added to the prior, sigma_j the sd of key j's advantage under the predictive (negative result) |
| `posterior_cal_half_ret` | the rule on retrieval queries only (vanilla elsewhere): does its damage cross tasks? |
| `mix_post` / `mix_prior` | a separate scout (`mixture.py`) trained on the exact hard-attention likelihood `-log sum_z pi(z) L(y|z)`; head 0 distilled toward its posterior or its label-free prior |
| `mix_post_locked` / `mix_prior_locked` | the same, with the scout's prior locked as attention is |
| `posterior_cal_half_orth` | the rule's departure from the exact gradient projected per row off the centred scores: exploration cannot change a head's temperature |
| `posterior_cal_half_guard` | the departure stepped separately (own Adam moments), orthogonal per head block to the exact gradient's momentum (`guard.py`): loss-neutral to first order |
| `posterior_cal_half_orth_guard` | both (best: lock accuracy 0.82, see NOTES 2026-11-13) |
| `evaluator` / `evaluator_mix` / `evaluator_orth` | values and readout also fitted to single reads of x-only candidates, weighted evenly; `_mix` adds the restricted mixture on the scores (negative result) |

## Routed sparse attention (`sparse.py`)

Rules named `sparse_*` restrict each query to the window (the last position)
plus `top_k` of `n_clusters` k-means clusters of each head's keys, with the
exact gradient inside the read. The router decides which clusters are read:

| preset | router | training read |
|---|---|---|
| `sparse_lsa` | attention's own `q . centroid` (Native-LSA, stop-grad) | greedy top-k |
| `sparse_oracle` | answer clusters forced in, also at eval (bound; uses the answer) | same |
| `sparse_exact` | attention's exact cluster log-mass from every key (bound; dense compute) | greedy |
| `sparse_learn` | own projections `W_rq`, `W_rk`; listwise CE to attention's read mass | greedy |
| `*_slot` / `*_gumbel` | as above | top k-1 + one sampled slot / Gumbel-top-k |
| `*_hindsight` | as above | last slot from the label's posterior over clusters |
| `*_oracle_train` | as above; eval reads the router's top k | answer clusters forced in (bound) |
| `sparse_cf*`, `*_utility_*` | counterfactual-utility router (shared or own params) | greedy / slot |
| `*_regret` | regret-adaptive budget at matched mean budget | |
| `sparse_learn_post{,_raw,_half}` | own projections; target the chunk posterior over every cluster from exact chunk-read likelihoods | greedy |
| `sparse_{lsa,oracle}_chunk{,_raw,_half}` | as named, plus chunk credit on attention's cluster masses inside the read | greedy |

Chunk posteriors (`sparse.py`, "Chunk posteriors"): ``L_c(y)`` is the exact
likelihood of the label when a head reads chunk c alone (the router's target
also reads the window), and ``rho = softmax(tau log prior + log L)``. The
suffix `_raw` is the uncalibrated mixture gradient at tau 1, the bare name is
calibrated at tau 1, and `_half` is calibrated at tau 0.5. Sweep keys `credit`
and `credit_beta` give a sparse arm a dense credit rule inside its read
(vanilla or a posterior rule, masked to the read keys).

Findings (`lsa_explore_v1`, `lsa_lock_v1`, 10 seeds paired; NOTES.md
2026-11-12): the gap between LSA and the oracle is a training-time search
problem. Forcing the answer cluster into the read during training only, then
routing with LSA's own logits at evaluation, recovers almost all of the
oracle's gain, and evaluation then selects the answer cluster 99% of the time.
No label-free router reaches that. A router fitted to attention can rank
clusters no better than attention does, and even the exact bound only matches
dense attention. Exploration costs reads and finds nothing, because routing
before attention learns is already near random. Hindsight sampling does not
find the answer cluster and spreads attention (it leaks the label). The
learned router beats LSA's logits by 0.02 nats once attention is trained. A
lock on the always-read last position is a ratchet inside the read: no router
moves it, including the oracle.

Chunk posteriors (`lsa_chunk_v1`, `lsa_chunk_lock_v1`): the exact chunk
likelihood does not single out the answer's cluster across all clusters (its
rank stays at 0.41-0.53), so a router trained on it ends worse than LSA. Under
the lock, credit inside the read is what works. `posterior_cal_half` at beta 3
masked to the read improves retrieval by 0.36 against LSA (9/10 seeds), and
by 0.72 with oracle routing (10/10). Chunk-level credit does less: 0.12 with
LSA, 0.54 with the oracle at tau 0.5. From scratch nothing beats LSA.

Mixture scout (`mix_lock_v1`, `mix_v1`): under the lock, a scout whose own
prior was locked too improves retrieval by 0.44 against vanilla, beating
`posterior_cal_half` (0.27). It is still rising at 1500 steps. An unlocked
scout reaches 0.85 accuracy against the oracle's 0.91. The label-free prior
target matches the posterior target. From scratch the scout gets about half
the oracle's gain at fv0. Its cost to the average task (+0.03) is no more
than the oracle's. The posterior rule's average-task cost survives gating the
rule to retrieval queries, so that cost crosses tasks through the shared
weights. Details: NOTES 2026-11-12, follow-up 2.

Separating the channels inside the update (`channel_lock_v1`, `channel_v1`):
the posterior rule's damage is a temperature bias. Projecting its departure
off each row's scores and stepping it orthogonal to the exact momentum
(`posterior_cal_half_orth_guard`) gives lock accuracy 0.82, against 0.61 for
the plain rule and 0.67 for the locked scout, with no second network. From
scratch it is neutral on retrieval at fv64 and costs the average task
+0.05 to +0.07, flattening it. Training the shared evaluator on single reads
hurts every task. Details: NOTES 2026-11-13.

## Usage

```bash
mlq submit --name NAME --max-parallel-runs 1 --cwd "$PWD" --time-limit 2h -- \
  .venv/bin/python -m sims.attention_credit.sweep --name NAME --device cuda \
  --grid '{"rule": ["vanilla", "posterior_cal_s1"], "seed": [0, 1, 2]}' \
  --set '{"train_embeddings": false, "n_cues": 64, "context_len": 512, "decoys": true, "steps": 1500}'
.venv/bin/python -m sims.attention_credit.analyze logs/attention_credit/NAME --curves retrieve
```

Runs are immutable; a sweep skips finished runs of the same config and refuses
finished runs of a different one. Tests: `tests/test_attention_credit_sim.py`.

## Limits

One layer, so nothing upstream can move key representations. Noise keys are
i.i.d. apart from decoys. The first-order advantage extrapolates to moving a
head's whole mass, so beta's effective temperature drifts as the readout
sharpens. Results here are evidence about mechanisms, not about a 124M model;
a rule that wins here still needs a matched LM run.
