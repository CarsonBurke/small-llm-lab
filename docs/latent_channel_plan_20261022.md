# Token-anchored continuous latent channel: plan and pre-registration (2026-10-22)

Status: plan, revised after a red-team pass (same day). No GPU work has run
under it. No SFT stage: the channel has to be learnable by RL from the
drills' base (the user's call, 2026-10-22).

## Goal

The model emits a continuous latent at every step and consumes it at the
next. That is a recurrence in depth: the top-of-network state reaches the
bottom of the next step at far more than a token's ~16 bits.

The latent is trained by RL, with:
- no BPTT through generated history;
- no gradient from a later step's loss into the trunk that produced the
  latent;
- no reader-free proxy objective.

Payoffs to look for, in order:
1. accuracy above a matched token-only control;
2. the policy depends on the channel (zeroing or shuffling it at
   evaluation costs accuracy);
3. later, reasoning per step: matched accuracy with fewer tokens.

## What the record says

**The old `latent` mode (72 runs, metrics audit 2026-10-22).**
- Bench with forced thoughts minus bench without was negative in every
  run: -0.19 to -0.22 in the identity line. The best single eval was
  +0.028, inside 1 SE.
- The think gate collapsed 5-30x unless an entropy bonus held it up, and
  when one did, reward fell to about 0.
- sigma stayed at its init in every run (std 0.0498 or 0.135), as far as
  the audit read.
- Belief-line thoughts were mostly noise (mean/noise about 0.1).
- *Inference:* the thought replaced the token, so at step 0 it was a
  harmful, off-distribution input.

**The hidden carry.**
- Through its combiner alone (the token path) it was decisively live on
  memorised GSM8K: +0.110 from carry content, CI [+0.091, +0.132] (job
  1072, NOTES 2026-08-02).
- At step 23,648 on the k3 line it was a null (+0.0036, p 0.15).
- Its content was the detached belief; nothing credited what went into h.

**The memory carry.**
- It leads cot early: 0.676 vs 0.620 at step 20.
- Its fresh-rate drill's mean bench over steps 200-300 is 0.7967.

**Reader-free judges of a carry all lost.** NextLat, synthetic credit, TD
value and the bag readout (NOTES 2026-09-16). So there is no
future-prediction or successor objective here.

**Continuous write credit.**
- DPG through a head integrated the head's persistent bias.
- Q-Prop was unbiased but inert, with a mix weight of at most 3.5e-4.
- iid write noise at read share 2-9% gave:
  - rho2_lower 1.2e-4 +/- 1.9e-4 at sigma 0.3, a null;
  - 2.55e-3 +/- 0.52e-3 at sigma 1, at a frozen cost of 1.77 points;
  - most of that cost is absorbed in training: the drill's train-reward
    gap was 0.001-0.003 (job 14554, NOTES 2026-10-21/22).
- The token path's variance on the writer was 1e4-1e7 times lower than
  the noise path's.

**Lessons for the design.**
- Heads should learn through the next step's read, the path with signal.
- The likelihood ratio is kept only where nothing else reaches: the
  trunk's content of h_t.
- Exploration noise must be iid per step (see Rejected).

## Design: `--reasoning-mode channel`

### Interface

At each generated step t, with h_t the post-final-norm belief that sampled
a_t:

- the token a_t ~ pi(. | h_t) is unchanged, along with the termination
  and the `<think>`/`<answer>` contract;
- z_t = W_mu rms(h_t) + sigma * eps_t, with eps_t ~ N(0, I_k), k = 64,
  iid per step, and counter-keyed on (trajectory seed, unpadded index of
  the producing slot) under its own hash domain;
- the next input is e(a_t) + R z_t.

### Initialization

- **W_mu = 0.** z starts as pure exploration noise.
- **R** has as its columns the top-k principal directions of the
  post-`norm1` token inputs, each scaled to its per-token standard
  deviation. A unit normal through R then moves the input as much as real
  token differences do, in the directions with the most token variation.
  - A random-orthonormal R at matched norm is the control cell in G1.
  - Whether PCA directions are "on-manifold" is a hypothesis, not a fact.
- **R is nonzero.** With a zero R the latent has no effect, so its heads
  get no signal (the carry's chicken-and-egg).
- **log sigma** is per coordinate and state-independent, in units of that
  spread.

At sigma = 0 with W_mu = 0, the mode is bitwise cot (CPU test). The
bench evaluates at z = mu, which is cot at init whatever sigma is, so the
cost of exploration is measured with sampled z (G1).

### Record and replay

The record is the carry's: the belief that produced each token, stored at
the token's slot, plus one noise seed and one scale per trajectory. The
memory writer's seed and scale fields are reused, and in this mode they
key the latent's noise.

- Replay recomputes z = mu(h_rec) + sigma * eps(seed, slot).
- At behavior age 0 this is bitwise the decode's z (fp32, same parameters).
  MAC already requires age 0: prompts per rollout equal prompts per
  minibatch, one epoch.
- The recorded belief is a constant, so nothing differentiates through the
  generated history.

### Credit

Three paths, each with its own target:

**Heads (W_mu, sigma) and reader R: the reparameterized read.**
- z is recomputed in replay from the constant record, so the token
  objective's loss at later slots backpropagates through R z into R,
  W_mu and log sigma.
- This is the contract the memory's writer projections and the carry's
  combiner already train under: reads backpropagate through earlier
  writes, and the stored beliefs stay constant.
- sigma therefore has a pathwise gradient. It is policy-owned, not
  frozen, and stepped by Adam-atan2.

**The trunk's content of h_t: the latent's likelihood ratio.**
- The only credit for what the trunk puts into h_t for later steps.
- Coefficient: the token's own sampled-baseline coefficient G - c(s_t),
  where c(s_t) is the critic's value. It depends on z_{<t}, not on z_t,
  so it is a valid baseline for an iid draw.
- Per-action weight: the token's emit denominator.
- Gradient: -(G - c) * J_mu(h_t)^T (eps_t / sigma) into the replayed
  belief at the producing slot, added to the token term's belief gradient
  before the one trunk backward (`latent_channel.score_surrogate`). No
  ratio: sampled-baseline has none.
- It estimates a gradient no other path estimates, so nothing is counted
  twice.
- Its expected share of the trunk gradient is zero at init, because
  J_mu = 0 while W_mu = 0. It grows with W_mu.
- Flag `--channel-trunk-credit {score,none}`. `none` is the ablation arm.

**Critic.**
- It reads z (recomputed through the actor's channel under no_grad)
  through its own reader R_c, **zero-initialized**. The v7 twin study
  critic's warm start therefore stays exact, as it does for memory.
- Under sampled-baseline the critic is only c(s_t).

### Optimizer

- W_mu and R are in the fresh groups at `--fresh-learning-rate 3e-3`, as
  in the memory drill (Muon for matrices). Fresh modules at the trunk's
  2e-5 never trained (NOTES 2026-10-21).
- log sigma uses Adam-atan2 at 3e-4, the write actor's sigma rate.
- R_c is in the critic's fresh parameters.

### Telemetry (`channel/`)

- input_share = rms(R z) / rms(e(a)); mu_rms; sigma q10/q50/q90; and
  mean_noise_ratio = rms(R mu) / rms(R sigma eps).
- The belief-level norms of the latent term's gradient and the token
  term's, and their ratio, at every shard.
- |m-hat|/sqrt(v-hat) for W_mu and R (Adam groups; for Muon read
  displacement).

## Gates and pre-registered predictions

### G0, CPU

1. sigma = 0 and W_mu = 0 is bitwise cot, in decode and in replay.
2. The decode's z equals replay's z bitwise, eager and arena, under
   padding and packing.
3. The noise lanes are stable, separate from the token and write domains,
   and -scale is antithetic.
4. The score surrogate's belief gradient equals autograd of
   -(G - c) log N(z | mu(h), sigma) at age 0, with no gradient into the
   heads.
5. The heads get the pathwise gradient, and the trunk gets none through
   the record.
6. The critic's R_c is zero and it reads z. The warm start is exact.
7. Schemas are checkpointed and a resume refuses a changed contract.

### G1, frozen exploration sweep (GPU)

The write-noise sweep's machinery (`perturbation_sweep.run_write_noise_sweep`):
- shared-per-prompt noise at +/-s;
- independent tokens;
- the drill's training distribution;
- the drill's base and v7 critic;
- the frozen channel at init.

Grid: PCA reader at s in {0.25, 0.5, 1.0}; random-orthonormal reader at
s = 0.5. The sweep reports:
- the cost: the even response (G+ + G-)/2 - G0, which is the frozen
  exploration cost;
- rho2_lower and rho2_upper;
- the flip rate.

**Decision.** The training sigma_0 is the largest s whose frozen cost is
at most 2 points. The write-noise record says training absorbs most of
the frozen cost, and the latent learns its own sigma. G1 does not decide
whether to run G3. The heads learn through the read whatever rho2 is, and
rho2 tells whether the trunk's likelihood ratio can matter.

**Predictions:**
1. The cost rises with s and stays under 2 points at s 0.5.
2. rho2_lower at s 0.5 is above the trained-memory sweep's 2.55e-3 at
   sigma 1. Inferred: the latent is a primary input, not a 2-9% read.
3. The PCA reader costs less than the random reader at matched rho2.

### G3, RL drill

Two arms run under the Q-Prop drill's argv, with
`--reasoning-mode {channel, cot}` and the channel flags:
- the same base, data, v7 twin study critic, seed 1337, `--fresh-learning-rate 3e-3`,
  four 75-minute sessions, priority 11;
- the cot arm is the matched control. The only cot drill, 14165, used the
  retired v4 critic.

The memory fresh-rate reference (0.7967) is the bar for "beats the
memory".

**Primary measure:** mean bench (512 x 16) over steps 200-300.
- Channel vs cot: a win is above +0.010 (the drill-to-drill null band),
  a loss is below -0.010, anything else is null.
- Channel vs memory, the same rule.

**Predictions:**
1. Step-0 bench is identical across arms, 0.5958 (eval z = mu = 0).
2. Channel beats cot by more than 0.010.
3. mean_noise_ratio rises above 1 by step 150. The channel carries
   content, not only noise.
4. sigma falls by step 300, to about 0.5 sigma_0 (pathwise; noise costs
   reward).
5. input_share at z = mu is at least 0.1 by step 300.
6. The latent term's belief-gradient norm stays at most 3x the token
   term's. Above that, the zero-mean term dominates the trunk's direction
   under Muon (Optimizer Facts). The `none` arm then becomes the primary
   channel arm.
7. Step time is within 1.15x of the cot arm's.

**Failure modes to read for:**
- **Noise regularisation passing for use.** Separated by the ablation
  below.
- **A learned steering vector.** Ablate with z = the mean of mu over the
  pool.
- **sigma collapses before mu learns.** Read as sigma below 0.2 sigma_0 by
  step 50.
- **R shrinks.** The reader decays toward zero.
- **"Strange token" entropy spikes** as the input share grows.

**After G3 (the final checkpoint, a separate eval job).** Run the bench
with z = mu, z = 0, z = shuffled across trajectories, and z = pool-mean
mu. "Use" is acc(mu) - acc(0) above 0.02, with acc(mu) - acc(pool-mean)
above 0.

**Attribution arm, only if channel beats cot.** `--channel-trunk-credit
none`, to separate the trunk's likelihood-ratio credit from the read-path
heads.

### Phase 2, conditional on use

Latent-only steps, which spend compute without a token.
- The input is e(<latent>) + R z_{t-1}, where <latent> is a registered
  token whose embedding is initialized as the mean embedding.
- A stop gate with its own likelihood ratio.
- It is designed after G3. A used channel is its prerequisite; the old
  mode's gate collapsed on an unused one.

### Deferred levers (from the red-team, not in v1)

- **Explore only at forking tokens.** sigma_t = sigma_0 * 1[H_t > tau],
  with the gate detached. That is about T/T_decision lower score variance,
  estimated 10-50x, but it needs a recorded gate bit so the decode and
  replay gate agree.
- **A guided exploration covariance**, from the previous pool's read-path
  sensitivity subspace. It is fixed before the draw, so it is unbiased.
- **A future-token control variate** on the latent's coefficient.
- **An alternative-token reader**, R_t = [e(v_j) - e(a_t)] over the
  step's top-k alternatives.

## Rejected after review

- **Trajectory-shared noise and naive gSDE.** Their per-step likelihood
  ratios are biased for a state-dependent mean. The correct
  shared-draw score trains only an offset, and the Gram-whitened gSDE
  blows up for correlated beliefs (K is singular for T > 512).
- **Antithetic pairs in training.** They bias the leave-one-out or group
  baseline, so they stay in the frozen sweep only.
- **Matching against 14165 or the memory drill alone.** That confounds
  removing the memory with adding the latent.

## Compute (inferred from the drills: 3.4 s steps, 6.8 s pools)

- G1: 4 cells x 2 pools x (base, null, +/-), about 1 GPU-hour.
- G3: 2 arms x 4 x 75 minutes, about 10 GPU-hours.
- The attribution arm: 5 GPU-hours, if run.

## Amendments before any data (2026-10-22)

After the red-team review. The full text is in NOTES.md, "Latent channel:
pre-registration".
- The trunk credit refuses any exploration scale other than +/-1.
- G1 also has a random-orthonormal reader cell (`--latent-reader-init
  random`).
- Exploration is read as sigma_i * |R column i| (`channel/explore_*`).
- The belief-gradient ratio is descriptive only.
- The `none` arm also changes the heads' estimator.
- The pool-mean evaluation control is replaced by `foreign_state`, which
  keeps z's marginal distribution. A `sampled_latent` bench measures the
  gap between training and evaluation.
