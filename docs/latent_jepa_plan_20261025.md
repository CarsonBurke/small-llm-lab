# Latent JEPA: plan after v9 (2026-10-25)

Not yet red-teamed. Numbers are final benches (step 30k) unless stated.

## Where we are

| run | teacher-forced partial units | free-run acc | partials 1/2/3 | mixed (s0.1 / t=1) | ms/step |
|---|---|---|---|---|---|
| v9 proto_flat_span_selffeed (latent) | 0.818 | 0.506 | 0.89 / 0.67 / 0.50 | 0.906 | 38.8 |
| v8 proto_flat_span (latent) | 0.811 | 0.242 | 0.80 / 0.48 / 0.24 | 0.609 | |
| token_l6_v5 (matched recipe) | 0.992 | 0.977 | 0.995 / 0.983 / 0.977 | 0.191 | 5.4 |

- The token model nearly solves the task, so it leaves little RL headroom (19% mixed
  groups). The task needs to be harder (more terms, sparser partials) before RL can
  separate the arms.
- The gap starts at the per-step prediction (teacher-forced units 0.82 vs 0.99), not only in
  compounding. Self-feed roughly halved the compounding (v8 -> v9).
- Probe and prototype decoders agree on v9 (0.506 vs 0.505).
- The latent stream is a soft token stream: reencode relative MSE 0.014, silent
  running-sum probe 0.21 against 0.17 from token identity alone.
- Every latent slot is pinned to a written token, so in pretraining the latent model has
  the token model's compute and a weaker loss. It can at best tie. Beating the token
  model needs latent capacity the token model lacks (thinking slots) and a reason to use
  it (RL, or a task that requires carried state).

## Results since the plan

- **The token bottleneck beats the free latent.** Re-bench of the final checkpoints
  (jobs 14916, 14917). Free run feeding each emitted latent back, against feeding
  encode(decoded token):

  | run | free latent | bottleneck | proto free | proto bottleneck |
  |---|---|---|---|---|
  | v9 | 0.506 | 0.586 | 0.505 | 0.571 |
  | v8 | 0.242 | 0.521 | 0.243 | 0.510 |

  Snapping every step to a token helps both, by 0.08 on v9 and 0.28 on v8. Fed back
  directly, the continuous latent carries off-manifold error, and the encoder's
  re-encoding removes it. Self-feed (v9) shrank the gap but did not close it. So no
  latent advantage is measurable yet: on this task the extra information a continuous
  latent could carry is outweighed by its drift. The gap (free - bottleneck) is the
  metric that RL and later pretraining changes have to turn positive.
- v10 (the v9 recipe with a 60k cosine) lagged v9 at every matched step. It was
  cancelled externally at 26k, so its endpoint is unknown.
- The noisy-anchor arm was dropped by the user's decision: no noise in pretraining.
  Noise belongs only in RL latent sampling.
- Step time (job 14912, 256 x 103 batch): v9 34.7 ms.
  - Deterministic algorithms: 13.5 ms of it (21.2 ms without).
  - The rest, by ablation (not additive): span DISReg 8.7 ms, SIGReg 1024 -> 64
    projections 7.0 ms, self-feed 4.5 ms.
  - The encoder's last block now computes only the last query of each 3-token window.
    This is exact; the gradients differ by about 1e-9 from reduction order.
  - Kernel-level attribution of the deterministic cost: job 14919.
- Real data path (byte vocab 264, packed segments, DeepMind episodes, thinking-slot
  inputs without targets): implemented and tested on CPU. The corpus
  `latent_bytes_mathmix_v1` is being rebuilt after review:
  - global cross-source content dedupe
  - full-question containment for decontamination

## Pretraining

1. **v9 recipe at 60k** (about 39 min). v9 was still climbing steeply (0.10 at 20k,
   0.29 at 25k, 0.51 at 30k), and the token runs show late transitions. Single change.
2. **Close the per-step gap.** Hypothesis: MSE prices the units digit far less than CE.
   Candidates, one change each on the 60k recipe:
   - a. Noisy anchor: prototype CE on e + s*eps (s = 0.4). The margin must exceed s in
     latent units, so the anchor stays unsaturated and keeps shaping the encoder.
   - b. Predictive prototype likelihood: -log p(token_{t+1} | mu_t) under the prototype
     logits, added to the MSE. This is the token model's signal routed through the latent.
     It is the most direct fix but a discrete loss on the predictor. Needs the user's
     call.
   - Success: teacher-forced units >= 0.93 with valid >= 0.99 and no rise in reencode MSE.
3. **Self-feed depth.** 2-4 passes, or a rising fraction schedule. v8 -> v9 was the
   largest single gain. Watch the step time.
4. **Thinking slots (design needed).** k latent slots with no token target before each
   EQ, decoded to nothing, trained only through the one-step gradient from the next
   scored prediction (within the one-step TBPTT rule). Test on a sparser trace
   (write_every 6-12), where the token model must compute a long partial in one step.
   This is the experiment where latent can beat token in pretraining at all.

## RL

0. Make PrototypeDecoder the grader for prototype checkpoints: gate.py and rl.py build it
   from the checkpoint; decoder.py (stage 3) only applies to inverse-anchor runs.
1. Token-bottleneck control in bench and RL eval: free run with each emitted latent
   replaced by encode(decoded token) before feeding back. The gap between the two is the
   evidence that the latent carries more than tokens.
2. Pick the exploration scale from the frozen policy: the largest s with mixed groups
   >= 0.7 and valid >= 0.98 (v9: s0.1 0.906, s0.2 0.746).
3. Gate (stage 4) on the 60k checkpoint: hindsight critic, calibration, directional
   test on think roles. RL only if it passes.
4. RL: pathwise (critic) against score (group-relative REINFORCE), same prompts, groups,
   scale and iterations, credit region think.
5. Matched token RL control: group-relative policy gradient on token_l6_v5 with the same
   prompts, group size and sample budget. Not implemented yet.
6. Run the RL comparison on a task version where neither arm saturates. Pretrain both
   arms on the same harder SumTask (e.g. 16-20 terms, write_every 6+). The token arm
   at 0.977 has nothing left to learn on the current task.
7. Success: held-out free-run accuracy over the starting checkpoint, pathwise > score,
   latent RL >= token RL, and the bottleneck gap growing during RL.

## Housekeeping

- Codex geometry study (session 830cbaa9): imposed target geometries plus seed replicates
  on an older recipe. Finished latent arms 0.000-0.074 free-run accuracy, token arms
  0.576 and 0.915. Ten jobs still queued. Recommend cancelling.

## RL on DeepMind episodes (2026-10-26)

Code: `env.py` (SumEnv / TextEnv), `gate.py`, `rl.py`, `scan.py` rewritten generically;
frozen at `.worktrees/latent-jepa-frozen/rl_v1_20261026`. Tests: `tests/test_latent_jepa_rl.py`.

- Arms: latent {pathwise, score, sft}, token {score, sft}; same prompts and per-iteration
  noise seeds in every arm.
- Step size matched by true policy KL per action (target 0.02) through a trust region on
  the learning rate: a step past 2x target is undone; the first step of an iteration retries
  at lr * sqrt(target/KL); between iterations lr moves by sqrt(target/KL) in [1/2, 2].
  A KL penalty could not do it: at lr 1e-4 one Adam step of the latent arms reached
  KL 5-20 (job 15051), the penalty's gradient being zero at that step. With the trust
  region, KL stays at 0.012-0.040 in both latent arms (job 15053).
- Policy forwards in fp32 (TF32): in bf16 the KL at the target is mostly rounding.
- Pretraining to 90k (jobs 15047, 15048), dev bench: latent mean 0.168 -> 0.189
  (prototype grader), bottleneck 0.238; token greedy 0.351 -> 0.405.

Frozen-policy scans (256 train prompts + 256 dev, group 8, paired against the
deterministic setting, prompt bootstrap):

| checkpoint | s0 | s0.05 | s0.1 | s0.2 | bottleneck - s0 |
|---|---|---|---|---|---|
| latent 30k train acc | 0.215 | 0.210 | 0.194 | 0.164 | +0.047 [0.016, 0.082] |
| latent 90k train acc | 0.254 | 0.242 | 0.227 | 0.188 | +0.082 [0.043, 0.125] |

- Noise does not beat the mean latent. Accuracy falls with scale, on paired prompts; the
  earlier 0.277 vs 0.170 compared different panels.
- The signal comes from decoding noise: noise only in the decoded latent gives the full
  group variance, noise only in the fed-back latent a quarter to a half of it.
- Feeding back encode(decoded token) still beats feeding the latent back, by more at 90k.
- Choice rule (pre-fixed: max train signal with valid >= 0.95 and paired accuracy lower95
  > -0.05): latent 90k -> s0.05 (s0.1 valid 0.932).
- Token: no temperature passes (t0.5: -0.036 [-0.065, -0.009] vs greedy). **Amendment**:
  the accuracy clause compares a sampled categorical policy against its own argmax, which
  rejects every temperature. The token arm uses t0.5, the mildest exploring temperature
  (signal 0.053 vs latent s0.05's 0.037).

Queued on the 90k checkpoints (1000 iterations, 64 prompts x 8, sealed bench at the final
iteration only): gate s0.05 (15058); latent score, latent sft (15059, 15061); token score,
token sft at t0.5 (15060, 15062). The pathwise arm runs only if the gate passes.

### Completed results and one-pass continuation (2026-10-26)

Jobs15058–15062 completed. The critic gate failed and pathwise RL did not run.
The four actor runs used sampling with replacement and multiple updates per batch;
they are **non-onepass**, not one-pass baselines. Read-only paired analysis is in
canonical `postraining/runs/ljepa_completed_analysis_20261026/`; gate diagnosis is in
`postraining/runs/ljepa_gate_diagnosis_20261026/`. The old artifacts remain unchanged.

The user's next instruction is a single data pass and both frozen/unfrozen interfaces.
Implementation, registered subset/budget, ownership evidence and execution records:
[`latent_jepa_onepass_20261026.md`](latent_jepa_onepass_20261026.md).
CUDA correctness passed in jobs15065–15066. Four matched64k subset-pass arms are
submitted as15067–15070, each1000 updates, batch64, no replacement/replay/retries.
This is one pass over a declared subset, not an epoch over the2.1m eligible corpus.

### Analysis-only critic audit after the user's check-in

No further training, neural evaluation or MLQ workload was launched. See the
analysis-only critic redteam section in `latent_jepa_onepass_20261026.md` for the
independent findings, targeted source fixes, deterministic tests and ranked next
experiments. The registered gate still fails; its decision function is unchanged.
Saved-record reproduction is in canonical
`postraining/runs/ljepa_gate_specificity_redteam_20261026/`; scalar no-V estimator
and finite-trajectory counterexamples are in
`postraining/runs/ljepa_critic_estimator_proxies_20261026/`.

The one-pass comparison is finished. Its measured BF16 compiled-forward confound
remains explicit; the proposed identical-gradient-graph/optimizer-filter control
has not been trained or shown to improve anything.

### Authorized narrow frozen-critic diagnostic completed

MLQ15075 completed the predeclared fixed-checkpoint signed-intervention diagnostic
with zero optimizer updates. User conclusions are in canonical
`postraining/runs/ljepa_frozen_critic_signed_v3_20261026/conclusions.md`.
There is positive aggregate target-directed mean-shift signal at radius0.01,
including the named-wrong event, but little resolved gold rescue on independently
unreached prefixes and clear critic support errors on impossible histories.
No actor-learning result or new gate pass follows.

The original frozen analysis failed an extra scalar numerical guard; a separately
frozen, independently reviewed audit erratum computed the unchanged estimands
under the protocol's already declared displacement bound. **Preregistered audit
passed remains false.** Raw data, all source snapshots, original rejection and
original failed gate are preserved. See the handoff record for exact provenance,
numerical qualifications, remaining uncertainty and the next fixed-bank
estimator/Jacobian study, which has not been launched. No additional training or
SFT pass is authorized by this result.
