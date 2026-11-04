# Latent RL aligned with main's rollouts, noise and TensorBoard (2026-10-27)

Authorized by the user's correction (cagents ba1f5e92, pointers 353c1427). It
replaces the ad-hoc fork contract for every new latent RL run: 8 attempts per
prompt, a fixed per-coordinate Gaussian scale, and the fork's own TensorBoard
tags. The token-bottleneck diagnostic (`latent_jepa_token_rl_bottleneck_protocol_20261027.md`)
is paused, and its diagnostic is not queued.

## What the plan said, and where the conventions come from (checked)

- No latent-JEPA document specifies 16 attempts per prompt, VAPO reuse or
  state-dependent noise. The latent-JEPA plan and the one-pass protocols specify
  the fixed-scale, group-8 fork that ran. Those conventions are **main's**:
  - `postraining/vapo/config.py:200-204`: `--samples-per-prompt 16`, one
    fresh pool per update (`--ppo-epochs 1`).
  - `postraining/README.md:33-38`: the 16 attempts of a prompt share the
    exact-pass cursor, and a prompt is never redrawn within a pass.
  - `postraining/latent_rollout.py`: one Gaussian draw per THINK action, with
    no exploration noise added on top.
  - `postraining/latent_thought.py:1-40, 287-360`: main's own latent
    policy has a **fixed** std. `predict_log_sigma` is a constant
    thought_sigma / sqrt(d), so main has no state-dependent std on the latent
    THINK action.
  - The state-dependent noise in this lineage is the memory-write actor's
    sigma heads (`.worktrees/memory-write-actor-20261021/postraining/memory_carry.py:200-220, 280-400`;
    NOTES.md ~16040-16075):
    - sigma(h) = softplus(W unit_rms(h) / D + b), one per coordinate;
    - W zero, b = softplus^-1(sigma_init);
    - built without drawing from the global RNG;
    - trained by the return through the likelihood ratio, with no entropy target;
    - AdamW 3e-4;
    - the mean is used at evaluation.
- TensorBoard (`postraining/train_latent_vapo.py`):
  - raw `group/metric` scalars, with no custom layout, hparams or text;
  - the actor-step axis, with rollout tags at `step + pool_updates`;
  - sampled benchmarks (`bench/accuracy` is avg@k, plus maj@k and pass@k);
  - runs compared side by side on port 6106;
  - samples in `bench_answers.html` and `rollout_samples.html`.

## The aligned contract (`postraining/latent_jepa/rl.py`, `policy.py`)

| | old fork | aligned (main's source) |
|---|---|---|
| attempts per prompt | 8 | **16** (`--samples-per-prompt`) |
| prompt order | one-pass plan or with replacement | one-pass plan only (exact-pass cursor), 64 prompts x 16 per pool |
| updates per pool | 1 (protocol) / default 4 | 1 (`--ppo-epochs 1`) |
| latent action | z = mu + 0.05 eps, fixed per coordinate | z = mu(h) + sigma(h) eps, **one draw**, sigma(h) the memory-write sigma head on the predictor state |
| sigma semantics | per-coordinate scale | vector-level `--thought-sigma` (latent_thought.py), component std thought_sigma / sqrt(k); 0.4 = the old 0.05 at k = 64 |
| sigma training | none | return through the full Gaussian likelihood (advantage x (eps^2 - 1)), no entropy term, AdamW at a fixed 3e-4 |
| evaluation | mean latent / greedy, plus fixed-scale noise groups | deterministic decision (mean / greedy, the whole panel in one batch as before; the paired endpoint) **and** 8 draws of the training policy (main's avg@8, maj@8, pass@8; the token arm at its training temperature) |
| TensorBoard | `train/...`, `bench_dev/...` | main's tags: `reward/`, `source/<module>/`, `behavior/thought_*`, `kl/`, `loss/`, `advantage/`, `grad/`, `perf/`, `bench/` |
| samples | samples.jsonl | main's `bench_answers.html` and `rollout_samples.html` writers (their source hashes in the contract) |
| resume | appended telemetry | main's purge: metrics rows, TensorBoard steps (`purge_step`), bench files and rollout captures newer than the checkpoint |

Intended remaining differences from main, by the user's statement and the evidence:
- the pretraining (latent JEPA parent);
- the decoding (frozen prototype decoder);
- the critic. The default estimator is critic-free, by the latest non-pathwise
  steering; the pathwise arm stays available, not default. The fork's
  `expected` arm is removed from the trainer: its critic learned from
  one-step deviation branch rollouts, extra sampling beside the policy's
  single draw. Its objective survives only in the frozen estimator
  diagnostic.

Deliberate optimization deviations, kept because the matched comparison depends on them:
- The per-action KL trust region on the mean's learning rate. Main's analogue
  is `--actor-kl-bound`; main's default is a fixed lr. The trust region is what
  matches categorical and Gaussian step sizes. The std head's KL counts inside
  the trust region. The retries shrink only the mean's learning rate, so a
  step whose std KL alone passes the stop fails the run closed rather than
  being retried (`trust/scale_kl_share` is logged every iteration).
- The group-mean score baseline instead of main's critic GAE. Learned-V
  baselines added variance in the frozen diagnostic (MLQ15209).

New schemas: the policy is `state_dependent_diagonal_gaussian_single_draw/v1` and the rollout is
`one_pass_exact_cursor_groups_single_draw/v1`. No old run resumes under them (the contract differs).
The old fork runs keep their artifacts and get a `HISTORICAL.md` note.

## Runs

The two arms share:
- the same plan (768,000 prompts, plan seed 0) and run seed 0;
- 12,000 iterations x 64 prompts x 16 attempts;
- KL target 0.02;
- a bench every 250 iterations on the 4,608-prompt dev panel;
- sealed once at the end.

| arm | parent | policy |
|---|---|---|
| latent score | `ljepa_bpe_latent_w3_v11recipe_90k_v1_20261026` (as MLQ15184) | `--thought-sigma 0.4` |
| token score | `ljepa_bpe_token_l6_90k_v1_20261026` (as MLQ15191) | `--temperature 1.0`, main's training temperature (`config.py:290`), not the failed recipe's 0.5 |

**Stopping rules.**
- Stop when two consecutive dev benches fall more than 3 pp below the arm's
  iteration-0 deterministic accuracy.
- Latent: stop when the rollout's mean component std leaves [1/4, 4] times
  its initialization (`guard/std_ratio`). Without an entropy term, a
  collapse would freeze exploration and, through the KL's 1/sigma^2, the
  mean's trust-region step.

**Validity.**
- Each arm's iteration-0 deterministic dev outcomes must equal its old fork
  run's iteration-0 file row for row: same parent, same panel, and the
  deterministic path is unchanged by the contract.
- Prompt plans must hash identically across the two arms.

**Endpoint.** For each arm, the paired change in deterministic dev accuracy from its own
iteration 0, with module-stratified bootstrap CI95
(`scripts/analyze_latent_jepa_rl_aligned.py`, which also checks the validity
criteria and fails on any missing tag). Reported alongside:
- fixed and broken prompts;
- sampled avg@8, maj@8 and pass@8 changes;
- exposure and wall time.

Absolute accuracies compare models, not RL methods. The sealed panel is not
used for any selection.

## Predictions (written before either run)

- **Latent.**
  - Mixed-group fraction rises from the group-8 control's ~0.18 to about
    0.25-0.30. (With 16 draws, a prompt with success probability p is mixed
    with probability 1 - p^16 - (1-p)^16.)
  - At iteration 12,000 the deterministic dev gain is +4 to +7 pp: the
    group-8 score control gained +5.14 pp; group 16 halves the per-prompt
    baseline noise.
  - The run is not culled.
- **Std head.**
  - `behavior/thought_component_std` stays within ±30% of 0.05.
  - `behavior/thought_log_std_state_spread` rises above 0 but stays below 0.1:
    at 3e-4 the head's coherent drift is at most about 3.6 in its
    pre-activation over 12,000 steps, and the return signal is weak.
  - The scale part of the KL stays under 5% of the total.
- **Token at temperature 1.**
  - More likely than not (about 60%), greedy dev accuracy still falls and the
    cull rule triggers before 12,000.
  - Reason: at equal per-action KL, the categorical policy changed about 10x
    more greedy decisions per iteration than the latent one did (0.0172 vs
    0.00165).
  - If it is not culled, sampled avg@8 rises while greedy accuracy is flat or
    falls.
  - Either outcome is reported. Neither is tuned away inside this protocol.

**Failure modes to watch.**
- The std head collapses (component std falling toward 0, so exploration dies)
  or blows up (KL dominated by the scale part).
- The rollout and the replay disagree (`debug/rollout_replay_mean_gap`
  clearly above kernel noise).
- Throughput: 1,024 trajectories per pool, twice the old fork's.
