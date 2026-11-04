# Latent RL learning comparison: one-pass score vs critic-pathwise (2026-10-27)

Prospective protocol, written before any run below started. Owner: Plan1 Claude lead
(session 24e66247). The Codex continuation 49a35894 was notified before any edits.
Its gate, replay and null-control records stay as they are. The original critic
gate (`ljepa_gate_bpe_latent_90k_s0.05_v1_20261026`) and MLQ15091 remain
**failed**. This protocol does not relabel them, and it does not use the gate as
a precondition. Its own criteria, below, decide what the runs can show.

## Question

Does a critic-heavy, no-V latent policy gradient beat the critic-free
group-relative score estimator, on the same Gaussian latent policy, prompts and
KL budget, by held-out decoded accuracy? The critic-heavy estimator is the
pathwise derivative of a hindsight goal-conditioned outcome critic, trained online
on current-policy rollouts.

The prior evidence motivates the question but does not answer it.

- MLQ15075: the critic's local signal is target-directed in aggregate, and weak
  on unreached prefixes.
- MLQ15126: there are real critic slopes on 37 provably impossible histories.

Only a learning run answers it.

## Arms (same 90k latent parent, decoder = pretrained prototypes, s = 0.05)

| Arm | Estimator | Iterations | Critic |
|---|---|---:|---|
| `score` | group-mean-baseline score function, actor-epochs 1 | 12,000 | none |
| `pathwise` | critic pathwise derivative, exact fixed-past gold-support mask, actor-epochs 1 | 8,000 | warm start from the failed gate critic (recorded `critic_gate_pass: false`), refit online (replay 4, 4 steps/iter, lr 3e-4 after a 100-iteration linear warmup: the gate checkpoint has no optimizer state and its schedule had decayed to 0) |

Both arms use the following settings.

- 64 prompts × group 8 per iteration.
- Per-action Gaussian KL target 0.02 through the existing trust region.
- AdamW, initial lr 1e-4, weight decay 0.
- The trainable modules are `predictor_in`, `predictor` and `mu_proj`. The encoder
  and decoder are frozen (see "Interfaces").
- TF32 fp32 policy forwards and seed 0.
- No learned V, no SIGReg/JEPA loss and no SFT.

**Prompts are one pass.** A single `make_plan` over the eligible train pool
deduplicates normalized questions and removes every overlap with dev and sealed.
Plan seed 0, size 768,000. Iteration i takes plan rows [64i, 64i+64). No prompt is
drawn twice, and the pathwise arm's 512k prompts are the score arm's first 512k,
in the same order. Each rollout batch gets exactly one accepted actor update. The
KL trust region may retry that update's step size on the same batch, and these
retries are counted.

**Matched sample accounting.** The warm-start critic consumed 4,000 × 64 × 8 =
2,048,000 frozen-policy rollouts. The pathwise arm at iteration 8,000 has used
8,000 × 512 + 2,048,000 = 6,144,000 environment rollouts. That equals the score
arm at iteration 12,000. The gate's critic-training prompts were drawn with
replacement from the same train pool and are not excluded from the plan, so about
12% of plan prompts may have been seen by the critic before (never by the actor).
This train-side overlap is disclosed. Dev and sealed remain disjoint.

## Support mask

At slot j, if the decoded tokens before j hold a special token, or if their bytes
are not a prefix of the gold answer's bytes, then no continuation can reach gold.
The true gradient of gold reach with respect to z_j, and every later action, is then
exactly zero (`TextEnv.gold_support`). The pathwise term drops those slots. Slot
j's own token is not used, so the slot that first leaves the gold prefix keeps its
credit, and earlier actions keep theirs. This removes, by construction, the error
class that MLQ15126 measured. It does nothing for critic error on reachable
histories, which this run measures as learning outcomes plus gradient agreement.

## Interfaces

The decoder is a hard argmax, so neither estimator sends it any policy gradient.
Training it here would only change the environment. The encoder enters only
through the prompt latents, and unfreezing it would move the critic's inputs under
it. The prior one-pass frozen/unfrozen SFT comparison found no difference (every
interval included zero). An unfrozen-encoder arm is therefore not run here. It
would be a separate, matched follow-up if this comparison shows learning.

## Measurements

- **Primary panel:** dev, 256 prompts per gradable module, fixed seed 0. Per-prompt
  mean-latent outcomes are written at every dev bench (every 500 iterations,
  iteration 0 included) as `outcomes_dev_iter{N}.jsonl`.
- The existing 576-prompt bench is also logged (mean latent, token bottleneck,
  noisy groups).
- Sealed is benched once at the end, and its outcomes are written on a 256-per-module panel. It is not used for any decision.
- Telemetry, every 10 iterations:
  - reward, mixed groups, signal and KL;
  - lr, retries and undone steps;
  - flip rate, null answers and length;
  - per-module gradient norms and Adam |m̂|/√v̂;
  - pathwise arm: support fraction, critic fresh/after CE, debiased calibration
    error and exploit rate;
  - pathwise arm: cosine between the pathwise and score-function gradients of the
    same batch (`diag/cos_pathwise_score`), and between masked and unmasked
    pathwise (`diag/cos_pathwise_unmasked`).

## Validity criteria (prospective)

1. Both arms' iteration-0 dev outcomes must be identical row for row. They share
   the checkpoint and the evaluation is deterministic.
2. The arms' prompt plan contract hashes must be identical.
3. A run counts as complete at its preregistered iteration count, or when culled by
   the predeclared rule: two consecutive dev benches more than 0.03 below its
   initial 576-panel mean-latent accuracy. A culled run is a negative learning
   result, not a missing one.

## Endpoints and decision

There are two **co-primary** contrasts, paired per prompt on the primary panel,
each with a module-stratified prompt-bootstrap CI95. The arms share the
iteration-0 outcomes, so pathwise − score at the stated iterations is the
difference of their changes from initial.

- **C_rollouts:** pathwise@8000 − score@12000, at matched total environment
  rollouts, counting the critic's warm-start data.
- **C_iterations:** pathwise@8000 − score@8000, at matched actor updates and
  matched total KL displacement budget. The score arm's 12,000 steps give it
  about 1.5× the movement budget, which is why this contrast is also primary.

Pathwise is better only if both CI95s lie above 0, and score is better if both
lie below 0. Any other result is reported as mixed or inconclusive, with both
intervals. Each arm's own final − initial change with CI95, the learning curves
and the sealed result are secondary. Training-seed variance is not measured (one
seed per arm) and is stated as a limitation. Cosine telemetry is computed only on
batches with a nonzero score gradient, meaning at least one mixed group.

## Failure modes watched

- The critic's slopes are biased on reachable states. Watch for negative or zero
  mean cosine, held-out decline and a rising exploit rate.
- Critic lag behind the moving policy. Watch fresh − after CE gap growth.
- Collapse to null answers or length changes.
- The mean-latent free run diverging from training-policy (s = 0.05) behaviour.

## Amendment 1 (2026-10-27, before any learning outcome was inspected)

This amendment changes the pathwise arm's critic refit. The original setting was
replay 4, 4 steps per iteration and lr 3e-4. The new setting is replay 1 (the
current batch only), 1 step per iteration and lr 5e-5, with the same 100-iteration
warmup.

The reason is critic-fit telemetry from MLQ15183. Fresh-batch critic CE rose
monotonically from 6.86 to 7.49 nats within 190 iterations, and the gap to
after-fit CE grew to about 0.3 nats. The gate critic converged to about 6.8 only
once its lr had decayed below about 1e-4, at 1 step per fresh batch. 15183 was
cancelled and kept as `ljepa_rl_onepass_latent_pathwise_8k_v1_20261027/CANCELLED.md`.
The replacement is MLQ15186, `ljepa_rl_onepass_latent_pathwise_8k_v2_20261027`,
with the same frozen source. Each rollout batch is now used exactly once by the
critic as well as by the actor. Endpoints, criteria and the score arm are
unchanged. Validation criterion 1 compares the v2 iteration-0 outcomes.

## Amendment 2 (2026-10-27): the `expected` critic arm

Status when written:

- MLQ15186 (pathwise v2) was running.
- Its 576-prompt dev bench mean-latent accuracy was 0.1823, 0.1719, 0.1719, 0.1788, 0.1753 and 0.1753 at iterations 1k to 6k, against 0.1892 at iteration 0.
- Its train reward fell from 0.214 to about 0.17–0.19.
- Its exploration collapsed: s0.1 mixed groups fell from 0.30 to 0.03–0.06.
- Its critic p(a*) rose while reward fell.

This amendment adds a third arm. It does not change the pathwise arm, the score arm, their endpoints or their criteria. The pathwise arm stays under its own rule and is reported as measured.

**Why a different critic arm, not a tuned pathwise one.** Inferred, not proven: the decoder is a hard argmax over prototype cells. The true outcome is therefore piecewise constant in each latent, and its derivative is zero almost everywhere. The critic's latent-space slope is extrapolation that no data constrains, and the actor follows it coherently. The `expected` arm uses no latent-space critic derivative at all. It uses critic values at the decoded alternatives.

**Estimator.** At each completion slot:

- Candidates: the K = 8 most likely tokens under the prototype head at the old mean.
- Value: each candidate is valued Q_v = p_C(a* | fixed z_<t, slot input c_v), where c_v is the candidate's prototype.
- Objective: the actor minimizes −Σ_v π_θ(v) Q_v. Here π_θ is the prototype head's softmax at the new mean, renormalized over the candidates. Its gradient sums to zero across them, so no baseline enters, learned or otherwise.

Further properties:

- **Masking:** the exact fixed-past gold-support mask applies as in the pathwise arm.
- **Surrogate:** π_θ is a smooth surrogate of the s-noise policy's cell probabilities, not those probabilities. It is the predictive anchor the latent model was pretrained under.
- **Fixed past:** the history before each slot is held fixed, with no BPTT, as in the pathwise arm.

**Critic data.** Each iteration adds one-step deviation branches drawn from the same policy as the batch, before the actor update:

- In every rollout row, one uniformly random slot that leaves room to continue is forced to a candidate's prototype. The row then continues on-policy.
- Half the rows force a uniformly random candidate. The decoded candidate is included, so every candidate's value is fit on the same kind of input.
- The other half force the highest-valued candidate other than the decoded one. That is the value the actor would move toward, so the critic's overestimates there (the optimizer's curse over K candidates, raised by the independent review) are the ones tested. The critic's likelihood target does not depend on which inputs are branched, so no importance weight enters.
- Each branch row trains the critic from its forced slot on, together with the on-policy batch, as one mean NLL. The critic settings are those of Amendment 1: lr 5e-5, one step, current data only, 100-iteration warmup, and a warm start from the failed gate critic, recorded as `critic_gate_pass: false`.
- No oracle values are used. Exactly-zero values on gold-incompatible candidates are not imposed; the critic must learn them. The review suggested hard-setting them. Inside supported slots that would turn the objective into token-level supervision toward the gold string, which is an SFT confound rather than critic credit assignment, so it was declined.

**Matched accounting.** Each iteration uses 512 on-policy rollouts plus about 512 branch rollouts. With the 2,048,000 warm-start rollouts, iteration 4,000 has used about 6.14M environment rollouts, the score arm's count at iteration 12,000. The endpoint is fixed at iteration 4,000. `critic_rollouts` records the exact count, which is reported with the result. Rows with no slot that can continue get no branch, so the count can fall slightly short.

**Endpoints (co-primary, as before).**

- **C_rollouts:** expected@4000 − score@12000.
- **C_iterations:** expected@4000 − score@4000.

The run continues to 8,000 iterations for its learning curve, subject to the same cull rule. Iterations after 4,000 are secondary.

**Decision rule.** Unchanged: `expected` is better only if both CI95s lie above 0.

**Secondary results.** These are reported but do not decide anything:

- expected − pathwise at matched iterations, each arm at its last common bench;
- telemetry: candidate mass covered, candidate value spread, how often the best-valued candidate is not the mean's argmax, branch reward, critic fresh/after CE and the support fraction;
- critic calibration on branches: mean forced-candidate Q, reward and bias (Q − reward), separately for targeted and uniform rows;
- `branch_decoded_gap`: on uniform rows that forced the decoded token, branch reward minus the row's own on-policy reward. It measures the prototype-versus-fed-z input mismatch;
- `argmax_outside_candidates`: the fraction of slots whose post-update argmax left the candidate set.

**Failure modes watched.**

- Critic values at prototype inputs that do not track branch outcomes.
- Candidate mass far below 1, so the alternatives that matter are not candidates.
- Surrogate updates that shift the softmax without changing decoded tokens (watch flip rate). Q is valued at fixed prototypes and a fixed history, so mean movement inside a cell changes the fed latent, and with it every later state, in a way the objective does not see. This is disclosed, not corrected: correcting it would change the feedback interface of both arms.
- A positive targeted-row bias that persists, which means the actor is following critic overestimates.
- The same exploration collapse seen in the pathwise arm.

## Results so far (2026-10-27)

- **Score, MLQ15184 (complete):** dev panel 20.99% → 26.13% at iteration 12,000, a change of +5.14 pp [+4.23, +6.08]. Sealed 11.22%.
- **Pathwise v2, MLQ15186 (complete, not culled):** 20.99% → 16.08% at iteration 8,000, a change of −4.90 pp [−6.03, −3.78]. Sealed 6.21%.
  - C_rollouts −10.05 pp [−11.22, −8.90].
  - C_iterations −8.92 pp [−10.05, −7.77].
  - Under the decision rule, **score is better**.
  - Details: `postraining/runs/ljepa_rl_onepass_latent_pathwise_8k_v2_20261027/conclusions.md`.
- **Pathwise v1, MLQ15183:** cancelled for critic-fit degradation (Amendment 1).
- **Token reference, MLQ15191:** culled at iteration 1000. Greedy accuracy went from 40.45% to 25.69%, and the dev panel from 38.69% to 25.89%. See its `conclusions.md`.
- **Expected, MLQ15198:** cancelled before start (Amendment 3).
- **Analysis notes for MLQ15198, from the independent review:**
  - Its endpoints are taken with `--matched 4000 --score-matched 12000`.
  - Use the worktree analyzer. It summarizes the branch-calibration telemetry; the v2 snapshot's copy does not.
  - Train-window averages in the v2 snapshot divide keys that appear only on some iterations (`branch_targeted_*`, `branch_uniform_*`, `branch_decoded_gap`) by 10, not by the number of iterations they appear on. Rows almost always contain both kinds, so this is expected to matter rarely. Fixed in the worktree.
  - The v2 snapshot crashes the token arm (unbound `expected`), so do not use it for token runs. Fixed in the worktree.

## Amendment 3 (2026-10-27): non-pathwise score baselines, written before the diagnostic below ran

**Steering.** The user expects that non-pathwise estimation is needed, and that a baseline adds some noise but probably fixes the problem. The user pointed to the recent drill and baseline runs as an example of the same failure. The user asked that this be tested as a hypothesis, not assumed.

**What the evidence already shows.**

This comparison:
- Score (group-mean baseline) +5.14 pp; pathwise −4.90 pp; C_rollouts −10.05 pp.
- In pathwise v2, the critic's p(a*) rose from 0.086 to 0.146 while the sampled decoded reward fell from 0.214 to 0.165.
- The pathwise gradient's cosine with the score gradient was +0.03.

That is an objective mismatch, a bias of the critic surrogate against actual decoded reward, not variance. A baseline cannot repair it, so no baseline is added to pathwise.

The KDA8 drill and baseline runs (NOTES.md 2026-10-14 to 2026-10-23):
- Every estimator that followed a learned critic's action contrast lost or collapsed against sampled-return score estimators: DG (13471), all-action MAC (14134), twin/CQL/pessimistic Q (14177/14195/14198), all-action v7 (14245), write DPG (14549) and latent-channel td0 (14679/14692).
- In v7 all-action, the cosine of the critic gradient with the true gradient fell from 0.89 at the start policy to 0.04 at step 240.
- The best estimator was `sampled_baseline` (14165): the Monte Carlo return minus a detached, learned per-token value. It went from 0.596 to 0.805.
- Against an RLOO leave-one-out control it had about 28% lower advantage variance early and about 9% late, and the two ended level (0.797 vs 0.806 at step 280).
- The estimator-alignment study found the sampled estimators unbiased but noisy (SNR about 0.15). A control variate removed about 4% of the noise.

**Consequences.**
- The `expected` arm (MLQ15198, an all-action critic-value estimator, the family that failed in the drills) was cancelled before it started. Its start-policy bias is measured in the diagnostic instead.
- Leave-one-out alone differs from the group mean by a constant (G−1)/G, which Adam ignores. It is not run.

**Proposed baselines.** All are action-independent and detached, so the score function stays unbiased and only variance changes.
- `critic`: b_t = V_t = p_C(a* | z_<t). This is the drills' `sampled_baseline` analogue, using the hindsight critic warm-started from the gate and refit online.
- `loo_critic`: b_t = leave-one-out group mean + (V_t − V_0). V_0 is shared within the group, so the group's own empirical level replaces the critic's prompt-level error, and the critic contributes only the change since the prompt.
- `--mask-score`: drops slots whose fixed decoded past already rules out gold. There the reward is 0 whatever the action, so the slot's expected term is exactly 0 and dropping it removes only variance.

**Predicted effect.** The drills predict a small variance gain from a learned per-slot value over a leave-one-out mean, not a large one.

At s = 0.05 the policy rarely flips a decoded token, so the variance is dominated by the action score. In 81% of groups no row differs, and the group-mean gradient there is exactly 0. A critic baseline makes those groups' terms nonzero: −V_t times the score, which is pure noise. `loo_critic` limits that noise to (V_t − V_0).

The flip rate is therefore a likelier lever than the baseline. The diagnostic includes s = 0.1 and 0.2 (group baseline) to measure it.

**Diagnostic: `ljepa_estimator_variance_v1_20261027`.** The frozen start policy is evaluated on the plan's first 200 batches of 64×8 rollouts. Nothing is trained. Per estimator it reports:
- the one-batch gradient SNR, |E g|² / tr Var;
- the cosine between the means of the even and odd batches;
- the cross-half cosine with the pooled unbiased reference. For pathwise and expected this is their bias read.

**Decision rules, fixed now.**
- **Baseline run:** a baseline is run only if it raises the one-batch SNR by at least 1.25× over `score_group` at s = 0.05. Of the qualifying ones, the one with the largest SNR is run. That baseline arm is matched to the score control as before: 8,000 iterations plus the critic's 2,048,000 warm-start rollouts, against score@12,000 on rollouts and score@8,000 on iterations.
- **Scale run:** a larger exploration scale is run only if its SNR gain over s = 0.05 is at least 1.5× and its reference cosine against s = 0.05 is at least 0.5, so that it still points the same way. It runs as a critic-free score arm for 12,000 iterations against score@12,000 at matched rollouts and iterations.
- **Otherwise:** none of these is run, and the result is reported as is.

The learning arms keep their own protocol criteria. Decoded dev-panel accuracy is the endpoint.

## Diagnostic result (MLQ15209) and Amendment 4 (2026-10-27, written before any learning run below)

`postraining/runs/ljepa_estimator_variance_v1_20261027/summary.json` covers the frozen start policy with 200 batches × 512 rollouts per scale.

**At s = 0.05 the reward gradient is not resolvable** by any unbiased estimator at this sample size:
- every one-batch SNR estimate is at most 4e-4, and some are negative;
- the even- and odd-half means have cosines between −0.07 and +0.002.

So the direct SNR ratios in Amendment 3's rule are ratios of noise. Each estimator's ref_cos at this scale, the pathwise/expected bias reads included, is measured against a noise reference and cannot be evaluated. It is not reported as evidence. Pathwise and expected have a split-half cosine of 0.95: a nearly noise-free direction, which is the signature of a biased, deterministic estimator. Their direction could not be checked here; MLQ15186 is the learning-level evidence for pathwise.

**Variance comparison of the unbiased estimators.** They share one expected gradient, up to the known (G−1)/G scale of the group mean. That makes the SNR ratio exactly the inverse of the variance ratio, and tr Var ≈ mean |g|² because |E g|² is negligible. The ratio is computed from the measured gradient norms; it is the SNR quantity of Amendment 3, evaluated through that identity rather than through the noise-floor estimates.

| estimator, s = 0.05 | mean \|g\| | SNR vs `score_group` |
|---|---:|---:|
| group | 64.09 | 1 |
| group + mask | 55.29 | 1.34 |
| critic | 135.05 | 0.29 |
| critic + mask | 134.29 | 0.30 |
| loo_critic | 74.00 | 0.98 |
| loo_critic + mask | 64.01 | 1.31 |

The advantage second moments per row agree: 0.141, 0.114, 0.676, 0.670, 0.189 and 0.153.

**Rule outcome, as written:**
- The detached critic baselines do not help. `critic` adds variance, because all-zero groups get −V_t times the score, as predicted. `loo_critic` equals leave-one-out in variance, so the critic's change term adds nothing measurable.
- The exact-zero support mask is the largest gain at 1.34×, and it needs no critic. `loo_critic + mask`, at 1.31×, is no better than the mask alone.
- **The arm authorized is therefore `score + --mask-score`** at s = 0.05. It is critic-free, so it is matched to the score control at 12,000 iterations on both rollouts and iterations.

**Scale.**

| | s = 0.05 | s = 0.1 | s = 0.2 |
|---|---|---|---|
| One-batch SNR, group | below the floor | 0.0014 | 0.0049 |
| Split-half cosine | −0.07 | 0.20 | 0.29 |
| Mixed groups | 0.18 | 0.27 | 0.30 |
| Train reward | 0.208 | 0.193 | 0.157 |

The SNR condition holds. The direction condition (cosine ≥ 0.5 against the s = 0.05 reference) cannot be evaluated: that reference is noise, and the measured cosines are 0.029 and 0.005. **The scale arm does not pass Amendment 3's rule.** That is recorded, not relabeled.

**Amendment 4: a separate, exploratory scale arm.**
- **Arm:** a critic-free score arm at s = 0.1 with the group baseline, no mask and 12,000 iterations. It is run as an exploratory comparison under its own prospective criterion. It is not authorized by the Amendment 3 rule.
- **Rationale:** it has measurably more gradient information (SNR and split-half cosine, and 1.5× the mixed groups), and evaluation is the mean latent either way. s = 0.1 is chosen over 0.2 because it costs less train reward (0.193 against 0.157) and smooths less.
- **Its direction is checked by its outcome:** the endpoint is decoded mean-latent dev-panel accuracy against score@12,000 and score@s0.05 at matched iterations, using the same co-primary rule, cull rule and panel.

The authorized mask arm and this exploratory arm are each a single factor against the score control (MLQ15184). No combination is run.

## Results of the Amendment 4 arms

- **Score + mask, MLQ15214 (complete, not culled): null.** Dev panel 20.99% → 26.24% at 12,000 (+5.25 pp [+4.36, +6.18]). Mask − score@12,000: +0.11 pp [−0.65, +0.85], 157 / 152 prompts improved / worsened. Sealed, paired: 11.52% against 11.22%, +0.30 pp [−0.35, +0.98]. The 25% unbiased variance cut is real in training: cosine 0.86 and norm ratio 0.87 against the unmasked gradient on the same batch, flat over the run. The endpoint is null. Across benches (not prespecified, correlated) the mask arm leads at 22 of 24, with a late mean of +0.46 pp [−0.02, +0.88] over 9000-12000. That is consistent with a benefit below about 1 pp, which is not established. Details: `postraining/runs/ljepa_rl_onepass_latent_score_mask_12k_v1_20261027/conclusions.md`, with analysis in `postraining/runs/ljepa_rl_onepass_compare_score_mask_vs_score_20261027/`.
- **Score at s = 0.1, MLQ15219 (complete, not culled, exploratory): null on the endpoint.** Dev panel 20.99% → 25.63% at 12,000 (+4.64 pp [+3.65, +5.66]). s0.1 − score@12,000: −0.50 pp [−1.39, +0.39], 203 / 226. Sealed, paired, final only and not a prespecified endpoint: 13.24% against 11.22%, +2.02 pp [+1.24, +2.80]. This is concentrated in div, closest, pair and place_value, and is contradicted on dev, where the arm trails at all 7 benches from 9000 to 12000 (mean −0.63 pp); it is recorded, not used to overturn the endpoint. Mixed groups fell from 0.223 to 0.189 over training, toward the control's 0.184. Details: `postraining/runs/ljepa_rl_onepass_latent_score_s0.1_12k_v1_20261027/conclusions.md`, with analysis in `postraining/runs/ljepa_rl_onepass_compare_score_s0.1_vs_score_20261027/`.

**Summary of this protocol.** On decoded dev-panel accuracy, the unbiased score function is the only family that learned: group-mean baseline +5.14 pp, and with the mask +5.25 pp. Pathwise is worse by 10 pp, which is objective mismatch, not variance. The unbiased variance reduction (mask, −25% raw variance) gave at most a small benefit that the endpoint does not resolve. The larger scale was slightly worse on dev and better on sealed, so it is not recommended without a prespecified test. The learned-V baselines lost at the start policy in the frozen diagnostic and were not trained.
