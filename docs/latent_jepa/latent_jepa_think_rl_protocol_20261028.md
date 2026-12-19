# Latent thinking RL on the JEPA baseline, with a matched token-thinking baseline (2026-10-28)

User correction (cagents 1e8e820e): stop the depth / synthetic / SFT detour. Test latent thinking
by main-aligned RL on the existing JEPA-pretrained small model. No supervised gate, and no model
size changes. The carry/pause SFT runs and the iterate-depth runs stay preserved as they are.
Their follow-ups (MLQ 15342-15344) were cancelled before they started.

## Baseline (existing results, no new compute)

- **Latent JEPA parent:** `postraining/runs/ljepa_bpe_latent_w3_v11recipe_90k_v1_20261026/final.pt`.
  - Architecture: 2-layer window-3 encoder, 4-layer predictor at 128-d, 64-d latents, frozen
    prototype decoder, BPE 2048, seq 128.
  - 90k steps in 2,171 train-seconds.
  - Dev panel (4,608 prompts): 20.99% mean-latent decision.
- **Token parent:** `ljepa_bpe_token_l6_90k_v1_20261026/final.pt`, 6 x 128. 90k steps in 860 s.
  38.69% greedy.
- **Answer-channel RL, zero thought slots, not thinking** (MLQ15258 latent, MLQ15259 token, frozen source `rl_main_aligned_v1_20261027`):
  - latent: 20.99 → 26.67% at 12k iterations (1,269 train-s);
  - token at T=1, KL 0.02: 38.69 → 25.69%, culled at 500.

## What changes: K = 8 free thinking slots (`rl.py --think-slots 8`)

The prompt is `... <think> s1..s8 </think> <answer>`. Under BPE every train and dev episode
still fits the 128 window at K=8 (checked: 2,126,367 of 2,126,367 train; the panel is
identical). So the one-pass plan (768,000 prompts, seed 0) and the dev panel are exactly those
of the answer-only runs, which stay valid controls.

- **Latent arm.** Each slot is an action of the existing policy, z = mu(h) + sigma(h) * eps:
  one draw from the predictor state before it, the same state-dependent std head. It is fed
  back as the next input latent and never decoded. `</think> <answer>` stay forced encoder
  latents, and the answer latents follow as before. Evaluation decides at the means, thoughts
  included.
- **Token arm.** Each slot is a token sampled at the training temperature, restricted to text
  ids, then the same forced closers. Greedy at evaluation.
- **Credit.** Score function on the terminal exact-match reward over every action (thoughts and
  answer), summed per trajectory. Non-pathwise: no gradient through the thought chain. The
  group of 16 attempts per prompt provides the baseline.
- **Latent-friendly critic (`--baseline value`).** A small MLP value head reads the actor's
  own state before each action (detached; the predictor state for the latent arm). Its
  baseline is b_t = leave-one-out mean + c (V_t - V_0).
  - V_0 is the state before the first thought, which is the same for the whole group, so only
    what this row's earlier thoughts changed enters.
  - c = E[(R - loo)(V_t - V_0)] / E[(V_t - V_0)^2] comes from earlier batches only, and the
    head trains one step per batch after the batch has served as a baseline. The estimator
    is unbiased for any c, and c → 0 if V is useless.
  - Unlike the learned-V baselines of MLQ15209, it cannot add variance beyond its estimation
    error of c.
  - Logged: `value/cv_coef`, `value/variance_reduction` on the batch, `value/bce_heldout`
    (the head has not seen the batch), and the cosine with the group-mean gradient every 10
    iterations.

## Review fixes (independent review, before any run)

- **Forced latents.** The prompt and the `</think> <answer>` closers are the encodings of the
  zero-slot prompt, so the window-3 encoder never reads the SLOT token, whose embedding the
  slot-free parent never trained. The forced latents are therefore exactly the K=0 control's
  (tested).
- **KL accounting.** The trust region holds the per-action KL averaged over all K + A actions.
  With 8 always-valid thoughts, "KL 0.02" is not the K=0 controls' answer-only quantity. The
  split is logged every iteration (`kl/post_update_think_pre_step`,
  `kl/post_update_answer_pre_step`, token `behavior/answer_flip_fraction`) and is reported
  beside the endpoints. The step-size match to the controls is stated as approximate, not
  assumed.
- **Plan identity.** The run fails closed if any train episode stops fitting at K slots, so the
  plan is the control's.
- **Value telemetry** is also split into thought and answer actions
  (`value/variance_reduction_{think,answer}`).

## Token step response (MLQ15346, frozen parent, pre-registered protocol of 2026-10-27, group 16)

- **P0 holds.** The score gradient is the exact gradient's estimator: projection ratio 1.025
  [0.95, 1.10], mean cosine 0.985 at T=1.
- **P1 is false at both temperatures.** One KL 0.02 step along the 16-batch direction raises
  J_1 by +0.0096 ± 0.0010. The failed run's fall in J is therefore a multi-step effect, not
  the size of one step from the parent.
- **H2 holds at large steps.** At T=1, greedy accuracy falls at KL 0.02 (−0.0019 ± 0.0006,
  16-batch) and is flat at 0.005 (+0.0013 ± 0.0009). It rises at 0.00125 (+0.0032 ± 0.0004)
  and 0.0003125.
- **Rule outcome.** The pre-registered rule (maximize ΔJ at the run temperature) picks 0.02:
  the failed recipe.
- **Amendment, written before any new token run.** The endpoint is greedy accuracy. The token
  arm's second step size is the largest grid KL whose 16-batch direction raises both J_1 and
  greedy accuracy with mean − 2 SE > 0: **0.00125**. At it, the per-iteration greedy flip
  rate is about 0.011 (latent arm: 0.0017).

## Runs (each 12,000 iterations x 64 prompts x 16, plan seed 0, run seed 0, bench every 250, sealed once)

| # | arm | K | baseline | step | parent |
|---|---|---|---|---|---|
| A | latent think | 8 | group | KL 0.02, sigma 0.4 | JEPA |
| C | token think | 8 | group | KL 0.00125, T 1 | token |
| D | latent think | 8 | value | KL 0.02, sigma 0.4 | JEPA |

Arm B (token think at KL 0.02) is dropped by the user's bounding (cagents 1b1f3d01): the token model is a comparator, and its K=0 run already showed the collapse at that step. Token runs are comparators only, never a JEPA parent.

Controls already run: latent K=0 group (26.67% at 12k) and token K=0 at KL 0.02 (culled). A
token K=0 run at KL 0.00125 is added only if C is not culled; otherwise C has no matched
answer-only control at its step size.

Stopping is unchanged:
- cull after two consecutive dev benches more than 3 pp below the arm's own iteration 0;
- latent std guard [1/4, 4] x its initialization.

## Endpoints

- **Primary.** Paired deterministic dev change, A at 12k against the latent K=0 run at 12k,
  on the same plan and panel, with a module-stratified bootstrap CI95. This is the value of
  latent thinking under the same RL budget.
- **Also:**
  - each arm's change from its own iteration 0;
  - iteration 0 against the K=0 parent: what eight untrained free thoughts cost or give,
    before any learning;
  - D − A (the critic's contribution);
  - token thinking (C) against its iteration 0 and the K=0 token run;
  - sampled avg@8, maj@8, pass@8;
  - per-module tables;
  - wall time.

Absolute latent-vs-token accuracies compare models, not methods.

## Predictions (written before the runs)

- **Iteration 0.**
  - A's deterministic accuracy is within ±3 pp of 20.99%. The parent never saw free slots,
    and its deterministic thoughts start as its prediction after `<think>`.
  - C's greedy accuracy falls more than 3 pp below 38.69%: the text-restricted greedy thought
    is forced away from the `</think>` it wants.
- **A.**
  - `behavior/think_group_spread` is small against `behavior/think_norm` (sigma 0.05 per
    coordinate), so the thoughts' share of the reward signal is small at first.
  - The 12k dev change from A's own iteration 0 is +3 to +7 pp. A − (latent K=0) at 12k is
    within ±2 pp (about 55%) rather than above it. A clear win needs the std head to open the
    thought distribution, and its predicted drift is slow.
- **C** is not culled, with a greedy change
  from its iteration 0 within [−2, +4] pp.
- **D.**
  - `value/cv_coef` rises above 0.3 within 1,000 iterations.
  - Variance reduction on answer actions is positive but under 10%.
  - D − A at 12k is within ±2 pp.

## Amendment: encoder- and decoder-unfreezing runs (cagents 126815fa, d3608cfc; written before the runs)

The user asked for two runs matched to A, queued right after it, ahead of D and C (MLQ 15351 and 15352, which root holds). Both keep A's parent, K = 8, plan (768,000 prompts, seed 0), 64 prompts x 16, group baseline, score credit, KL 0.02, sigma 0.4, 12k iterations, bench and cull. The predictor, mu head and state-dependent std head train in both, as in A.

| # | arm | also trains | decoding in training rollouts |
|---|---|---|---|
| E | latent think | encoder (`--train-encoder`) | argmax (as A) |
| F | latent think | prototype decoder (`--train-decoder`) | sampled from the prototype softmax |

- **E: encoder gradients.**
  - The policy replay recomputes the forced latents (the prompt and `</think> <answer>`, encoded from the slot-free prompt exactly as the free run encodes them) through the actor's encoder: `Rollout.forced_latents`.
  - The score gradient of every action therefore reaches `embed`, `encoder` and `encoder_proj` through the predictor's conditioning.
  - The encoder's change of every action's distribution counts in the trust region's KL.
  - BatchNorm keeps its pretrained running statistics. DISReg's span modules sit outside the policy and stay frozen.
  - Tested:
    - nonzero gradient in each encoder module;
    - autograd directional derivative = finite difference, so nothing is detached;
    - the KL moves when only the encoder moves;
    - one step changes exactly the trained modules.
- **F: decoder credit.** Under argmax the return is piecewise constant in the prototypes, so no likelihood ratio reaches them, and the user excludes a straight-through surrogate. So the decoder becomes a policy:
  - Each answer latent's token is drawn from softmax(-||z - c_v||^2 / 2). That is the prototype likelihood the pretraining CE trained, at its own temperature 1, so no new knob.
  - An answer step is the joint action (z, token), with log pi = log N(z; mu, sigma) + log Cat(token | z).
    - The surrogate's importance ratio is the joint one: an exact score function for the policy that actually generated the batch.
    - The KL adds the categorical's at the recorded z.
    - z, not the token, is still fed back.
  - The tokens come from their own RNG stream, so every Gaussian draw is A's (tested, draw for draw).
  - Tested:
    - the prototype gradient equals the hand-written -mean_rows Σ_t A_t ∇log Cat(token_t | z_t);
    - its expectation over tokens equals the exact gradient of the expected reward;
    - the categorical KL enters the trust region.
- **F's comparison limitation.**
  - F's training rollouts and its sampled bench draws (avg@8, maj@8, pass@8) decode by sampling; A's and E's decode by argmax. Only the deterministic dev decision (mean latents, argmax decode) uses the same rule across A, E and F, so it is the endpoint.
  - F's training reward is on a different (noisier) policy than A's. It is not compared to A's.
  - F also optimizes a different objective: the expected reward of the sampled-decoder policy. Its deterministic argmax decision benefits only insofar as that objective's optimum sharpens toward the argmax rule.
- **Code identity.** E and F run a later frozen source than A, which adds:
  - the report fixes of 0fb84ee0;
  - the forced-latent recompute in the replay, numerically equal to A's recorded latents (tested to 1e-6) while the encoder is frozen.

  A's rollouts, bench and update otherwise match.

Endpoints:
- E − A and F − A: paired deterministic dev change at matched iterations and at 12k, module-stratified bootstrap CI95;
- each run's change from its own iteration 0, against A's;
- `update/{encoder,decoder}_displacement`, `grad/{encoder,decoder}`, F's `kl/post_update_decoder_pre_step`, `entropy/decoder_mean` and `behavior/decoder_sample_not_argmax`.

Predictions:
- **Iteration 0.** E's deterministic and sampled bench equal A's exactly: same model, same draws. F's deterministic equals A's, its sampled avg@8 is below A's, and its iteration-0 training reward is below A's.
- **E.** The encoder displacement grows but stays well below the predictor's. E − A at 12k is within ±2 pp: the forced latents are a 2-layer window-3 reading of the prompt, and the predictor can already re-read them.
- **F.** `behavior/decoder_sample_not_argmax` starts high enough that F's train reward is clearly below A's. The decoder entropy falls over training (the score sharpens the readout). F − A at 12k on the deterministic endpoint is within ±2 pp, with a higher chance of falling below than above.

## Amendment: E becomes a full one-pass run (2026-10-28, written before the run)

The user replaced E's 12k budget with a full pass, and asked for it first, ahead of F. A (MLQ 15350) was
cancelled at iteration 11,647 on a plateau. It is the historical K = 8 control and is not resumed. The
latent K = 0 control is MLQ 15258.

- **Plan.**
  - Every eligible, unique, held-out-disjoint train question exactly once: 2,126,367 prompts (`--plan-size` omitted).
  - 64 prompts x 16 attempts. That is 33,225 iterations, the last a partial batch of 31 prompts.
  - `--plan-prefix 768000`: the first 768,000 prompts are A's plan in A's order, so E − A stays paired through
    A's iterations.
  - No replay, no retries beyond the trust region's.
- **Bench.**
  - The fixed dev panel (18 modules x 256 = 4,608) every 500 iterations, about 3% of wall time. A's 250-iteration
    benches align at every multiple of 500.
  - The sealed panel only at the end.
- **Plateau cull.**
  - Stop once 4,000 iterations pass without a dev bench whose deterministic accuracy beats the last record by more
    than 0.5 pp (`--plateau-window 4000 --plateau-delta 0.005`).
  - On A's saved benches this would not have fired before A's last bench at 11,500: its last 0.5-pp improvement
    came at 10,000.
  - The drop cull (two benches 3 pp below iteration 0) and the std guard are unchanged.
- **Unchanged from E above:** parent, K = 8, sigma 0.4, group baseline, score credit, KL 0.02, seed 0,
  `--train-encoder` with the decoder frozen (argmax), and the predictor, mu head and state-dependent std head trained.
- **Validation.** MLQ 15354 failed 2 of 12 CUDA contract tests.
  - Cause: the tiny fixture parent was random. Its answers never parsed, so every reward was 0, every group
    advantage was 0, and no parameter moved.
  - Fix: the fixture now pretrains briefly on a mod-3 corpus, so groups mix rewards. The test also asserts that
    mixed groups exist before it checks updates.
  - New tests cover the partial last batch and the plateau stop.

## Result: E (MLQ 15365, encoder unfrozen, full-pass plan)

- **Run.** `postraining/runs/ljepa_rl_think8_latent_group_enc_fullpass_s0.4_v1_20261028`, source
  `.worktrees/latent-jepa-frozen/think_rl_enc_fullpass_v3_20261028`; validation MLQ 15364 (13 passed).
- **Stop.** The plateau cull stopped it at iteration 9,000: no dev gain above 0.5 pp since 5,000 (best 0.1838).
  Sealed at 9,000: 0.0990 deterministic, 0.0988 sampled avg@8 (A has no sealed bench to compare).
- **Iteration 0.** Matches the prediction exactly: dev deterministic 0.1185 and sampled 0.1192 equal A's. The
  iteration-1 training reward is identical to A's (0.1064).
- **E − A, paired deterministic dev** (module-stratified bootstrap CI95, 1,000 resamples):

  | iteration | 500 | 1,000 | 1,500 | 3,000 | 5,000 | 7,000 | 9,000 |
  |---|---|---|---|---|---|---|---|
  | E − A (pp) | −0.98 | −2.30 | −3.21 | −2.86 | −2.99 | −3.04 | −3.41 |
  | CI95 | [−1.39, −0.59] | [−3.06, −1.61] | [−3.99, −2.34] | [−3.58, −2.06] | [−3.80, −2.19] | [−3.95, −2.19] | [−4.19, −2.56] |

  The prediction (within ±2 pp at 12k) is falsified: unfreezing the encoder is worse, from iteration 1,000 on.
- **Step size (measured).** Both runs hold the logged per-step KL at the 0.02 target. E's KL-adapted learning rate
  is 1.3e-6 at iterations 0–1,000, 7.6e-7 at 3,000–6,000, 2.1e-7 at 6,000–9,000 and 7.0e-8 when saved. A's stays at
  4.5–4.8e-6. At 9,000 E's predictor and mu head have moved 3.4e-4 and 4.9e-4 of their norms; A's moved
  1.5e-3 and 1.9e-3 by 11,500.
- **Retracted: "the encoder takes most of the shared KL budget".** CPU reconstruction of the per-group KL, fp32,
  72 dev prompts x 16, from the saved states (`/var/tmp/ljepa_diag/group_kl.py`):
  - The encoder's share of the step's KL is 5.6% at iteration 1 (Adam's sign step from the parent).
  - It is 18% under the moments saved at 9,000.
  - On E's real next AdamW step it is 0.0006 of the 0.0118 total at lr 4.5e-6.
  - Embedding rows are not a spike either: 229 rows are stepped, |u| has median 0.10, and their KL is 3e-7.
  - So in fp32, attributing the KL to groups would move E's learning rate by about 1.15x, not 20–65x.
- **The measured cause: a TF32 KL floor.**
  - The setup. Every replay and KL forward runs in fp32 with TF32 matmuls.
  - Rounding size (`/var/tmp/ljepa_diag/tf32_kl.py`, CPU emulation of TF32: both operands of every Linear and
    attention matmul rounded to 10 mantissa bits). At fixed weights, TF32 rounding moves the action mean by a median
    1.6% of sigma per dimension. Over 64 dimensions that is KL(fp32 || TF32) = 0.036, already above the target.
  - Any nonzero step reshuffles that rounding. The emulated per-step KL is almost flat in the learning rate.

    | KL of the real next step | lr 1e-8 | 7e-8 | 3e-7 | 1.3e-6 | 4.5e-6 |
    |---|---|---|---|---|---|
    | E, fp32 | 2.2e-7 | 1.3e-6 | 2.1e-5 | 3.9e-4 | 0.0047 |
    | E, emulated TF32 | 0.0144 | 0.0227 | 0.0261 | 0.0282 | 0.0342 |
    | A, fp32 | 6.2e-8 | 9.5e-7 | 1.7e-5 | 3.2e-4 | 0.0038 |
    | A, emulated TF32 | 0.0087 | 0.0128 | 0.0167 | 0.0188 | 0.0266 |

  - Mechanism (inferred from the table and the logs).
    - A's floor sits below the target. Its controller settles where floor plus signal is 0.02, near 4.5e-6, the
      logged lr.
    - E recomputes the forced prompt latents through the trained encoder in every replay; A replays the recorded
      ones. That adds a second rounding path. The encoder's emulated KL alone is 0.024 at lr 7e-8.
    - E's floor reaches the target at any learning rate, so `lr *= sqrt(0.02 / KL)` ratchets down without a fixed
      point. That matches the monotone decline, retries near 0 and logged KL pinned at 0.02.
  - Consequence for every arm, A included: the trust region mostly measures rounding. A's true fp32 policy change
    per step is about 0.004, a fifth of the nominal target.
  - Confirmation on the real GPU kernels, not the emulation: MLQ 15374 (`/var/tmp/ljepa_diag/tf32_gpu.py`, priority
    3). It is the same ladder with `allow_tf32` on and off. Until it reports, the TF32 cause is measured in emulation
    and consistent with the logs, not measured on the GPU.
  - The fix to test is in the estimator: the replay and KL forwards in full fp32 (or a KL that cancels rounding).
    It is not a per-group trust region. Such a region would still read each group's floor, and E's encoder floor
    alone exceeds the target.
- **Replay conditioning.** `debug/rollout_replay_mean_gap` is 0.0124–0.0133 of sigma in A, E and F alike. So the
  replay's mismatch with the draw is not E-specific. Its effect on the ratio is untested.

## Result: F (MLQ 15371, decoder unfrozen, sampled prototype decoder; cancelled by request after iteration 9,000)

- **Not a pure unfreezing ablation.** F's behavior policy samples each answer token from the prototype categorical;
  A takes the argmax. Its sampled metrics are not comparable with A's. Deterministic dev decodes argmax under both.
- **F − A, paired deterministic dev** (module-stratified bootstrap CI95, 1,000 resamples):

  | iteration | 500 | 1,000 | 1,500 | 3,000 | 5,000 | 7,000 | 9,000 |
  |---|---|---|---|---|---|---|---|
  | F − A (pp) | −0.20 | −1.50 | −1.87 | −1.52 | −2.08 | −2.02 | −1.28 |
  | CI95 | [−0.85, +0.50] | [−2.19, −0.74] | [−2.71, −0.93] | [−2.50, −0.63] | [−2.97, −1.24] | [−2.91, −1.09] | [−2.11, −0.50] |

- **No learning-rate collapse (measured).** F's lr is 5.2e-6 early and 3.7e-6 at 6,000–9,000. Its decoder KL is
  1e-8 to 2.5e-7, about 1e-5 of the total. The TF32 floor above applies to F as to A; F has no encoder recompute.
- **Decoding noise dominates the credit (measured).** CPU, the iteration-8,500 state, identical Gaussian draws,
  sampled vs argmax decoding:
  - The sampled decode changes 8.85% of the rows' rewards: 4.34% lost, 4.51% gained.
  - It doubles the mixed groups (0.361 vs 0.181).
  - Group-advantage power is 0.060 sampled vs 0.031 argmax. The power of the difference is 0.077. The two
    advantages correlate at 0.17.
  - So most of the advantage reaching F's Gaussian actions credits the token draw, not the latent.
  - Inferred, not measured: that noise makes the latent update less informative per step than A's, which would
    explain F trailing A while F's lr is normal.
- **The prototypes barely changed the decisions (measured, same latents).**
  - Margins and logits:
    - The median top-1 minus top-2 logit margin is 4.42.
    - The median change of the argmax token's logit is 0.14; the median of the largest logit change is 0.94.
  - Effect on decoding:
    - F's prototypes alone flip 3.4% of argmax tokens.
    - Decoder entropy at the same latents is 0.507 (parent prototypes) vs 0.503 (F's).
    - Reward under argmax is 0.2283 with F's prototypes vs 0.2266 with the parent's.
  - So the logged decoder-entropy fall (0.78 to 0.48) comes from the latents moving, not from sharper prototypes.

## Amendment: clipped surrogate, no KL control (user priority, cagents 8dd75b54; supersedes the run order)

- **The paired runs.** A frozen-encoder control, then the unfrozen encoder. Everything else is matched:
  - the parent, K = 8 and the full-pass plan (prefix 768,000, 64 x 16);
  - one actor step per pool (`--actor-epochs 1`, no replay) and the plateau cull;
  - the argmax frozen decoder;
  - the learned state-dependent sigma at its default `--std-lr` 3e-4.
- **Objective.**
  - `--surrogate clipped` is main's clip-higher PPO objective `core.clipped_policy_loss`: epsilon_low 0.20 and
    epsilon_high 0.28, the same defaults as `train_minicpm_vapo --clip-low/--clip-high`.
  - It applies to each latent action's Gaussian ratio, summed over the trajectory's actions and averaged over rows
    (`trajectory_mean`). The old policy and the actions are detached.
  - `--no-kl-control`: the learning rate stays fixed, with no retries, rollback or KL penalty. The analytic KL, the
    ratios, the clip fractions and k3 are logged as diagnostics only.
  - At one epoch on a fresh batch every ratio is 1, so the clip cannot bind the update; its gradient is the unclipped
    one's. Measured: `ratio/pre_update_*` = 1 and `clip/pre_update_fraction` = 0.
- **Precision.** IEEE fp32 actor (MLQ 15375). `debug/rollout_replay_mean_gap` falls from 0.0124 to 2e-5.
- **Validation.** MLQ 15377: 57 passed (CUDA), snapshot `.worktrees/latent-jepa-frozen/think_rl_clip_nokl_v1_20261028`.
- **Learning rate.** The default `--actor-lr` 1e-4 was tried first: MLQ 15378, cancelled at about 200 iterations,
  artifacts kept.
  - Post-update KL per action was 33 at iteration 0 and 2.9 at 50–200.
  - 85–99% of ratios fell outside [0.8, 1.28].
  - Training reward fell from 0.106/0.142 to 0.089 and format from 0.97 to 0.90. On the same prompts, A held 0.13 and
    0.96.
  - The KL sums over 64 dimensions, so main's token-PPO scale does not carry over.
  - Chosen: 1e-5. The 1e-4 run's own KL extrapolates (as lr^2) to about 0.03, and the fp32 GPU ladder on A's state
    gives 0.019 at 1e-5.
- **Control at 1e-5: MLQ 15379** (`postraining/runs/ljepa_rl_think8_latent_clip_nokl_lr1e-5_frozen_v1_20261028`).
  - Iterations 200–500: post-update KL 0.032, 14% of ratios outside the band, 5.7% binding, training reward 0.150.
  - Dev deterministic at 500: 0.161 against A's 0.142. Paired C − A is +1.89 pp, CI95 [+1.22, +2.58].
- **Encoder unfrozen at the same 1e-5: MLQ 15380** (`..._clip_nokl_lr1e-5_enc_v1_20261028`), queued behind the
  control.

## Amendment: per-coordinate initial std, noise ablation (user priority, 2026-10-28)

- **Adopted defaults (user decision).** The higher-noise run, MLQ 15383, is the winner:
  - frozen encoder, `--thought-sigma 0.8`, i.e. component std 0.10;
  - completed at 10,500 iterations under the plateau cull;
  - best dev 23.42% deterministic and 23.04% sampled, both at 8,500; sealed 10.46% deterministic.
  - Its recipe is the common default for every later latent run: clip-higher 0.20/0.28, no KL control, penalty
    or lr feedback, `--actor-lr` 1e-5, initial component std 0.10.
- **Knob.** `--thought-sigma`, a vector-level magnitude whose per-coordinate std is thought_sigma / sqrt(k), is
  removed. `--initial-std` sets the std head's initial per-coordinate std directly. At k = 64,
  `--thought-sigma 0.8` is `--initial-std 0.1` (same bias, same `STD_BAND` cull, same critic-gate scale check).
  The policy contract records `initial_std` in place of `thought_sigma` and `component_std`.
- **Measured: the std head barely moves.** In 15383 the component std went from 0.100 to 0.0966 over 10,500
  iterations, with a log-std spread across states of 0.0025. So the initial std is, in practice, the exploration
  noise, and it is tested directly.
- **Run: `--initial-std 0.2`, matched to 15383.** Same parent, plan, seeds, K = 8, 64 x 16, frozen encoder,
  argmax frozen decoder, `--std-lr` 3e-4, bench every 500 with 256 per module, and the plateau cull (window
  4000, delta 0.005).
  - Success: its best dev deterministic accuracy beats 15383's 23.42%, judged with the paired CI on the fixed
    4,608-question panel.
  - Watch for: lower format/ended fractions (noisier answer latents) and the std-band cull.
  - Its winner's std then becomes the default for the encoder-unfrozen run, which is recreated from scratch
    (15380 stays held, configured for the obsolete setup).
- **Noise model unchanged.** The noise model stays the Euclidean, unsquashed diagonal Gaussian std head: no Beta,
  squashing or sphere.
- **Outcome.** MLQ 15390 (`--initial-std 0.2`) was cancelled at 3,000 iterations with dev deterministic 21.44%;
  15383 had 21.81% at the same point. No clear improvement, so 0.10 stays the default. The encoder-unfrozen run
  at 0.10 is MLQ 15391, from this snapshot.

## Amendment: MLQ 15392, encoder and decoder unfrozen, sampled-token joint estimator (user order, 2026-10-28)

- **Run.** Root launched it from the frozen `think_rl_initial_std_v1_20261028` source, so it uses F's estimator
  above: sampled tokens and the joint (z, token) ratio. The flags are `--train-encoder --train-decoder`, matched to
  MLQ 15391 in everything else: parent, plan, seed, K = 8, 64 x 16, initial std 0.10, `--actor-lr` 1e-5 (the
  prototypes' too), clip-higher 0.20/0.28, no KL control, bench every 500 at 256 per module, and the plateau cull.
- **First benches (deterministic dev, step 500 / 1000).** 15392 scored 15.56 / 17.99 against 15391's 17.32 / 19.79,
  on a paired panel with SE about 0.57 pp. Step 0 is identical (11.87).
  - Both groups move: `grad/decoder` about 0.12 every step, decoder displacement 2.9e-4 at step 1000, encoder 4.2e-4.
  - The pre-update joint ratio is exactly 1 and the replay gap about 1e-5.
  - Decoder entropy falls from 0.76 to 0.55, and `decoder_sample_not_argmax` from 26% to 19%.
- **Outcome (cancelled by the monitor after the step-5500 bench, `latest.pt` kept).** Det dev per bench, 15392 vs
  15391:

  | step | 15392 | 15391 |
  |---|---|---|
  | 1500 | 18.40 | 19.79 |
  | 2000 | 19.44 | 20.49 |
  | 2500 | 19.60 | 19.86 |
  | 3000 | 20.27 | 20.64 |
  | 3500 | 21.53 | 21.55 |
  | 4000 | 21.40 | 21.07 |
  | 4500 | 21.85 | 22.18 |
  | 5000 | 20.96 | 22.46 |
  | 5500 | 21.27 | 22.72 |

  Over 3000-5500 the mean is 21.21 against 21.77 (-0.6 pp). Training the decoder by the sampled-token estimator
  shows no gain over encoder-only, and probably a small loss. 15391 remains the common baseline.

## Amendment: the exact token marginal replaces the sampled-token estimator (2026-10-28, written before the runs)

This supersedes F's decoder estimator (the "F: decoder credit" item above) for every new run. F and MLQ 15392 keep
the estimator they ran with.

- **Why the sampled-token estimator is replaced.** On F's own state the sampled decode changed 8.85% of rewards and
  doubled the mixed groups. Its group advantage correlated only 0.17 with the argmax decode's. So most of the credit
  reaching the latent actions was token-draw noise. 15392's deficit against 15391 is consistent with that.
- **The estimator (`--reward marginal`).** z, not the token, is fed back, so the latents never depend on a drawn
  token. Given a row's answer latents, the token draws are independent, and the exact-match reward's expectation over
  them, E[R | z], is a forward pass over the gold answer's byte lattice (`marginal.py`). Every segmentation of the
  gold bytes counts, as `env.recoverable` admits.
  - Each training row runs its answer latents to the gold horizon, its byte count + 1 slots (or its window),
    whatever is decoded. Slots past that cannot change E[R | z].
  - The latent actions take the same clipped score estimator as 15391, with E[R | z] as the reward and the group
    mean as the baseline. No token ratio enters.
  - With `--train-decoder`, the prototypes take the exact gradient of the row mean of E[R | z] at the recorded
    latents (detached). It is an estimate of the same objective's gradient with no likelihood ratio: not
    straight-through, not SFT. The weight is the probability of spelling the gold answer, so a latent far from it
    gives no gradient. `--train-decoder` now requires `--reward marginal`.
  - `--mask-score` and the critic baselines are rejected: E[R | z] depends on every slot to the horizon, and the
    critics fit the argmax projection.
- **This is the group distance reward.** The reward is the sampled decoder's own probability of spelling the gold
  answer. It is built from the prototypes' relative geometry, softmax(-||z - c_v||^2 / 2), with the sequence's byte
  alignment and `</answer>` included. Its group mean is the baseline. It shapes only the answer latents, which the
  decoder reads. The thinking latents get credit only through the score estimator, never from token labels.
- **Telemetry.**
  - `reward/expected_exact_accuracy` is E[R], the training reward, with `reward/expected_within_group_std`.
  - `reward/sampled_draw_accuracy` grades one realized token draw.
  - `reward/mean`, `reward/exact_accuracy` and the other pool tags read the argmax projection: each row's argmax
    tokens up to the first `</answer>`. Its reward equals the argmax run's on the same draws, because a correct
    argmax decode ends within the horizon. Its ended, format and length tags count only the horizon's slots,
    where an argmax run would decode on to `max_answer`, so they are not comparable with 15391's.
  - `entropy/decoder_mean` is the sampled decoder's, frozen or trained.
  - `rollout_samples.html` shows those argmax projections: post hoc, not the policy's draws.
  - The bench's `policy_accuracy` samples tokens as the policy does.
  - The deterministic decision (mean latents, argmax) stays primary and is the comparison with 15391.
- **Tests.** E[R | z] is checked against:
  - full enumeration over token sequences, with alternative segmentations, short windows and the empty answer;
  - gradcheck;
  - Monte Carlo over draws graded by `parse_answer`/`grade`.

  Horizon rollouts keep the argmax run's Gaussian draws. Each trained group alone and both together receive
  gradient and move, nothing else moves, and a step raises E[R | z].
- **Runs, one change each.**
  - **H.** `--train-encoder --reward marginal`, decoder frozen, everything else = 15391. H − 15391 isolates the
    reward. It runs first.
  - **I.** H plus `--train-decoder`. I − H isolates prototype training under the exact gradient, and I − 15392
    isolates the estimator. It is queued only if H is healthy, and decided on H's first benches.
- **Predictions.** H's train E[R] starts below 15391's argmax accuracy: the sampled decoder misspells, as F's
  iteration 0 did. Its deterministic dev is within ±1.5 pp of 15391 at matched iterations, with a lower-variance
  advantage than 15392. The deterministic endpoint benefits only to the extent that maximizing E[R | z] concentrates
  the answer latents near their gold prototypes.

## Interim result: H (MLQ 15394) and the marginal default (user order, 2026-10-28)

- **H − 15391, paired deterministic dev** (module-stratified bootstrap CI95, 1,000 resamples):

  | iteration | 500 | 1,000 | 1,500 |
  |---|---|---|---|
  | H | 18.79 | 21.25 | 22.24 |
  | H − 15391 (pp) | +1.48 [+0.61, +2.37] | +1.45 [+0.56, +2.34] | +2.45 [+1.48, +3.43] |

  - Iteration 1's argmax reward equals 15391's exactly: same policy, same draws.
  - The training advantage std is 0.09 against 0.20.
  - Not isolated: the share of the gain from the reward's smoothness (no token-draw noise) against its partial credit for near-misses.
- **Default.** Per the user, `--reward` now defaults to `marginal` for the latent arm's score estimator and to `exact`
  otherwise. Runs that need the argmax support (`--mask-score`, the critic baselines) must pass `--reward exact`, and
  they are rejected otherwise. Every queued run states `--reward` explicitly.
- **Run I, next (supersedes the Q-baseline order).** `--train-encoder --train-decoder --reward marginal`, everything
  else = H. The prototypes take the exact gradient of the mean E[R | z] through the prototype softmax: no sampled
  token, ratio, straight-through or SFT term.
  - I − H isolates prototype training under the exact objective.
  - I − 15392 isolates the estimator, with the old sampled-token joint ratio as the comparison.
  - The user's order after I: MaxRL (arXiv 2602.02710v3), then the Q baseline (`--baseline q`, implemented and
    reviewed, not queued).
- **Predictions for I.** `grad/decoder` > 0 and decoder displacement growing from iteration 1. Its deterministic dev
  is within ±1 pp of H at matched iterations; a gain is possible but not expected. F's measurements suggest the
  prototypes barely limit the argmax decisions: median top-1 margin 4.4, and F's prototypes flipped 3.4% of tokens.

## Amendment: MaxRL on the exact marginal (user order; written before the run, 2026-10-28)

- **Run M.** MLQ 15400, after validation MLQ 15399, on the frozen `think_rl_maxrl_v1_20261028`. It is I's arguments plus
  `--objective maxrl`. M − I isolates the objective.
- **Estimator (`maxrl.py`).** MaxRL Algorithm 1 (arXiv 2602.02710v3) per prompt: sum_i (r_i / K − 1 / N) S_i if
  K > 0, else 0. It targets J_{N−1}, so N = 16 gives J_15. It is integrated exactly over the decoder's token draws
  given the one set of Gaussian latents, with no extra sampling.
  - Given z, r_i ~ Bernoulli(q_i) with q_i = E[R | z_i].
  - Actor coefficient a_i = q_i I_i − (1 − P0) / N, applied as N a_i on every action under `trajectory_mean`.
  - Decoder coefficient c_i = I_i − P0_−i / N, applied as −mean(N c_i E[R | z]_new) with c detached and z detached.
  - Here I_i = ∫_0^1 Π_{j≠i}(1 − q_j + q_j t) dt (Gauss-Legendre, ceil(N/2) nodes, exact),
    P0 = Π_j (1 − q_j), and P0_−i is the same product without j = i.
  - Binary rewards reduce exactly to Algorithm 1. It is not the ratio (q_i − q̄) / q̄: the paper's M.4 tries that ratio
    on continuous rewards without a finite-N theory.
  - Group baseline only. Any baseline inside the normalization would change the objective; a critic control variate
    comes later, outside it.
- **Tests.** Enumeration over every Bernoulli assignment for N = 3, 4, 5, 7, 16, including endpoints, all-0, all-1 and
  tiny q: errors ≤ 1e-14. Also tested:
  - the decoder coefficients against autograd of E[H_K − 1(K > 0) / N];
  - binary reduction, and N = 2 = the leave-one-out expected-reward gradient;
  - permutation equivariance;
  - the rl wiring as one objective (exact prototype gradient, zero-sum actor coefficients per group);
  - an end-to-end CUDA run with both groups moving.
- **Telemetry.** `maxrl/actor_coef_rms`, `maxrl/decoder_coef_mean`, `maxrl/any_success_mean` (mean P(K > 0 | z)) and
  `maxrl/zero_actor_group_fraction`, plus the usual gradients, displacements and KL.
- **Comparison limits.** The training reward `reward/expected_exact_accuracy` is the same quantity as I's. The
  objective differs, so M's train reward is not its objective. Deterministic dev is primary; sampled bench
  (policy_accuracy, pass@k) is reported separately.
- **Prediction.** M weights prompts by 1/p, which matters for low-p prompts and pass@k. Its det dev is within ±1.5 pp
  of I at matched iterations. Its pass@samples is at or above I's. No gain is asserted before the measurement.

## Result: M (MLQ 15400), cancelled at iteration ~3150 after the 3000 bench

Paired over the 4,608-question dev panel, with a module-stratified bootstrap (95%), in pp:

| iter | M − I det | M − I sampled | M − I pass@8 | M − H det | M − H sampled | M − H pass@8 |
|---|---|---|---|---|---|---|
| 500 | −0.85 [−1.54, −0.17] | −0.87 [−1.19, −0.55] | +1.02 [+0.30, +1.76] | −0.33 [−0.98, +0.33] | −0.65 [−0.96, −0.34] | +1.26 [+0.50, +2.00] |
| 1000 | +0.80 [−0.07, +1.63] | −0.75 [−1.22, −0.30] | +2.84 [+2.02, +3.67] | +0.00 [−0.87, +0.85] | −1.35 [−1.79, −0.92] | +1.97 [+1.15, +2.84] |
| 1500 | −0.56 [−1.45, +0.39] | −1.18 [−1.62, −0.75] | +1.19 [+0.37, +2.04] | −0.89 [−1.82, +0.07] | −1.32 [−1.79, −0.85] | +1.97 [+1.13, +2.82] |
| 2000 | +0.80 [−0.13, +1.78] | −0.55 [−1.02, −0.11] | +3.56 [+2.73, +4.43] | +1.37 [+0.41, +2.34] | −0.35 [−0.85, +0.14] | +3.91 [+2.99, +4.82] |
| 2500 | −0.82 [−1.74, +0.07] | −1.83 [−2.33, −1.32] | +1.24 [+0.39, +2.13] | −0.56 [−1.45, +0.30] | −1.39 [−1.88, −0.91] | +1.43 [+0.54, +2.34] |
| 3000 | −0.52 [−1.41, +0.35] | −1.52 [−2.02, −1.03] | +0.95 [+0.11, +1.78] | +0.04 [−0.87, +0.98] | −0.89 [−1.41, −0.36] | +2.50 [+1.58, +3.39] |

The pooled 1500–3000 differences average each question's difference over the four benches, then bootstrap questions:

| | det | sampled | pass@8 |
|---|---|---|---|
| M − I | −0.28 [−0.88, +0.31] | −1.27 [−1.61, −0.93] | +1.74 [+1.13, +2.33] |
| M − H | −0.01 [−0.65, +0.62] | −0.99 [−1.36, −0.63] | +2.45 [+1.81, +3.08] |

M's det / sampled / pass@8 was 22.53 / 20.24 / 37.57 at iteration 3000. All three runs start at 11.87 / 10.09 / 26.63.

- **The trade-off.** MaxRL's 1/p reweighting bought coverage: pass@8 is above I and H beyond the CI at every bench. It cost the sampled mean, which is below at every bench but one.
- **Det dev, the primary metric,** is tied: pooled within ±0.3 pp of both.
- **The 2000 bench was a high point.** Its det lead over H (+1.37) did not hold at 2500–3000.
- **The prediction held.** Det dev was within ±1.5 pp of I at every bench, and pass@8 was at or above I's.
- **Decision.** No gain on the primary metric, so the expected objective stays the default.
  - MaxRL remains the option when pass@k is the target.
  - The run was cut after the last bench matched to I (I ran to 3000), in favor of run Q.

## Amendment: the Q baseline on the exact marginal (user order; written before the run, 2026-10-28)

- **Run Q.** MLQ 15402, after validation MLQ 15401, on the frozen `think_rl_qbase_v1_20261028`. It is I's arguments plus
  `--baseline q`, on the expected objective. Q − I isolates the baseline.
  - MaxRL's normalization admits only the group baseline, so this run does not combine the two.
- **Critic.** `ActionQ`, the drill's critic: Q(s_t, ε_t) = c(s_t) + u(s_t)·ε_t, with ε = (z − μ)/σ, so E_π Q = c.
  - Its target is MSE on the training return E[R | z], with one AdamW step per iteration after the actor step.
  - The defaults are lr 1e-3 and width 256.
- **Baseline.** b_t = loo + α(c_t − c_0) + β(c_0 − loo).
  - (1, 1) is the drill's b_t = c_t, and (0, 0) is leave-one-out.
  - **Changed before the first run:** each group's (α, β) is now the least-squares fit on the batch's *other* groups, with schema `leave_one_group_out_least_squares/v1`.
    - Before, (α, β) came from EMA moments of earlier batches.
    - The critic takes a step every iteration, so the EMA weights lagged the critic the baseline uses.
    - A group's weights read none of its own rows, and other groups' rows are independent of its actions given the pre-batch critic, so the estimator stays unbiased.
    - The tests check exact invariance of a group's weights under its own rows' returns.
  - With the zero-init critic, α = 0 exactly, and β is the least-squares shrinkage of loo toward c_0 = 0.
- **Telemetry.**
  - The weights: `q/alpha`, `q/beta` (mean over groups) and their `_std`.
  - The fit: `q/variance_reduction` (overall and per think/answer region, against plain leave-one-out), `q/action_r2_heldout` (u·ε against c on the fresh batch, before the fit) and `q/mse_heldout`.
  - The optimizer: `q/adam_snr`.
- **Predictions.**
  - `q/variance_reduction` rises above 0 within the first few hundred iterations, and `q/action_r2_heldout` > 0 means the action term carries per-action credit.
  - Det dev is at or above I's at matched iterations. A gain beyond the paired CI is possible but not asserted.
  - If variance reduction stays near 0, the critic adds nothing over leave-one-out at 16 per group, and the run is cut at the 1500 bench.

## User decision: MaxRL is the default (2026-10-28)

The user made MaxRL the default for subsequent PG runs, citing gains on difficult problems and its trajectory, with the marginal + encoder + decoder recipe carried forward.

- **Source default (user correction: "default as in for the code").** In `rl.py`, `--objective` resolves to `maxrl` for the score estimator of both arms. The token arm's rewards are binary, which is Algorithm 1 exactly.
  - MaxRL takes the `group` baseline (N a_i) or `q` (the critic replaces only its level m_i).
  - The GRPO-style control is `--objective expected`: the group-mean baseline, no std normalization. It is explicit opt-in.
  - The `loo`, `value` and critic baselines and `--mask-score` require `--objective expected`. Without it, the parser errors rather than switching objectives silently.
  - The pathwise and SFT estimators resolve to `expected`, where MaxRL is not defined, and reject `--objective maxrl`.
  - Frozen run snapshots keep their own sources and contracts. A resume under a changed default is rejected by the contract's `objective` and source hashes.
- **Root's caveat.** At matched iteration 3000, M is 22.53 det / 20.24 sampled against I's 23.05 / 21.76. Aggregate superiority is not statistically established.

### Hard-problem breakdown supporting the decision (separate from the aggregate)

Difficulty strata come from the shared parent's iteration-0 bench. The parent's outcomes are identical across M, I and H, so the paired differences within a stratum are fair. Differences are pooled over the benches at 1500–3000, with a module-stratified bootstrap (95%), in pp: det | sampled | pass@8.

| base stratum (sampled mean of 8) | n | M − I | M − H |
|---|---|---|---|
| 0 successes | 3381 | −0.21 [−0.77, +0.37] \| −1.05 [−1.37, −0.73] \| +1.24 [+0.61, +1.87] | −0.07 \| −0.81 \| +2.00 [+1.27, +2.71] |
| hard-reachable (0, 0.25] | 641 | −1.33 [−3.39, +0.82] \| −1.06 [−2.18, +0.14] \| **+4.99 [+3.08, +7.02]** | −1.25 \| −0.83 \| **+5.50 [+3.32, +7.72]** |
| medium (0.25, 0.75) | 391 | +2.11 [−1.02, +5.31] \| −2.07 [−3.66, −0.40] \| +2.05 [+0.51, +3.64] | +3.26 \| −1.54 \| +3.01 |
| easy ≥ 0.75 | 195 | **−2.82 [−5.38, −0.13]** \| **−4.17 [−6.22, −2.28]** \| −1.03 [−2.69, +0.38] | −1.41 \| −3.54 \| −0.77 |

- **The gain.** MaxRL's gain is coverage on hard-but-reachable prompts: pass@8 is +5.0 pp against I.
  - Its single-sample accuracy there is not higher.
- **The cost.** MaxRL loses on easy prompts, as its 1/p weighting predicts: det −2.8 and sampled −4.2 against I.
- **Effectively zero.** 72.8% of dev questions have no success at the base, in det or in any of 8 samples. At iteration 3000 that is 62.0% for M, 63.3% for I and 64.8% for H. Of the base-zero questions, M reaches some success on 22.0%, I on 21.5% and H on 19.8%.
- **Modules.** Pass@8 gains on: `numbers__round_number` +8.6 [+5.0, +12.2], `comparison__kth_biggest` +6.0, `algebra__linear_2d` +4.8 (det +2.9 [+0.0, +5.8]) and `arithmetic__add_sub_multiple` +4.0.
  - Losses on: `numbers__place_value` det −3.3 [−5.1, −1.6] (the easiest module), `arithmetic__div` det −2.5, `numbers__gcd` sampled −4.3 and `arithmetic__mul` det −1.2.
- **Exploration.** Distinct answers among the 8 samples fall in every run, from 5.27 at the base. At 3000 they are 4.14 for M, 3.58 for I and 3.83 for H.
  - Decoder entropy falls from 0.81 to 0.38 (M), 0.32 (I) and 0.41 (H, frozen decoder).
  - The Gaussian std stays at 0.100 ± 0.002 in all three runs.
  - So the collapse runs through the answer distribution, not the thought noise, and MaxRL slows it.

## Amendment: the Q baseline under MaxRL (user order; written before the run, 2026-10-28)

- **Run MQ.** It is M's arguments plus `--baseline q`.
  - MaxRL is the default now, so MQ − M isolates the critic.
  - Run Q (MLQ 15402, expected objective) started before the decision and is cut once MQ is validated. Its early critic telemetry is reported with MQ's.
- **The estimator outside the normalization.** I_i and P0_−i do not depend on q_i, so N a_i = N c_i (q_i − m_i), with m_i = (1 − P0_−i) / (N c_i).
  - The weight N c_i ∈ [1, N − 1] and the level m_i are functions of the other rows only.
  - Algorithm 1 is therefore a weighted REINFORCE with its own leave-one-out level. For binary rewards with k other successes, m_i = (k + 1)/N, or 0 when k = 0.
  - The critic replaces only the level: A_{i,t} = N c_i (G_i − b_t), with b_t = m_i + α(c_t − c_0) + β(c_0 − m_i).
  - The weight, the decoder term −mean(N c_i E[R | z]) and the expected gradient remain Algorithm 1's. No critic term is ever subtracted from c_i.
- **Cross-fit.** (α, β) are fitted per group on the batch's other groups, by least squares weighted by (N c_i)². That minimizes the mean square of the advantage itself.
- **Tests.**
  - The identity, and the invariance of the weight and the level under the row's own q, both exact.
  - Zero weights equal N a_i exactly.
  - The weighted fit against `lstsq`.
  - A row's return enters its advantage only through N c_i q_i.
  - The CUDA resume test now runs MaxRL + q.
- **Predictions.**
  - `q/variance_reduction`, measured against N a_i, rises above 0 within a few hundred iterations.
  - MQ's det dev and pass@8 are at or above M's at matched iterations. A gain beyond the paired CI is not asserted.
  - If the variance reduction stays near 0, the run is cut at the 1500 bench.

## Result: Q (MLQ 15402, expected objective + q critic), cancelled after the 3000 bench

- **The critic failed its pre-registered health check.**
  - `q/variance_reduction` was 0.000–0.002 throughout, and `q/alpha` and `q/beta` stayed between 0.01 and 0.03.
  - `q/action_r2_heldout` stayed between −0.02 and −0.04, so u·ε hurts the held-out fit.
- **Diagnosis.**
  - The critic's c_0 learned only the batch mean. Its prompt error is 0.109, against 0.012 for leave-one-out at 16 per group.
  - Leave-one-out's 0.012 is mostly the irreducible per-latent variance of E[R | z], so even a perfect level estimate has little to remove.
  - c_t − c_0 varies (rms 0.16) but does not predict G − loo.
  - The drill's critic does not transfer to group-16 exact-marginal rewards.
- **Paired Q − I** (det / sampled / pass@8, pp):
  - Per bench at 500–3000, det: −0.02, +0.17, −0.59, −1.45, −0.85, −0.50.
  - Pooled over 1500–3000: det −0.85 [−1.28, −0.40], sampled −0.55 [−0.82, −0.27], pass@8 −0.55 [−1.01, −0.11].
- **Methodological consequence: the question bootstrap misses trajectory variance.**
  - Q and I differ by about 0.1% of the advantage's variance, and their RNG streams are identical. That makes Q − I effectively an A/A comparison, yet it is "significant" at −0.85 pp.
  - So the question-level paired bootstrap understates the uncertainty of single-seed run comparisons. Tiny update differences compound chaotically, and the CI measures only panel noise.
  - Every single-seed run comparison in this protocol (I − H, M − I, M − H) must be read against this A/A scale: about 0.5–1.5 pp per bench and about 0.9 pp pooled on det dev.
  - Measured against it, the following do not exceed the A/A scale: I − H (+0.27), M's pooled det tie, and its sampled deficit (−1.0 to −1.3).
  - M's pass@8 gain is about +1.7 pooled, and +5.0 on hard-but-reachable prompts. That is larger than the A/A pass@8 difference (−0.55 pooled), but it is still a single seed.
- **A/A calibration of the hard-problem strata.** Q − I is pooled over 1500–3000, det | sampled | pass@8:
  - 0 base successes: −0.39 \| −0.20 \| −0.52.
  - Hard-reachable: −1.09 \| −0.58 \| **+0.16 [−1.21, +1.56]**.
  - Medium: −1.85 \| −1.58 \| −1.28.
  - Easy: **−5.90 [−8.33, −3.59]** \| −4.42 \| −2.05.
  - MaxRL's hard-reachable pass@8 gain (+4.99 [+3.08, +7.02] against I) is far outside the A/A difference, so the user's hard-problem rationale survives the calibration.
  - MaxRL's easy-stratum loss (det −2.82) is smaller than the A/A's (−5.90). It is not distinguishable from trajectory noise, and the earlier "real cost" reading is withdrawn.

## Result: MQ (MLQ 15404, MaxRL + q critic), cancelled after the 3000 bench, and the 2 × 2 replicate analysis

- **The critic failed again.** MQ's critic failed exactly as Q's did.
  - `q/variance_reduction` averaged 0.0002 over the run.
  - The fixed `debug/cos_score_group` against plain MaxRL's N a_i averaged 0.9997, so MQ's step is MaxRL's step.
  - The pre-registered cut was at 1500. The run continued to the matched 3000 bench as a second A/A replicate, at about 7 minutes of GPU time.
- **A/A, MQ − M.** Det per bench at 1000–3000: +0.28, +0.46, −1.43, +1.32, +0.00, with the 2000 and 2500 benches each "significant". Pooled over 1500–3000: det +0.09 [−0.47, +0.60], sampled −0.28, pass@8 +0.02.
- **2 × 2.** MaxRL is {M, MQ} and expected is {I, Q}. Each pair's arms are near-identical estimators on the same seed. Differences are pooled over 1500–3000, with a module-stratified bootstrap over questions, in pp, det | sampled | pass@8:

| stratum | MaxRL − expected (2v2) | M − I | MQ − Q | A/A MQ − M | A/A Q − I |
|---|---|---|---|---|---|
| all (4608) | +0.19 \| **−1.14** \| **+2.02 [+1.51, +2.54]** | −0.28 \| −1.27 \| +1.74 | +0.66 \| −1.00 \| +2.31 | +0.09 \| −0.28 \| +0.02 | −0.85 \| −0.55 \| −0.55 |
| 0 base successes (3381) | −0.18 \| −1.17 \| +1.25 | −0.21 \| −1.05 \| +1.24 | −0.16 \| −1.28 \| +1.26 | −0.34 \| −0.43 \| −0.50 | −0.39 \| −0.20 \| −0.52 |
| hard-reachable (641) | +0.33 \| −0.75 \| **+5.73 [+3.98, +7.53]** | −1.33 \| −1.06 \| +4.99 | +1.99 \| −0.44 \| +6.47 | +2.22 \| +0.04 \| +1.64 | −1.09 \| −0.58 \| +0.16 |
| medium (391) | +2.97 \| −1.47 \| +3.23 | +2.11 \| −2.07 \| +2.05 | +3.84 \| −0.87 \| +4.41 | −0.13 \| −0.38 \| +1.09 | −1.85 \| −1.58 \| −1.28 |
| easy (195) | +0.58 \| −1.20 \| +0.77 | −2.82 \| −4.17 \| −1.03 | +3.97 \| +1.76 \| +2.56 | +0.90 \| +1.51 \| +1.54 | −5.90 \| −4.42 \| −2.05 |

- **Robust.** These hold in both cross pairs and exceed both A/A replicates:
  - MaxRL's pass@8 gain overall is +2.0. On hard-but-reachable prompts it is +5.7, against an A/A of at most 1.6. On base-zero prompts it is +1.25.
  - Its sampled pass@1 cost is about 1.1 pp, against A/A spreads of 0.3–0.55.
- **Not established.** Det dev overall is +0.19, a tie. Easy prompts are not established either, because the cross pairs disagree in sign.
- **Suggestive.** Medium det is +3.0, with cross pairs +2.1 and +3.8 against an A/A of up to −1.9.
- **Critic sequence.** The drill's q critic adds no variance reduction to either objective at group 16 with exact marginal rewards. No critic run follows without a new estimator.

## Result so far: N (MLQ 15408, MQ on PE NorMuon, matrix lr 1e-4, Adam 1e-5, WD 0)

- **Historical architecture control.** N runs from `think_rl_maxrl_qbase_normuon_v2_20261028`, which has `ActionQ` (a 256-wide MLP on the actor's detached states). It is not the corrected critic below.
- **Weight-decay confound.** MQ's value head had an implicit AdamW decay of 0.01, and N's is explicitly 0. The head was not useful in either run (variance reduction ≤ 0.001), but N − MQ is not a pure optimizer contrast.
- **Dev benches (greedy / sampled / pass@8), N vs MQ:**
  - 1000: 0.188 / 0.176 / 0.350 vs 0.215 / 0.183 / 0.367.
  - 1500: 0.203 / 0.189 / 0.366 vs 0.218 / 0.186 / 0.376.
  - 3000: 0.224 / 0.206 / 0.376 vs 0.225 / 0.200 / 0.382.
  - N then kept rising: 0.238 / 0.216 / 0.383 at 5000.
  - Early greedy lagged, beyond the A/A spread at 1000. Parity by 3000. No instability.
- **Measured optimizer differences** (root's audit):
  - The encoder moves 3.6× MQ's distance at 1500. The decoder prototypes stay on Adam by the interface rule and move as in MQ.
  - Median post-update KL is ~20% higher.
- **Momentum.** N's NorMuon momentum is a constant 0.95 from an empty buffer. Pretraining warms it up from 0.85 to 0.95 over 300 updates (`pretrain.py`). This is a recipe difference; it is not shown to be the cause of the early lag.

## Amendment: the critic on its own backbone (user correction; written before the run, 2026-10-28)

- **User correction.** "The critic should be a simple projection on a backbone initialized from and distinct from the actor." It supersedes `ActionQ`.
- **Critic** (`policy.BackboneQ`, schema `copied_actor_backbone_linear_q/v1`):
  - **Backbone.** A deep copy of the pretrained actor checkpoint (`--pretrain`, the actor's own initialization): `embed`, `encoder`, `encoder_proj`, `predictor_in`, `predictor`. All of it is trainable, and the unused heads are removed.
    - At construction, the run checks that every parameter and buffer equals the checkpoint's, and that no tensor shares storage with the checkpoint or the live actor. The contract records the checked count.
  - **Head.** A zero-init `Linear(D, 1 + k)`: Q(s_t, z_t) = c(s_t) + u(s_t)·ε_t, with ε_t the standardized noise the action was drawn with. E_π Q = c exactly.
    - Only c enters the baseline: MaxRL's level replacement b_t = m + α(c_t − c_0) + β(c_0 − m), with the same cross-fit weights, weight N c_i and decoder term. Raw Q is never subtracted.
  - **Own forward.** The critic's encoder recomputes the prompt latents from the tokens, once per group. Its predictor reads them and the recorded (detached) actions.
    - s_t is the causal column that produced μ_t, so it sees the prompt and earlier actions only, never z_t, gold or the future. The tests check this at atol 0.
  - **Fit.** One MSE step per iteration on the current batch's exact E[R | z], on the forward that served the baseline (values detached before use).
    - The actor gets no critic gradient, and the critic gets no actor gradient (CPU tests both ways).
  - **Optimizer.**
    - The backbone takes the actor's routing and rates: NorMuon at `--matrix-lr` on the hidden matrices, Adam at `--actor-lr` on the rest.
    - The head takes Adam at `--value-lr` 1e-3.
    - WD 0 throughout.
- **NorMuon momentum** (both actor and critic). Pretraining's linear warmup is restored: 0.85 at the first update to 0.95 at update 300, one update per iteration (`--matrix-momentum{,-start,-warmup}`, schema `linear_warmup_per_iteration/v1`).
  - **Provenance of the drill runs.** The drills the user recalled (MLQ 14165 etc.) used plain Polar Express Muon, not NorMuon.
    - Their recipe: constant momentum 0.95, no second moment, no rectangular scale, Muon:Adam lr ≈ 2.4, WD 0.
  - **Identical to the drills:** WD 0, constant lr, no warmup of the lr.
  - **Adapted from pretraining instead of the drills:** NorMuon, the momentum warmup and the 10× ratio. No drill run supports these.
- **Run C.** The run is N's arguments (M's recipe + `--baseline q --optimizer normuon --matrix-lr 1e-4`) with the new critic and the momentum warmup.
  - **Comparisons.**
    - C − N has two differences, the critic architecture and the momentum schedule. It is not a clean critic contrast.
    - The critic's own effect is read from its telemetry: `q/variance_reduction`, `q/action_r2_heldout`, `q/backbone_displacement`, and cos with plain MaxRL.
    - Accuracy is compared to N and M at matched benches, against the ±1.5 pp A/A spread.
  - **Prediction.** No accuracy claim. The critic is useful only if its variance reduction clearly exceeds ActionQ's ≤ 0.001.

## User decision: C (MLQ 15412) is the default recipe (2026-10-28)

- **Decision.** The user chose C as the winner and made its recipe the code default of `rl.py --arm latent --estimator score`. This is a user choice of recipe, not a measured causal attribution (below).
- **Recipe** (`rl.DEFAULT_RECIPE`; a bare invocation resolves to it, and `test_latent_jepa_default_recipe.py` checks that it equals 15412's queued flags):
  - Objective: MaxRL J_{N−1}, integrated over the decoder draws.
  - Baseline: `q`, the own-backbone critic (`BackboneQ`, a copy of the pretrained actor with a zero-init linear head). Its c replaces MaxRL's level m_i, with leave-one-group-out least-squares (α, β).
  - Reward: the exact marginal E[R | z] of the sampled prototype decoder.
  - Trained groups: the predictor, encoder (`embed`, `encoder`, `encoder_proj`) and decoder prototypes.
  - Surrogate: clipped (0.20 / 0.28), no KL trust region.
  - Optimizer: NorMuon (Polar Express) on the hidden matrices at 1e-4, AdamW 1e-5 on the rest (prototypes and interface layers included), std head AdamW 3e-4, q head AdamW 1e-3. The critic backbone takes the actor's routing and rates.
  - NorMuon momentum 0.85 → 0.95, linear over the first 300 updates (`linear_warmup_per_iteration/v1`).
  - WD 0 everywhere.
  - Initial std 0.1, 8 free thinking slots, 64 prompts × 16 rollouts per iteration.
- **Run-level settings, not part of the recipe.** Bench cadence, plan prefix (data order) and seeds. C ran with `--bench-every 500 --plan-prefix 768000`.
- **Overrides.** Every ablation flag still overrides. `--no-train-encoder`/`--no-train-decoder`, `--baseline group`, `--objective expected`, `--think-slots 0`, `--optimizer adamw` and `--kl-control` each change only what they name or imply:
  - `--reward exact` turns decoder training off.
  - `--kl-control` restores AdamW at 1e-4.
  - The answer-channel ablations (`--mask-score`, `--credit-region think`, the hindsight critic baselines) resolve every recipe value not named to the contract they were measured on (`rl.ABLATION_CONTRACT`): frozen encoder and decoder, expected objective, argmax reward, the group baseline (or the named critic), zero slots, AdamW alone.
- **Other estimators unchanged.** The token arm, SFT and pathwise keep their measured defaults (group, 0 slots, AdamW, trust region).
- **Dev benches (greedy / sampled / pass@8), C against M, MQ and N:**

| step | M (15400) | MQ (15404) | N (15408) | C (15412) |
|---|---|---|---|---|
| 1000 | .213/.183/.372 | .215/.183/.367 | .188/.176/.350 | .223/.193/.385 |
| 1500 | .214/.190/.375 | .218/.186/.376 | .203/.189/.366 | .224/.199/.380 |
| 2000 | .229/.199/.386 | .214/.192/.373 | .214/.191/.367 | .227/.203/.383 |
| 2500 | .218/.197/.378 | .231/.201/.385 | .214/.193/.378 | .229/.208/.391 |
| 3000 | .225/.202/.376 | .225/.200/.382 | .224/.206/.376 | .237/.215/.394 |
| 3500 | – | – | .232/.210/.379 | .247/.220/.399 |
| 4000 | – | – | .224/.212/.383 | .237/.219/.396 |

- **What the benches support.**
  - C − N greedy is +3.5 pp at 1000. That is beyond the ±1.5 pp A/A spread, so it removes N's early lag. From 1500 to 4000 it is +1.3 to +2.1 pp, at or just beyond the A/A spread at each bench.
  - Against M and MQ, greedy C − M runs +1.1, +1.1, −0.1, +1.1, +1.2 pp at 1000–3000, and C − MQ runs +0.8, +0.6, +1.3, −0.2, +1.2. Every difference is within the A/A spread. C's sampled accuracy is the highest of the four at every bench from 1000 on, by 0.4–1.0 pp over the next best run. No paired bootstrap has been run yet.
- **Causal claims, kept separate.**
  - C − N differs in two things, the critic architecture and the momentum warmup. The benches do not isolate either one.
  - The critic is measurably ineffective. At iteration 3838:
    - `q/variance_reduction` is 0.0001.
    - `q/action_r2_heldout` is −0.076 (think −0.070, answer −0.089).
    - `q/prompt_sq_err` is 0.064 against the leave-one-out level's 0.013.
    - |α|, |β| < 0.01, so the baseline is essentially MaxRL's own level.
  - So C's margin over N is more plausibly the warmup's, or optimizer-trajectory noise, than the critic's. This is untested: the default keeps the critic because the user chose C's recipe, not because the critic was shown to help.
  - The isolating contrast would be C with `--baseline group`.
- **Final (MLQ 15412, plateau-culled at 7500).** No dev greedy gain above 0.005 since the 3500 record (0.2470). The 6500 bench (0.2511) fell 0.0009 short of the threshold.
  - Dev greedy / sampled / pass@8 from 4500 to 7500: .233/.215/.392, .246/.225/.401, .248/.231/.400, .243/.230/.400, .251/.230/.405, .239/.222/.398, .242/.227/.400.
  - Sealed (once, at 7500): .1174 / .1036 / .2103.
  - M, MQ and N were cancelled before a sealed bench, so no sealed comparison exists.
  - The critic stayed ineffective throughout: held-out action R² was negative at every iteration, and |α|, |β| ≤ 0.01.
- **CUDA validation of the default** (MLQ 15413, snapshot `default_recipe_15412_v1_20261028`): 128 passed, including `test_default_recipe_runs_end_to_end`, the bare invocation run end to end.

## Amendment: Q(s, a) in place of the return, and its frozen probe (user steering, 2026-10-28; written before any run)

- **Requested estimator** (`--q-credit action_value`, opt-in; the default stays `control_variate`): the actor coefficient w (Q(s_t, a_t) − m), with MaxRL's w = N c_i and m_i (functions of the other rows only).
  - Q is the served, pre-fit, detached BackboneQ value.
  - The decoder term N c_i ∇q_i and the critic's target E[R | z] are unchanged.
- **Its expectation.** By Stein's lemma, under Q = c + u·ε:
  - The mean step is w (u/σ)·∇μ. The c − m part is zero-mean noise, and the std head's expected step is zero.
  - The bias is w E[(Q − Q^π) score].
  - A fresh, zero-head critic gives −w m on every action: no expected signal until u learns.
- **Blocker read from 15412.** u has never predicted G out of sample: held-out action R² was −0.11 to −0.08 at every iteration. No run follows until a frozen probe shows the action signal exists.
- **Probe** (`q_credit_probe.py`, MLQ 15415 after validation 15414; inputs pinned at `runs/ljepa_q_credit_probe_inputs_20261028/run15412_iter006000.pt`).
  - Data: 64 fresh batches of 64 × 16 from the run's plan past iteration 6000, unseen by the checkpoint. Nothing is fitted on them.
  - Credits compared: return (N a_i), action_value, action_advantage w(Q − c), control_variate, qprop and value_td.
    - qprop is w(G − Q)·score + w(u/σ)·∇μ, unbiased for any u.
    - value_td is w(c_{t+1} − c_t), with G after the last action.
  - Gradient statistics: U-statistic |E g|², SNR, cos(E g, E g_return) and ascent, with jackknife SEs, over the actor's and the std head's parameters.
  - Also: calibration, and head capacity (linear and MLP Q against their own V on the frozen critic states, held out by prompt).
  - **Built-in check.** The unbiased credits (control_variate, qprop) must have cos ≈ 1 with return. If they do not, the probe is not resolving the expected gradient.

## Result: action_value (MLQ 15416), cancelled after the 1500 bench

- **Benches**, greedy / sampled / pass@8, against the default recipe C (MLQ 15412) at the same iteration:

  | iteration | 15416 action_value | 15412 C |
  |---|---|---|
  | 500 | .1144 / .1028 / .2645 | .1968 / .1653 / .3535 |
  | 1000 | .1341 / .1119 / .2882 | .2231 / .1932 / .3850 |
  | 1500 | .1328 / .1164 / .2721 | .2242 / .1992 / .3798 |

- **Telemetry.** The critic's held-out action R² stayed at −0.10 to −0.12. The per-batch cosine with MaxRL's gradient was about 0.
  - That per-batch cosine does not show the expected gradients are orthogonal: probe 15415 left E g_return unresolved (|E g|² = 24 ± 51).
  - What 15415 does resolve: at least about 98% of action_value's expected step is critic error.
- **Why it stopped.** Root cancelled it at about iteration 1733. The stop rests on the measured underperformance. The run's checkpoint and reports are kept.

## Amendment: action_value after a 12-minute critic-only warmup (user order, 2026-10-28; written before the run)

- **Request.** Retry the exact w_i (Q(s, a) − m_i) run (`--q-credit action_value`, MLQ 15416's command) with about 720 s of wall-clock critic-only pretraining before any actor update (`--q-warmup-seconds 720`). The only change from 15416 is the warmup; the Q signature is unchanged (Q = c(s) + u(s)·ε, linear head, own backbone).
- **During the warmup, frozen:** actor, encoder, decoder and std head. The rollouts, critic forward, target and `q_step` are exactly the joint loop's:
  - fresh on-policy batches of 64 prompts × 16;
  - the target is the exact decoder marginal E[R | z];
  - one q_step per batch, with the backbone on PE NorMuon / Adam at the recipe's rates, WD 0;
  - the critic's NorMuon momentum warms over its own update count.
- **Prompts.** The warmup consumes the one-pass plan's first batches, each once. The actor's iteration it then reads plan batch (warmup batches + it), so joint RL never sees a warmup prompt.
  - Dev and sealed stay disjoint, as the plan excludes them. The critic never fits on them.
  - The warmup's rollouts use their own seed domain (5 << 60).
- **Transition.** When the time is spent, after the step in flight, `q_warmup.pt` (sha256-recorded) holds the critic and its optimizer states, and `q_warmup.json` records:
  - actual elapsed seconds, updates and unique prompts;
  - plan batches;
  - held-out diagnostics. Each batch's critic error before its own step is on unseen prompts: MSE of Q and c, action R² by region, prompt-value error and the leave-one-out reference.
  The warmup also checks the frozen modules are bit-identical. The joint run then carries the critic and its optimizers forward; the actor, matrix and std optimizers start fresh. Per-batch warmup telemetry goes to `q_warmup.jsonl` and TensorBoard `q_warmup/`.
- **Comparison.** Against 15416, same settings without the warmup, and C (15412), the default, at matched iterations. The default recipe stays C unless this run beats it on matched benches.
