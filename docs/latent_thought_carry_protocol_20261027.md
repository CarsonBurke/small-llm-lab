# Continuous latent thought on the token LM: protocol (2026-10-27)

Written before any run. It is a response to the user's direction (cagents
0b5635ff): treat latent thinking as the core thesis and test it decisively.

## Why the runs so far do not test latent thinking (checked)

- **No thinking slots.** Both 90k parents were pretrained with zero thinking
  slots (`"slots": 0` in their contracts). Their episodes are
  `question <think></think><answer> answer`.
- **The latent arm was answer-channel RL.** Every latent was pinned to one
  emitted token and decoded by a frozen prototype table. Exploring over it is
  continuous exploration of token choice. That is not multi-step internal
  computation.
- **The latent substrate starts far behind.** On the 4,608-prompt dev panel,
  before any RL:
  - the latent parent decides 20.99%, against the token parent's 38.69%;
  - on serial modules it is 0.0-4.7% (e.g. `arithmetic__add_sub_multiple`
    0.000 vs 0.098, `algebra__linear_2d` 0.004 vs 0.168).

  Its encoder sees a 3-token window, and its predictor reads only 64-d
  latents. Any thinking result built on it is confounded by the weaker reader.
- **Earlier latent work trained the writer by RL credit only.** NOTES v20-v28,
  the gated-delta memory and the latent channel all trained from stored,
  detached latents. Each found that RL credit never taught a fresh writer
  content (NOTES ~L157, L4019, L14496, L17738). The one positive result,
  +11 pp from carry under live ablation, was in-distribution. No GPU run here
  has trained continuous thoughts by backpropagation on the answer loss.

## The thesis, and why the architecture could beat token thinking

At matched inference compute, a transformer with L layers answering in one
position has L serial steps of computation. Pause slots add positions but
not depth: every slot is still L layers from the input. Token chain of
thought adds depth, but each step is squeezed through one sample from the
vocabulary, which:
- loses everything but the chosen token;
- needs traces to learn from;
- is not differentiable.

A continuous thought feeds a slot's full final hidden state (128-d, 16 bits
per coordinate) into the next slot. K slots then give K x L serial layers
with no quantization, and the whole chain is differentiable. So it can be
trained on the answer loss alone, which DeepMind's answer-only data
requires. Where the measured errors are serial, this is the computation the
model lacks. Examples are `arithmetic__mixed` at 5.5%, `add_sub_multiple`
9.8%, `div_remainder` 15.2%, `lcm` 14.5% and `linear_1d` 21.9%. Where the
model already succeeds, extra depth should not matter: `place_value` is
100% and `comparison__*` 62-76%.

Why this is a better test of the thesis than more answer-channel RL:
- The reader is the strongest model available (the token parent).
- The thought interface is the model's own state, not a frozen prototype
  table.
- The writer is trained by an exact, low-variance gradient (backpropagation
  through the chain) instead of likelihood-ratio credit, whose noise
  random-walked every earlier writer (NOTES L17370).
- The final hidden state at a slot carries no next-token target, so it is
  free to hold what later slots need. This answers the NOTES finding that a
  final layer trained for next-token prediction holds little task content
  (R^2 .16-.24, L17876).

That is the user's research thesis made concrete. These experiments decide
whether it holds here.

## Implementation (`postraining/latent_jepa/model.py`, `text.py`, `pretrain.py`, `thought_eval.py`)

- **Input rule.** In `TokenLM(thought="carry")`, a thinking slot's input is
  embed(slot) + C h, where h is the final-normed hidden state at the
  position before it and C is a dim x dim matrix. C is zero-initialized, so
  a fresh carry model equals its parent run with pause slots, exactly
  (tested).
- **Training.** The full-sequence forward resolves a K-slot chain in K extra
  parallel passes. It is exact after K (tested), and the loss
  backpropagates through all of it. The slot is never an output: its logit
  is masked, since emitting one would start an unresolved chain.
- **Free run.** It runs the chain one slot at a time through the KV cache,
  and equals greedy decoding of the full forward (tested).
- **Ablations.** `zero` feeds no state, which is exactly the pause input.
  `foreign` feeds another prompt's chain state at the same slot.
- **Continuation.** `pretrain.py --init` continues a finished token checkpoint
  on the same corpus (only the slot count may differ), with fresh
  optimizers. The parent's SHA-256 goes into the contract.

## Runs

All three continue `ljepa_bpe_token_l6_90k_v1_20261026/final.pt` on the same
corpus and mixture (`dm_fraction` 0.4, gradable weight 2) for 20,000 steps.
Shared settings:
- batch 256, NorMuon at 3e-3 and AdamW at 3e-4 (0.3x the parent's peaks);
- 500 warmup steps, then cosine to 0.1x;
- seed 1, deterministic, CUDA graphs;
- the same steps and data order.

| arm | slots | thought |
|---|---|---|
| `none` | 0 | none (the continued token model) |
| `pause` | 8 | none (8 pause slots) |
| `carry` | 8 | carry |

Inference compute is equal for `pause` and `carry`: each slot runs once,
with one extra 128 x 128 matrix product. Training compute is not: `carry`
runs 9 forwards per step. This is reported and not hidden. If `carry` wins,
a control that gives `pause` 9x the steps decides whether it was training
compute.

**Evaluation (`thought_eval.py`).**
- Greedy decisions on one fixed dev panel: 256 per module from the
  gradable modules, among prompts that fit at 16 slots.
- Checkpoints: the parent, `none`, `pause` and `carry`.
- Slot counts: 0, 2, 4, 8 and 16.
- `carry` is also run under the `zero` and `foreign` ablations.
- The panel is never used for selection, and the sealed split is not touched.

**Endpoint.** The paired change from `pause` to `carry` at K = 8, with a
module-stratified bootstrap CI95, overall and per module.

## Predictions (before the runs)

- **`none` vs parent:** +1 to +3 pp (more training at a lower learning rate).
- **`pause` vs `none`:** -1 to +2 pp. Positions without depth add little.
- **`carry` vs `pause` at K = 8:** the gain I expect is +3 to +10 pp, with
  my probabilities:
  - CI95 above 0 and the gain at least 2 pp: ~55%;
  - at least 5 pp: ~30%;
  - no measurable gain: ~40%.
- **Where the gain falls:** mostly on the serial modules (`arithmetic__mixed`,
  `add_sub_multiple`, `mul_div_multiple`, `div_remainder`, `lcm`, `gcd`,
  `algebra__linear_*`, `sequence_next_term`). About 0 on `place_value`,
  `round_number` and `comparison__*`.
- **If the gain is real computation:**
  - the `zero` ablation falls to the pause level or below;
  - `foreign` falls further than `zero`, because a wrong thought misleads;
  - accuracy rises from K = 0 to K = 8.

## Falsification and failure diagnostics

- **`carry` within noise of `pause`, and `zero` ≈ `carry`.** The chain is not
  used. Check whether C grew (`carry_norm`) with no effect: growth under
  fixed-norm steps is not evidence (NOTES L17600). Then the writer did not
  learn, despite an exact gradient. That would be strong negative evidence
  for this form, on this data and model, but not a general ceiling: the
  model is small (6 x 128) and the data has no traces.
- **`carry` > `pause` but `foreign` ≈ `carry`.** The chain carries
  prompt-independent content, such as a learned bias or extra depth of a
  generic kind. Interesting, but not reasoning about the problem.
- **Gains only on solved modules, or val CE worse on web text.** The general
  capability cost must be reported: `val/` and `paired/` bpb by region,
  against `none`.
- **Unstable training** (loss spikes or a blown-up `carry_norm`). The loop gain
  through C is unbounded. Report it. Do not clamp it away.

## What follows

- **If `carry` wins:** main-aligned RL. The thought action is
  z = C h + sigma(h) eps, with a state-dependent diagonal Gaussian and one
  draw per slot. Answer tokens are categorical at T = 1, with 16 attempts per
  prompt and group-baseline score credit. It runs against the `pause`
  model's token RL on the same prompts. The thoughts are then trained both
  by backpropagation (SFT) and by return.
- **If `carry` loses:** the cheapest informative next tests are:
  - a larger K, with a curriculum from K = 2 up;
  - carry from a middle layer;
  - a task where token answers are provably insufficient in one pass.

  The aligned answer-channel RL runs (MLQ15258/15259) stand as their own
  result. They are labeled answer-channel RL, not latent thinking.

## Amendment, 2026-10-28 (before any run)

The previous lead's session closed before submission. An independent red
team then reviewed the design and code. Its findings changed the plan as
follows. Nothing has been trained or evaluated under this protocol yet.

**Changes to the runs:**
- **Slot counts are sampled.** `pause` and `carry` train with
  `--slot-sampling mixed`: half the training episodes hold K = 8, and the
  rest draw K uniformly from 0 to 7. Held-out episodes hold 8.
  - With a fixed K = 8, only K = 8 is in distribution. The prediction
    "accuracy rises from K = 0 to K = 8" then cannot separate carry from
    pause.
  - With sampling, the slot-count curve is in distribution for both arms.
    Pause should stay roughly flat in K. Carry should rise if the chain
    computes.
  - Sampling also acts as an implicit curriculum. The mixture keeps the
    full chain in more than half the episodes. Under pure uniform sampling
    over 0..8, slot 8 would train in only 1/9 of them, which a second
    review flagged as a cost to the endpoint's power.
  - `passes` stays 8, which is exact for every K up to 8.
- **Pause and carry differ only in what a slot reads.** The slot logit is
  now masked whenever slots exist. Before, only carry masked it. Under
  pause, the tied slot embedding was taking output push-down gradient.
- **A new control, `carry_detached`.** It is the same chain, with the
  gradient cut at every carried state. C and each slot still learn to read,
  but no position is trained to write for a later slot. It replaces the
  9x-steps control, which would have mixed in twice the parent's data and
  update count. It is queued only if `carry` beats `pause`; otherwise it
  has nothing to explain.
- **The paired panel is matched.** It selects dev episodes that fit at 16
  slots (`PANEL_SLOTS`), the same text in every arm. `val/` is packed per
  arm and is not a cross-arm comparison. The parent's logged `paired/`
  came from the old panel, so it is not comparable either. The in-run
  `bench/` panel filters at each arm's own slot count, so `none`'s differs
  from the slot arms'. The cross-arm accuracy comparison is
  `thought_eval` only.
- **Data order.** `pause` and `carry` see an identical stream. `none` sees
  the same mixture, but its draws differ from the second chunk on, because
  slot sampling consumes the generator.
- **The masked slot logit is the dtype's minimum, not -inf.** Its
  probability is still exactly 0. Entropy and KL consumers (the RL trust
  region, telemetry) would otherwise compute 0 * -inf = NaN.

**Changes to the evaluation (`thought_eval.py`, schema v2):**
- The corpus check ignores `slots`, `slot_sampling` and `seed`. This was a
  blocker: the parent's corpus seed is 1 and the arms' is 2.
- Rollouts run under bf16 autocast, the training precision.
- Ablations:
  - `zero`: off-distribution for C, since C·h has a nonzero mean.
  - `mean`: the panel's mean clean-chain state at each slot, i.e. the
    chain's prompt-independent content.
  - `foreign`: the previous prompt's **clean** chain state at each slot.
    Before this fix, the foreign chain compounded on itself. The panel is
    sorted by module, so the previous prompt is mostly from the same module.
- `chain/` telemetry: successive-slot cosine (a fixed-point chain adds no
  serial computation) and ‖C h‖ / ‖embed(slot)‖.
- Training logs `carry_grad_norm`.

**Deferred, eval-only, if carry beats pause:**
- prefix truncation: clean states up to slot j, then the mean;
- slot-order shuffle.

Both tell iteration apart from generic extra depth. **If carry does not beat
pause:** the serial `SumTask` (one pass provably too little) is the positive
control that decides whether the mechanism can train at all.

**Endpoint:** unchanged. It is the paired `carry - pause` difference at K = 8,
with a module-stratified bootstrap CI95. The secondary endpoint is the
matched `paired/bpb_dm_answer` (teacher-forced, lower variance).

**Interpreting the results:**
- Each arm has one training seed, so the CI covers panel sampling only.
  If |carry - pause| at K = 8 is under 3 pp, a second seed of both is
  required before any claim.
- A win supports "latent beats pause at matched inference compute". It does
  not support "beats token chain of thought": these data have no traces,
  so there is no token-CoT arm.
- The 20k continuation steps are matched across arms. They resample the
  parent's corpus with replacement, as its 90k steps already did: about 3x
  over the web stream and about 7x over DeepMind train. This is a
  pretraining-stage continuation, not an RL plan, so the RL one-use plans
  are untouched.

**Added predictions (before the runs):**
- `pause`, K curve: within ±1.5 pp from K = 2 to K = 8. K = 0 may differ
  slightly in either direction.
- `carry`, if it computes:
  - accuracy at K = 8 exceeds accuracy at K = 2 by at least 2 pp;
  - ablations at K = 8 order as `foreign` < `mean` ≤ `zero` < clean.
- If `mean` ≈ clean while `foreign` < clean, the chain carries a small
  amount of prompt-specific content on top of a large generic bias. That
  counts as weak evidence.
- Successive-slot cosine above 0.99 at every slot means the chain is at a
  fixed point. Then any carry gain is extra generic depth, not iteration.

## Status, 2026-10-28 (replacement lead)

- The source is frozen at
  `.worktrees/latent-jepa-frozen/thought_carry_v1_20261028/`, with
  `SHA256SUMS`. It matches this worktree's `postraining/latent_jepa/`.
- Queued through mlq at priority 1, one at a time. Each arm continues
  `ljepa_bpe_token_l6_90k_v1_20261026/final.pt` for 20k steps with
  `--lr 3e-4 --matrix-lr 3e-3 --warmup 500 --seed 1 --cuda-graphs`:

  | job | run | settings |
  |---|---|---|
  | 15328 | `ljepa_thought_carry8mixed_20k_v1_20261028` | `--think-slots 8 --slot-sampling mixed --thought carry` |
  | 15329 | `ljepa_thought_pause8mixed_20k_v1_20261028` | `--think-slots 8 --slot-sampling mixed` |
  | 15330 | `ljepa_thought_none_20k_v1_20261028` | `--think-slots 0` |
  | 15331 | `ljepa_thought_eval_v1_20261028` | runs after all three succeed: none, pause, carry and parent at K = 0, 2, 4, 8, 16, with the carry ablations |

- Analysis after job 15331:

  ```sh
  python scripts/analyze_latent_jepa_thought.py \
    --eval postraining/runs/ljepa_thought_eval_v1_20261028 \
    --pretrain none=... --pretrain pause=... --pretrain carry=... \
    --out postraining/runs/ljepa_thought_analysis_v1_20261028
  ```

- Next steps depend on the result:
  - **Carry wins:** queue `carry_detached` on the same settings, and run
    the prefix-truncation and shuffle ablations.
  - **|carry - pause| < 3 pp:** run a second seed of both.
  - **Carry loses:** run the SumTask positive control.
- `rl.py:token_logits` now resolves a carry model's slot chain. The free
  run's greedy tokens are its argmax (tested). Before the fix it refused
  with "needs passes". The frozen source predates this fix and does not
  need it.

## Results, 2026-10-28 (jobs 15328-15331)

The full report is
`postraining/runs/ljepa_thought_analysis_v1_20261028/report.md`. All runs
use one 4,608-prompt dev panel, greedy decoding and bf16. The CI95 values
are module-stratified prompt bootstraps.

- **Endpoint: null.** Carry K=8 scores 38.93% and pause K=8 38.80%, a
  difference of +0.13 pp [-0.52, +0.78] (121 prompts better, 115 worse).
  The interval rules out the pre-registered +2 pp. Teacher-forced
  `paired/bpb_dm_answer` agrees: carry 0.8731 vs pause 0.8751.
- **The slot-count curves are identical.** Carry's K=8 vs K=2 is +0.48
  [-0.13, +1.11] and pause's is +0.35 [-0.26, +0.95]. Carry falls further
  at the out-of-distribution K=16 (-2.58 vs -1.09).
- **The chain carries generic content, not problem content.** At K=8:
  - `foreign` (another prompt's clean chain): -0.56 [-1.13, +0.00];
  - `mean` (the panel's mean chain): -1.24 [-1.91, -0.56];
  - `zero`: -17.8. This drop is not evidence of use. C·h is 11-13x the
    slot embedding's norm, so removing it puts the model far off
    distribution.

  The model leans on the carried input's prompt-independent component. A
  wrong problem's thought costs at most about half a point.
- **Telemetry:** successive-slot cosine runs 0.36, 0.72, 0.90, 0.95 ... and
  reaches 0.976 by slot 7. The chain converges toward a fixed point within
  about 4 slots, so later slots add almost no new state.
- **Per module** (18 tests, uncorrected): `numbers__div_remainder` +4.7
  [+1.6, +7.8], `arithmetic__mixed` -2.7 [-5.5, -0.4], `lcm` -1.6. This is
  what multiple comparisons should produce under the null, and the serial
  modules show no pattern.
- **Slots cost accuracy against `none`, the continued token model:**
  - `none` K=0 scores 40.06%, versus the parent's 38.09% under the same
    evaluation;
  - pause K=8 is -1.26 [-2.08, -0.43] versus `none`, and carry K=8 is
    -1.13 [-1.95, -0.33].
  - A likely contributor (inferred, not tested): slots take up row space,
    so the slot arms trained on 14% fewer DeepMind episodes per step
    (234 vs 274).
  - Even matched, the slot arms do not reach `none`. The strong token
    baseline stays ahead.

**Verdict against the predictions:** the falsification branch "carry within
noise of pause, and the chain carries prompt-independent content". On this
data and model (6 x 128, answer-only DeepMind, 20k steps), backpropagation
through an 8-slot hidden-state chain did not teach the writer
problem-specific content. This is strong negative evidence for this form at
this scale, not a general ceiling.

The amendment called for a second seed whenever |carry - pause| < 3 pp. It
is not run. That rule protects a claimed win, and none is claimed. The
within-model ablations, which do not depend on the seed, already show the
chain carries almost nothing specific to the prompt.

**Next (pre-registered branch):** a positive control on a task where one
pass is provably too little, to decide whether the mechanism can learn
iterative content at all at this scale.

## Positive control: iterated cycle lookup (pre-registered 2026-10-28)

**Task.** `build_iterate_corpus.py`, written to `data/datasets/latent_iterate_v2`:
- f is a random single 12-cycle on `a..l`, written as f(a)..f(l);
- each problem gives a start x and a hop count n, uniform on 1..11;
- the answer is f^n(x). Chance is 1/11 at every n.
- There are 8M train problems and 33k each for dev and sealed, unique by
  question.

A red team rejected the v1 corpus (`latent_iterate_v1`, unused). Its random
permutations have short cycles, so "answer x" scored 17-58% at large n.

**Common setup:**
- trained from scratch;
- 6 x 128 or shallower, byte vocabulary, 40k steps, the parent's recipe;
- `--dm-fraction 1`;
- `--row-episodes 3`, so every arm sees exactly 3 episodes per row and
  exposure matches, the confound in the DeepMind runs;
- `--score answer`: only the answer span is trained; the question bytes are
  irreducible noise.

**Stage 1, a depth gate (jobs 15336-15338).** `none` at L = 2, 4 and 6
layers. Decision rule, fixed before the results:
- **L = 6 is ≥ 90% at every n.** The table-composing shortcut was learned.
  Use the smallest L that shows a frontier.
- **Even L = 6 is near chance at n = 2.** Answer-only learning failed, not
  depth. Redesign with a curriculum before any slot arm.
- **Otherwise:** choose the L with the clearest frontier: above 80% at
  small n, falling toward chance at large n.

**Stage 2.** `pause` and `carry` at the chosen L, with 8 slots, mixed
sampling and the same 40k steps. Then `thought_eval` at K = 0, 2, 4, 8 with
the ablations, and the analysis by hop count.

**Predictions:**
- **If the mechanism can learn iterative content:**
  - carry's accuracy at large n rises with K, extending the frontier by
    roughly K x (hops per pass);
  - `foreign` drops far below clean;
  - successive-slot cosine stays well below 1.
- **Pause should not move the frontier.** Its slots add positions, not
  depth.
- **If carry ≈ pause here too:** BPTT from the answer alone does not
  discover iterative latent content at this scale. The next arm is then a
  supervised carry (an auxiliary head predicting f^j(x) at slot j), to
  separate "cannot represent" from "cannot discover".

### Stage 1 result (jobs 15336-15338)

These are the in-run dev bench at 40k steps, 32 prompts per hop count, so
read them coarsely.

| hops n | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| none L=2 | .19 | .19 | .12 | .12 | .12 | .09 | .09 | .09 | .06 | .66 | 1.00 |
| none L=4 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| none L=6 | 1 | 1 | .62 | .62 | .75 | .97 | 1 | .94 | 1 | 1 | 1 |

- **A design flaw, mine, missed by the review.** f is a 12-cycle, so
  f^n = f^-(12-n). Hop n is as deep as min(n, 12 - n), never more than 6.
  Hop 11 is a single inverse lookup (find x in the table string), and it is
  easier than one forward lookup.
- **L = 4 learns the table-composing shortcut.** It is perfect from 30k
  steps on.
- **L = 6 trails L = 4.** It is still climbing at 40k. That is
  optimization, not capacity.
- **L = 2 shows a frontier,** at about one inverse hop.
- **Per the rule, stage 2 runs at L = 2.**
  - Pause and carry use 8 slots, mixed sampling and 40k steps:
    - jobs 15342 (carry) and 15343 (pause), at mlq priority 0, below any
      RL work;
    - evaluation 15344: 512 prompts per hop count, at K = 0, 2, 4 and 8,
      with none L = 2 and none L = 4 as references.
  - Carry at L = 2 with K = 8 has about 18 serial layers. Four are known
    to be enough.
  - Success for the mechanism: carry at K = 8 approaches none L = 4 on
    effective depth ≥ 2, i.e. n in 2..10, while pause stays near none
    L = 2.
- **Stopping rule (per the user, 2026-10-28):** this pair ends the
  synthetic control. There is no supervised-carry arm and no further
  synthetic task without the user's request.
