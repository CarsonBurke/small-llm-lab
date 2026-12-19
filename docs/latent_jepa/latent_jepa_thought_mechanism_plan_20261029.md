# Latent-JEPA thought mechanism study: plan and hypothesis ledger (2026-10-29)

Branch `ljepa-mech-20261029` (from `c717d39`, the sigma-pathwise branch).
Scope: what, mechanistically, the K = 8 free Gaussian thought latents of the
latent-JEPA RL policy compute, per task family, with exact-counterfactual
causal tests. No training runs. All GPU work goes through `mlq` from frozen
snapshots at priority 9.

## 1. System under study (verified in code)

- `LatentModel` (`postraining/latent_jepa/model.py`): 2.47M parameters, dim
  128, 4 heads. Windowed encoder (w = 3, 2 layers), 4-layer causal predictor
  over latents, latent dim 64, BPE vocab 2048 with single-digit tokens, max_len
  128. The encoder sees only 3 tokens, so **the predictor is the only place
  where the question is combined**. Any prompt-level computation lives in the
  predictor's states over question positions.
- Episode (`text.prompt_ids`): `<eot> question <think> <slot>*8 </think>
  <answer>`, then the answer latents. The forced latents (question tokens and
  closers) are encodings of the slot-free prompt. The slots' columns hold the
  policy's thoughts.
- Thought s (`text.episode_rollout`, think path) is z_s = mu(h) + sigma(h)·eps.
  - h is the final-norm predictor state at the column before slot s. For s = 0
    that column is `<think>`; for s ≥ 1 it is slot s−1.
  - z_s is fed at slot s's column and never decoded.
  - sigma is `policy.ThoughtStd`, with an initial value of 0.1 per coordinate.
- **Answer pathway.** The state at the last slot column feeds nothing directly:
  the next input is the forced `</think>` encoding. So thoughts can reach the
  answer **only through attention** to the slots' K/V entries, at the closers
  and answer positions. The thought→thought recurrence (z_{s+1} drawn from the
  state that just consumed z_s) shapes only the later thoughts. This makes the
  recurrence-versus-scratchpad question (H-KV below) well posed.
- Answer latents are mu_j (+ noise when sampled), fed back as latents, not as
  tokens. Decoding is by prototypes, logits_v = z·c_v − ½‖c_v‖².
  - RL checkpoints draw the token categorically; the deterministic run uses
    argmax.
  - Fed-back latents never depend on the decoded token, so under mean answer
    latents **the answer chain is a deterministic function of the thoughts**.
  - The log-probability of any candidate answer string is therefore
    Σ_j log softmax(decoder(mu_j))[c_j], read exactly off one horizon run. This
    is the COCONUT "value" readout (§4.3 / Fig. 5), here exact rather than a
    product over sampled tokens.
- Teacher-forced policy: `rl.latent_policy(actor, std_head, ro, states=True)`.
  The incremental cached rollout and a full forward over `[prompt, completion]`
  with `padded_layout` agree, so states can be captured in one traced forward
  pass. Parity is asserted at run time (§6).

### Checkpoints

| label | path | iter | notes |
|---|---|---|---|
| `parent` | `ljepa_bpe_latent_w3_v11recipe_90k_v1_20261026/final.pt` (sha c831299b…) | 0 | ThoughtStd zero-init at 0.1, think 8 |
| `r15412_i7500` | `…maxrl_backboneq_normuon_mwarm_v1_20261028/latest.pt` (sha 78253d62…) | 7500 | culled; final.pt also exists |
| `r15438_i12000` | `…maxrl_group_nocritic_normuon_mwarm_v1_20261029/latest.pt` (sha 089da5a5…) | 12000 | |
| `r15482_i1500` | byte copy `ljepa_mech_inputs_20261029/r15482_latest_iter1500.pt` of `…stdpathwise…/latest.pt` | 1500 | **historical, retired estimator, iteration 1500** (sigma-pathwise is retired by the no-BPTT rule); descriptive only, excluded from every primary contrast |

**No early or mid checkpoints exist for these runs.**
- `rl.py` overwrites `latest.pt` at every bench (every 500 iterations) and
  writes `final.pt` once. Weight-space trajectories therefore cannot be
  measured for 15412 or 15438, and no such trajectory will be fabricated.
- **What does exist:** `outcomes_dev_iter{0,500,…}.jsonl`, the per-prompt
  deterministic and 8-sample answers on the fixed 4608-prompt bench panel every
  500 iterations (25 time points for 15438, 16 for 15412). These support a
  *behavioural* trajectory (§4.0). It is answer-level only, not mechanistic.
- **Proposal for future runs:** `rl.py --milestone-iters 250,500,1000,2000,4000,8000,16000,…`
  (log-spaced).
  - At those benches it would additionally write an immutable
    `milestone_iter{N}.pt` (actor, thought_std and decoder state, no optimizer
    state: about 20 MB each, about 0.2 GB per run) with its `.sha256`, recorded
    in `metrics.jsonl`.
  - It is a 15-line change at the `run.save(latest_state(), "latest.pt")` bench
    site. The lead approved it as a proposal and will route it to the perf
    branch owner. This study does not touch `rl.py`.
- 15482 is **historical, retired estimator, iteration 1500**. It is not an
  early point of 15438, and it is excluded from every primary contrast.
  Mechanism claims about the default recipe rest on parent against
  15412/15438 only.

## 2. Known facts and what they constrain

These come from the think-necessity v2 eval on the dev panel
(`postraining/runs/think_necessity_v2_parent_15412_15438_20261029`).
- RL raised deterministic accuracy from 11.9% to 26.0%. The parent *without*
  slots scores 21.0%.
- With RL, foreign thoughts cost about 3.6 pp and a constant panel-mean thought
  about 1.6 pp.
- Slots 0 and 1 decode to one constant token. Slots 3–6 carry most of the
  per-slot effect. The within-prototype residual carries about 1.4 pp beyond
  token identity.

Recomputed per module from that summary (r15438, deterministic, the difference
from control):

| module | ctl acc (bench iter 12000) | foreign | no_think | residual_swap |
|---|---|---|---|---|
| numbers__place_value | 0.996 | −0.250 | −0.441 | −0.328 |
| comparison__sort | 0.344 | −0.168 | −0.137 | −0.184 |
| numbers__round_number | 0.406 | 0.000 | −0.051 | −0.098 |
| arithmetic__div | 0.363 | −0.070 | −0.023 | −0.086 |
| arithmetic__add_or_sub | 0.164 | −0.039 | −0.016 | −0.070 |
| comparison__closest | 0.465 | −0.012 | −0.102 | −0.051 |
| comparison__kth_biggest | 0.387 | −0.023 | −0.051 | −0.059 |
| comparison__pair | 0.547 | −0.012 | +0.008 | −0.059 |
| numbers__gcd | 0.309 | −0.016 | −0.070 | −0.023 |
| arithmetic__add_sub_multiple | 0.074 | −0.020 | −0.012 | 0.000 |
| algebra__linear_1d | 0.137 | −0.012 | 0.000 | +0.004 |
| algebra__linear_2d | 0.117 | 0.000 | −0.043 | −0.020 |
| numbers__div_remainder | 0.035 | −0.004 | −0.012 | −0.008 |

**Consequence for the design.**
- The thought dependence is concentrated in place_value and sort, with smaller
  effects in round_number, div, add_or_sub, closest, kth_biggest, pair and gcd.
- For the families the brief names first (add_sub_multiple, linear_1d/2d,
  div_remainder), accuracy is 3.5–14% and thought ablations are null within CI.
- An exact-counterfactual causal test needs a recipient that the clean policy
  answers correctly, and a variable whose swap changes the answer. Those four
  families have little power for it: roughly 9–35 correct recipients per 256
  prompts, and no measured thought dependence.
- They stay in the study as **representation-only** questions: is the
  intermediate encoded even though it is unused? Behavioural partial-
  computation checks run on them too. Their causal rows in the ledger are
  pre-registered as "underpowered unless the probe shows a used code". The
  primary causal families are place_value, sort, pair, round_number, kth_biggest
  and closest, plus div and add_or_sub for sign and carry.

Quick behavioural evidence (CPU, bench outcomes of 15438; a motivation, not a
result):
- place_value wrong answers are almost all the digit **one position off** from
  the asked place: off-by-±1 in 54 of 90 errors at iter 0, and 1 error at iter
  12000. That is the signature of positional pointer arithmetic, not a guess.
- sort errors are dominated by duplicated elements and wrong lengths
  (duplicates in 83 of 168 wrong answers at iter 12000). That is the signature
  of failed elimination of an already-emitted candidate.
- add_or_sub wrong answers frequently copy an operand: 90 of 214 wrong answers
  at iter 12000.

## 3. Methodology from the papers: what was measured and what is analogy

- **COCONUT §4 (2412.06769v4).** The *measured* quantities are:
  - the forced-language-mode outcome categories against the number of thoughts
    k (Fig. 3, trend only);
  - "value": the teacher-forced probability of each candidate node's tokens
    after k thoughts (Fig. 5 is one example);
  - the cumulative top-1/2/3 value curves (Fig. 6);
  - value against node height (Fig. 7, no statistics).

  The BFS, "implicit value function" and parallelism readings are
  interpretation; there is no causal test. Their own Table 1 shows "w/o
  thought" at 95.5 against COCONUT's 97.0 on ProsQA, so the curriculum did most
  of the work. Our no_think control (parent 21.0% against RL 26.0%) plays the
  same role. **Transferred:** the candidate set is defined by the task objective
  (frontier = the intermediate values an algorithm must pass through; distractor
  = an operand echo or a wrong-procedure value), and value is the exact
  teacher-forced candidate log-probability. Forcing an answer before 8 thoughts
  is off-distribution for a K = 8 policy, so it is reported as an intervention,
  not as "the model's state at step k".
- **Reasoning by Superposition (2505.12514v2).**
  - Proved: a 2-layer construction in which thought c is the normalised sum of
    every node reachable in c hops.
  - Measured: layer-2 attention mass by node group, and the inner product of
    thought i with node embeddings by group (Not-reachable < Reachable <
    Frontier < Optimal, 3 seeds), plus a BFS-supervised control.
  - Not done: no probes, no patching, no causal tests. **Transferred:** the
    group-mean ordering test of candidate scores per thought index. Here the
    "embedding inner product" has an exact analogue: thoughts live in prototype
    space, so z·c_v − ½‖c_v‖² is the decoder's own logit for token v.
- **Emergence of Superposition (2509.23365v1).** Gradient-flow theory, with
  measured training-time frontier-logit dynamics. No probing, interventions or
  perturbation tests. **Transferred:** tracking a frontier statistic across
  training. We can do this only behaviourally (§1, no mid checkpoints).
- **Not in these papers, added here:**
  - interchange interventions with exact counterfactual predictions, plus
    random-subspace and magnitude controls (the causal-abstraction and DAS
    line);
  - control tasks with selectivity (Hewitt & Liang 2019);
  - path-specific attention-key knockouts.

## 4. Competing algorithms per family

Each hypothesis is stated as the intermediate variables it predicts and the
exact answer it predicts under a donor intervention. All ground truths are
computed exactly from the question text (`mech_variables.py`), using exact
`Fraction` arithmetic.

### 4.0 Behavioural layer (CPU, all 25 + 16 bench iterations, both runs)

For every answer, deterministic and sampled, at every saved bench iteration,
classify the answer by which algorithm's output it equals exactly:
- the target;
- a frontier intermediate (a prefix subtotal, a sub-expression value, a
  collected coefficient, the quotient, an order statistic);
- an operand echo;
- an off-by-one position;
- a duplicate element;
- other.

This is the only training-time trajectory available.

**Result (2026-10-29, `postraining/runs/ljepa_mech_behaviour_v1_20261029`,
`mech_behaviour`, dev bench outcomes only).** Rates are the share of wrong
deterministic answers in a class, against the swapped-answer chance rate (20
draws). At r15438 iteration 12000 unless stated:
- place_value: off-by-one place is .63 against .17 at iteration 0. By
  iteration 12000 one wrong answer is left.
- add_or_sub: operand echo .42 against .00.
- div: the unreduced fraction .48 against .00.
- round: the wrong rounding direction (the round-up bit) .36 against .00.
- kth_biggest: off-by-one k .39 against .11, the extreme .18 against .07.
- gcd: the smaller operand .70 against .01 (.39 at iteration 6000).
- div_remainder: echo .18 against .01.
- add_sub_multiple: prefix-frontier .09 against .04 and echo .34 against .23,
  but sub-expression ("tree") values .12 against .13, at chance.
- linear_1d: no class above chance.
- sort: duplicates are .51 against .52. Structural classes do not depend on
  the prompt, so this null cannot separate them; it is uninformative here.
These are behavioural motivation for §4's hypotheses, not mechanism evidence.

### 4.1 numbers__place_value ("What is the P digit of N?")

Variables: place index k (units = 0), length L, index from the left L−1−k,
digit d = N[L−1−k].
- **PV-ptr.** The thoughts encode the *position* to read (k, or L−1−k). The
  answer readout copies the digit at that position by attention.
  - Counterfactual: swap the k-code from a donor with place k′ → answer =
    **recipient's digit at k′**.
  - Predicts off-by-one errors when the code drifts (observed behaviourally).
- **PV-val.** The thoughts encode the digit value d itself.
  - Counterfactual: swap the d-code → answer = **donor's digit d′**.
- **PV-len.** The thoughts encode L, and the readout computes L−1−k at the
  answer. Swapping the L-code from a donor of length L′ → answer =
  recipient's N[L′−1−k] (a different exact prediction).
- **PV-none.** Thoughts are a position-agnostic bias. The answer is set by the
  question tokens through attention at the answer step, and a swap leaves the
  recipient's answer unchanged.

The donors are chosen so that every hypothesis predicts a different digit.
Pairs where any two predictions coincide are excluded and counted.

### 4.2 comparison__sort ("Sort/Put x1..xn in ascending/descending order")

Variables: the direction bit, each element's rank, the permutation π, the j-th
order statistic, and at answer step j the remaining set R_j.
- **SORT-rank.** The thoughts precompute ranks or π. The answer emits by rank.
  - Donor π′ (same n) → answer = **recipient elements in π′ order**.
  - Errors are transpositions.
- **SORT-elim.** Candidate elimination at answer time: each answer step selects
  the extreme of R_j. The thoughts hold at most the direction or the first
  extreme.
  - Errors are duplicates or omissions (the dominant error behaviourally).
  - A swap of the "first element" code changes only the first element, after
    which elimination continues from R_1.
- **SORT-dir.** The thoughts encode only the direction (or are unused for
  order). Swapping the direction code from an opposite-direction donor →
  **recipient's list sorted in the donor's direction** (an exact reversal).
- Frontier test (COCONUT value, at each answer step j): log-probability of
  every element as the next element. Prediction for SORT-elim: elements still
  in R_j beat elements already emitted.

### 4.3 comparison__kth_biggest ("k-th biggest/smallest value in …", list or lettered options)

Variables: k, direction, ranks, the answer index, and the answer token (a value
or a letter).
- **KTH-sort.** Full ranking, then index. Swap the k-code → recipient's
  (k′)-th element.
- **KTH-elim.** k rounds of removing the extreme. The thoughts hold the
  candidate set after each round, and the frontier at slot s is the remaining
  set. Prediction: the per-slot candidate value shifts monotonically.
- **KTH-extreme.** Heuristic: return the extreme and ignore k. The errors equal
  the 1st order statistic, which can be checked behaviourally.

### 4.4 comparison__pair ("Is a > b?" / "Which is bigger: a or b?")

Variables: the comparison bit sign(a − b), the relation type (>, <, ≥, ≤, =, ≠,
which-bigger, which-smaller), and the answer, which is a function of both.
- **PAIR-bit.** The thoughts hold sign(a − b). The answer maps the relation at
  read time.
  - Donor with the opposite sign and a *different relation* → answer =
    f(relation_recipient, bit_donor).
- **PAIR-ans.** The thoughts hold the final answer bit. The same swap → answer
  = f(relation_donor, bit_donor) re-expressed: True/False for the recipient's
  form, or the operand selected by position.
- The donor pairs are chosen so that the two predictions differ.

### 4.5 numbers__round_number ("Round x to the nearest 10^p / to p decimal places")

Variables: the rounding place p, the deciding digit (the first dropped digit),
the round-up bit (deciding digit ≥ 5, sign-aware: the model is graded on the
DeepMind convention, half away from zero), the truncated value, and the result.
- **RND-bit.** The thoughts hold the round-up bit. Swap → **truncated ±1 ulp at
  p** (exact).
- **RND-place.** The thoughts hold p. Swap → recipient rounded at the donor's p′.
- **RND-copy.** Heuristic: truncation or digit copy. Its errors equal the
  truncated value, which can be checked behaviourally.

### 4.6 arithmetic__div ("a divided by b"), arithmetic__add_or_sub ("a ± b", decimals)

- **div variables:** the sign bit, the divisibility bit, g = gcd(|a|, |b|), and
  the reduced numerator and denominator. Competing algorithms:
  - DIV-reduce: compute g and divide.
  - DIV-copy: emit "a/b" unreduced, which is the dominant error (observed
    "2946/4").
  - Swapping the sign code → the recipient's answer negated (exact).
- **add_or_sub variables:** the operation, the result sign, the operand with the
  larger magnitude, column-aligned digits, and the per-column carry or borrow
  bits. Competing algorithms:
  - **ADD-col:** column arithmetic with carries in the thoughts.
  - **ADD-copy-patch:** copy the dominant operand and patch some digits (an
    operand echo is the dominant error).
  - **ADD-nocarry:** digit-wise without carry, so errors occur exactly at carry
    columns.

  Counterfactuals:
  - swapping the sign code → the recipient's magnitude with the donor's sign;
  - swapping the carry code at column c → the recipient's result ±10^c.

### 4.7 Representation-only families (causal power is pre-registered as low)

- **add_sub_multiple:**
  - left-to-right prefix subtotals (ADD-prefix) against expression-tree
    sub-expression values (ADD-tree), computed from Python's `ast`;
  - behaviourally, whether wrong answers equal a prefix subtotal or a
    sub-expression value more often than chance.
- **linear_1d** (a·x + b = c·x + d):
  - collected coefficients A = a − c and B = d − b (LIN-collect);
  - the elimination-order intermediates (move the constant first: c·x − a·x,
    then divide);
  - prior heuristics: the answer is a small integer from the training prior,
    or an echo of a coefficient.
- **linear_2d:** the collected 2×2 system, the determinant, the coefficient
  after eliminating the other variable, and the other variable's value
  (LIN2-elim against LIN2-cramer).
- **numbers__div_remainder:** the quotient q, q·b, the remainder r, and the
  long-division partial remainders over a's digits. The frontier is the closed
  residue set {0 … b−1}.
- **numbers__gcd:** the Euclid remainder chain (GCD-euclid) against "the smaller
  operand, or its factor" (GCD-small; the observed error type). This family is
  causal-capable, at 31% accuracy.

## 5. Experiments

### 5.1 Capture (step 3, one job, ≤ 30 min)

`postraining/latent_jepa/mech_capture.py`. For each checkpoint, on one prompt
set:
- **Prompt set.** The 4608-prompt bench panel: 18 gradable dev modules × 256,
  built exactly as the bench. Then a further 256 per module for the 12 focus
  modules (3072), drawn from the same per-module permutation, so the bench panel
  is its prefix. Total 7680, all dev.
- **Deterministic run.**
  - The bench panel runs in one batch and is checked draw-for-draw against the
    run's `outcomes_dev_iter{N}.jsonl` (fail closed).
  - A horizon run with mean answer latents then gives mu_j for every answer
    step (candidate values) and the same parsed answer (asserted).
- **Traced teacher-forced forward** over the recorded sequence, at 20 columns:
  the last question token, `<think>` (the prompt-only control), slots 0–7,
  `</think>`, `<answer>`, and answer steps 0–7.
  - It records the residual stream at the predictor input and after each of the
    4 blocks, plus the final-norm h.
  - It records the thoughts z, the means mu and sigma.
  - It records attention probabilities per layer and head, aggregated over 14
    key regions (`<eot>`, question, `<think>`, each slot, `</think>`,
    `<answer>`, answer-so-far), and the full key rows for the first 128 prompts
    per module.
  - Parity, fail closed: the traced final h and mu must match
    `actor.predict`, and the traced thought means must match the rollout's
    `think_means`.
- **Group run (superposition against sampling).** 128 bench prompts per focus
  module, 16 policy draws each (the RL group size):
  - the sampled thoughts, means, answers and rewards under the full policy
    (answer noise, categorical decode);
  - a second run per draw with the draw's thoughts forced and the answer at the
    mean (horizon, argmax), giving that draw's thought-conditional answer and
    its mu_j chain;
  - the final-norm h at the slot columns and `<answer>`.
- **Storage.** fp16 `.npy` per checkpoint under
  `postraining/runs/ljepa_mech_capture_v1_20261029/<label>/`, with a shared
  `prompts.parquet` and a manifest. The manifest records:
  - the hashes of every input checkpoint, the corpus manifest and the source;
  - the seeds, and every output file's sha256.

  About 0.8 GB per checkpoint.

### 5.2 Probes (step 4, CPU on captured arrays; probe code tested on CPU)

- **Targets:** the §4 variables, mostly categorical (digit, index, bit, rank,
  sign; numeric values as sign plus mod-10 digits).
- **Inputs:** every (checkpoint, layer ∈ {in, 1, 2, 3, 4, h}, column ∈ {q_last,
  `<think>`, slot 0–7, `</think>`, `<answer>`, ans 0–7}), and the thought latent
  z_s (64-d).
- **Probe classes:** multinomial logistic with L2 tuned by inner CV, and a
  reduced-rank version (rank r ∈ {1, 2, 4, 8}: a low-rank factorised linear
  map). No MLP probes, so a probe cannot itself become an arithmetic solver.
- **Generalisation splits:** held out by numeric range and by template.
  - place_value: train on L ≤ 5, test on L ≥ 6, and held-out place names.
  - sort: held-out list length, and the held-out phrase "Put" against "Sort".
  - pair: held-out relation templates.
  - round: held-out rounding places.
  - add/sub: held-out magnitude decades.
- **Controls:**
  1. *Prompt-state-only*: the same probe at `<think>` and at q_last, which have
     seen no thought. "Thought-specific information" is the excess of slot over
     prompt-state accuracy.
  2. *Control task*: labels reassigned by a fixed random map of a nuisance key
     (template id × first-digit bucket), at the same label cardinality.
     Selectivity = task accuracy − control accuracy.
  3. *Shuffled labels* (the permutation null).
  4. *Surface baseline*: the same-capacity probe on a bag of question tokens.
     A variable readable from the tokens, such as k from the place name, is
     marked "input-explicit". Its decodability alone then means nothing, and
     only causal tests speak to it.
  5. *Parent against RL*: the same variable and column.
- **Report:** test accuracy with bootstrap CIs over prompts, selectivity, and
  rank-r curves. The train-set N is reported next to every accuracy, per
  (module, column, layer). The rank-r curves use the same held-out splits as
  the full probe. Per-variable subspaces (the row spaces of the probe weights,
  orthonormalised) are exported for step 5.

**Result (2026-10-29, `postraining/runs/ljepa_mech_probes_v2_20261029`, report
`ljepa_mech_probe_report_v2_20261029/report.json`).** 512 dev prompts per
module per checkpoint; train N 264-456 per (module, target, split), recorded
per cell in the report. The template split did not run for place_value
`place` (held-out templates carry places the train rows lack), for div (one
held-out template too few) or for place_value `length` and sort `n` on the
range split. The table is held-out-template accuracy (range for div), r15438
at iteration 12000 against the parent: P is the best prompt-state cell
(q_last or `<think>`), T the best slot cell, z the best z_s, A the best
answer-side cell. Selectivity is in the report.

| module | target | kind | majority / surface | parent P / T / z | r15438 P / T / z / A |
|---|---|---|---|---|---|
| place_value | digit | computed | .14 / .39 | .17 / .98 / .98 | .17 / .98 / .94 / .99 |
| place_value | left_index | computed | .01 / .02 | .44 / .93 / .89 | .43 / .88 / .80 / .88 |
| add_or_sub | negative | computed | .49 / .64 | .60 / .94 / .94 | .57 / .90 / .90 / .88 |
| div | negative (range) | computed | .45 / .54 | .58 / 1.00 / 1.00 | .58 / 1.00 / 1.00 / 1.00 |
| sort | first_index | computed | .26 / .20 | .30 / .45 / .41 | .32 / .56 / .45 / .50 |
| round | exponent | explicit | .00 / .77 | .35 / .66 / .50 | .29 / .61 / .57 / .57 |
| round | round_up | computed | .42 / .75 | .59 / .66 / .55 | .64 / .66 / .61 / .67 |
| kth_biggest | k | explicit | .19 / 1.00 | .14 / .74 / .22 | .19 / .84 / .40 / .89 |
| gcd | gcd_mod10 | computed | .09 / .35 | .43 / .53 / .51 | .44 / .48 / .44 / .48 |
| pair | answer_code | computed | .00 / .40 | .68 / .70 / .65 | .68 / .65 / .63 / .67 |
| linear_1d, linear_2d, add_sub_multiple, div_remainder | mod-10 intermediates | computed | ≈ .1 | ≈ majority | ≈ majority (≤ .27) |

What this shows, and what it does not:
- Several computed variables are linearly decodable at the slots (and from z)
  far above the prompt state: the place_value digit and left index, the sign
  of add_or_sub and div, and less strongly sort's first index. Slot positions
  attend to the question, so "above the prompt state" means computed at the
  slot positions, not necessarily carried forward by z.
- **The codes are mostly present at the parent.** The place_value digit is
  .98 at the parent's slots 1-4, where the parent answers place_value .635.
  RL did not create these codes. Whether RL made the answer *use* them is
  C1's question.
- **Decodability is not use.** r15412 at iteration 7500 answers place_value
  .967, but its slot digit code falls to .52 (template split), while its
  answer side reads the digit at .98. Correlationally, at least one
  checkpoint answers place_value without a strong linear digit code in its
  thoughts.
- The weak modules (linear, add_sub_multiple, div_remainder) show no
  intermediate above majority anywhere, consistent with §4.7's
  pre-registered low causal power.

### 5.3 Causal tests (step 5, the core)

Common design:
- CRN: every Gaussian draw is still taken under an intervention, as in
  `think_necessity`.
- Paired outcomes per prompt; module- and pair-stratified bootstrap;
  Holm-Bonferroni over the pre-registered primary contrasts.
- Recipients are clean-correct prompts. Donor pairs are matched so that the
  competing hypotheses predict *different exact answers*.
- The intervention tool is a rollout with hooks that mirrors the think path of
  `episode_rollout`. It is verified to reproduce `env.rollout` bit for bit with
  no hooks set, fail closed.

**C1. Subspace interchange (exact counterfactuals).**
- At a (layer, slot) or on z_s: x_r ← x_r + U Uᵀ(x_d − x_r). U is either a
  probe-derived r-dim subspace (no fitting against the counterfactual), or a
  DAS rotation fit on a training split of pairs and evaluated on held-out pairs
  and templates.
  - Probe-derived subspaces are the **primary** arm; DAS is **secondary**.
  - Required DAS control: the same DAS fit on **shuffled-counterfactual
    pairs**, at the same rank and with the same optimizer budget (DAS can find
    spurious subspaces in high dimension).
  - DAS is evaluated only on held-out pairs and held-out templates.
- All later thoughts are re-drawn from the patched state (consistent
  recomputation).
- Outcome categories: the exact answer under each hypothesis (§4), recipient
  unchanged, donor's answer, other.
- Controls:
  - (a) a random r-dim subspace;
  - (b) a matched-magnitude random direction (the same ‖Δ‖);
  - (c) an orthogonal-complement swap;
  - (d) a *same-value donor* (the variable is equal, the other content
    differs), which must leave the answer unchanged (specificity);
  - (e) the whole-state swap, which bounds the effect.
- Primary statistic: the counterfactual-exact rate minus the random-subspace
  rate (paired).

**C2. Superposition against separate trajectories.**
- For each prompt: the candidate set C (target, frontier intermediates,
  distractors), and the exact value v_c = log p(c | thoughts).
- In the deterministic run: the group-mean ordering (target > frontier >
  distractor) per slot count. Slot count is varied by an intervention (forced
  `</think>`), labelled off-distribution.
- In the 16-draw group, decompose the candidate entropy of the group-mixed
  distribution: H(mean_s p_s) = mean_s H(p_s) + I(s; c).
  - High mean_s H(p_s), with each draw spread over valid candidates → several
    candidates coexist in **one** state.
  - Low per-draw entropy with high I(s; c) → separate sampled trajectories.
  - Report this per family, against the matched-entropy shuffle null.
- Representation check: do the codes of two candidates appear at once in one
  state? Use two multi-label "candidate present" probes: their joint positives
  against independence, and the prototype logits of z for each candidate's
  first token.

**C2 result (2026-10-29, `postraining/runs/ljepa_mech_superposition_v1_20261029`,
group run of the capture: 128 prompts per module, 16 draws).** At every
checkpoint and module the draws barely change the answer distribution:
I(s; c) is 0.001-0.037 nats against a shuffle null of 0.6-1.6. Separate
sampled trajectories, each committed to a candidate, are **refuted**. The
uncertainty sits within one state: the per-draw entropy at r15438 is 0.80
(kth_biggest), 0.76 (closest), 1.37 (linear_2d) and 0.01 (place_value). The
sampled reward equals the per-draw target probability and the deterministic
run's (for example div .35 / .36 / .36), so reward variance comes from
decoding the answer latents, not from the thought draws. Not separated yet:
whether the within-state spread is thought content (several candidates coded
at once) or the decoder's temperature over one code. That needs the
representation check above.

**C2 follow-up: thought content against decoder temperature (2026-10-29,
`postraining/runs/ljepa_mech_temperature_v1_20261029`, `mech_temperature`,
CPU only, snapshot `mech_temp_v1_20261029`).** The 16-draw group run is
re-scored per draw two ways under the same sampled thoughts: the answer
decoded at the mean (argmax at every step) and the sampled answer. C2's exact
per-draw target probability p_s gives the split
Var(r) = mean_s p_s(1 − p_s) (decoder, thoughts fixed) + Var_s p_s (thought
content).
- With the decoder fixed, the thoughts barely move the answer. At r15438 the
  argmax answer under a sampled draw's thoughts equals the deterministic
  run's in 75-100% of draws (sort 68%; 1.0-2.1 distinct argmax answers per 16
  draws, sort 3.4).
- With the thoughts fixed, the decoder does. The sampled answer differs from
  its own draw's argmax answer in 22-79% of draws (place_value 0.4%, where
  the decoder is near-deterministic).
- Pooled over prompts, thought content is 0.1-7% of the within-prompt reward
  variance at r15438 for every module except sort (19%) and place_value
  (34% of a near-zero total). The parent is similar (≤ 5%, sort 11%), and so
  are r15412 and r15482.
- The argmax answer scores at least the sampled one in most modules (r15438
  round .40 against .30, sort .335 against .255).
- So the within-state spread C2 found is mostly the decoder's temperature
  over one code, not several candidates carried in the thoughts. This is
  descriptive (128 prompts per module, one group run, no test). It weakens the
  one-state superposition reading without refuting it. A thought code that
  shifts p_s within one argmax basin would still count as content here only
  through Var_s p_s.

**C3. KV / causal-path patches (latest-z recurrence against a persistent scratchpad).**
- Thoughts reach the answer only through attention (§1). Three paths are
  separable:
  - (i) slot j's own K/V, read by the answer and closers;
  - (ii) slot j's K/V read by later *slots*;
  - (iii) the recurrence: z_{j+1} drawn from the state that consumed z_j.
- Conditions, at each j, with foreign or donor z_j:
  - **KV-only**: the cache keeps the donor's K/V at j, but z_{j+1}… are drawn
    from the state computed with the *clean* z_j. This uses dual caches: the
    clean step produces the next thought, and the donor step writes the cache.
  - **Recurrence-only**: the clean K/V at j, with later thoughts drawn from the
    donor-consumed state.
  - **Readout-KV-only** (separates path i from path ii): the donor K/V at
    slot j is visible only to the closer and answer queries (`</think>`,
    `<answer>`, answer steps). Later slots attend to the clean K/V at j, and
    the recurrence is clean. This is implemented as two key copies at j: the
    attention mask routes slot queries to the clean copy and readout queries
    to the donor copy.
  - **Slot-KV-only** (the complement): later slots see the donor K/V at j,
    and the readout sees the clean K/V. The recurrence is clean.
  - KV-SCRATCH requires the effect to be carried by readout-KV-only. If
    slot-KV-only carries it instead, the result is "re-read by later slots".
  - **Knockout**: the attention mask removes key j for all later queries, with
    the rest recomputed.
  - **Latest-only**: each query sees only the most recent slot key, and the
    answer sees only slot 7.
- Prediction: if the answer reads a persistent scratchpad, the KV-only patch
  carries the counterfactual. If only the latest-z chain matters, the
  recurrence-only patch carries it and latest-only is harmless.
- C1's exact-counterfactual categories are used where a variable is localised;
  otherwise accuracy, with CRN.

**C4. Noise-direction response (basins against diffuse uncertainty).**
- **Analysis only.** This is forward-mode analysis (finite perturbations and
  JVPs) of frozen checkpoints. It never feeds a learning signal. Per the
  binding no-BPTT constraint (2026-10-29), `action_derivatives` and
  causal-adjoint (reverse-mode through thinking steps) quantities are **not**
  evidence in the ledger.
- At the deterministic thoughts, perturb z_s by α·σ_s⊙v.
  - v is either a random unit vector or a top right-singular vector of the
    Jacobian of the answer-candidate margins. That Jacobian is built from 64
    forward-mode JVPs, one per basis direction of z_s, with `torch.func.jvp`,
    and then decomposed by SVD. No reverse mode is used.
  - α ∈ {0.5, 1, 2, 4, 8}.
- Measure:
  - P(answer unchanged) against α along random and top-J directions;
  - where the answer goes when it changes: another frontier candidate (a
    discrete basin) or off-candidate (diffuse);
  - the margin's linearity range.
- Compare with the policy's own draws from §5.1's group run: the fraction of
  draws that change the answer, and to which candidate.

**C5. Answer readout, tracked separately.**
- Attention from the answer columns to the question tokens and to the slots,
  per layer and head.
- The same variable probes at the answer columns.
- How much the answer reads the thoughts against the question, from a key
  knockout of all slots against the question-only keys.
- **Cross-checkpoint weight mixes** (parent readout with RL thoughts, or RL
  thoughts fed to the parent) are *confounded by interface co-adaptation*:
  RL trained the encoder, the decoder and the predictor jointly. They are
  reported only as a descriptive bound, never as evidence of where a
  computation lives.

### 5.3a Pre-registration before each causal job

Before each causal job is queued, this section records:
- its primary contrasts and their count (the Holm family);
- the clean-correct recipient N per family;
- the minimum detectable effect (paired, two-sided α = 0.05 after Holm, power
  0.8) at that N.

A family whose MDE is larger than the effect size plausible from necessity v2
(§2) is labelled **underpowered** in advance. A ledger status of "supported"
requires the exact-counterfactual rate to beat both the random-subspace and
the matched-magnitude controls under Holm.

#### C1 job 1 (pre-registered 2026-10-29, before any C1 outcome)

Built mechanically by `mech_c1_spec` (snapshot `mech_c1_v2_20261029`, commit
ea6c4f8) into `postraining/runs/ljepa_mech_probe_report_v2_20261029/c1_spec.json`,
from the probe report's site rule and necessity v2's outcomes at r15438.
- **Primary checkpoint:** r15438 at iteration 12000 only. parent and r15412
  at iteration 7500 run the same specs as secondary (not in the family).
  r15482 at iteration 1500 (historical, retired estimator) is not run.
- **Holm family:** 10 specs × 2 controls (random subspace, matched
  magnitude) = **20** contrasts, familywise α = 0.05. Each contrast is the
  exact counterfactual rate under the probe swap against the control,
  exact two-sided McNemar.
- **Sites:** the most selective slot cell on the held-out template split
  (range where the template split did not run), excluding block4 and h at
  slot 7. **Rank:** the smallest r ∈ {1, 2, 4, 8} within 0.02 of the full
  probe, else min(classes − 1, 8). Caveat: the rank curves were measured in
  standardised coordinates, and the swap's U is the raw-coordinate row
  space, so a rank below classes − 1 transfers only approximately.
- **Power rule:** the MDE is exact McNemar at α/20 = 0.0025 (Holm's first
  step), power 0.8, control rate p0 = 0.02, assuming independent paired
  outcomes. The ceiling is necessity v2's single-slot foreign-swap change rate
  at the site's slot, among r15438's control-correct prompts. It is lenient:
  donors are mostly other modules, any change counts, and it is a point
  estimate. A spec is **underpowered** when ceiling − p0 < MDE. The job
  applies this rule at its actual N and also reports the MDE at the observed
  control rates. Expected N = pool × the capture's det accuracy × the donor
  pairing rate.

| spec | site (slot, layer) | split | rank | probe acc / selectivity | ceiling (N) | expected N | MDE | label |
|---|---|---|---|---|---|---|---|---|
| pv_place | 1, block4 | range | 4 | .98 / .76 | .000 (255) | ~1200 | .030 | underpowered |
| pv_left_index | 4, block3 | template | 4 | .87 / .81 | .188 (255) | ~1250 | .030 | — |
| pv_digit | 3, input | template | 8 | .97 / .81 | .227 (255) | ~1275 | .030 | — |
| pv_length | 0, z | template | 1 | 1.00 / .43 | .000 (255) | ~1100 | .0325 | underpowered |
| sort_descending | 5, h | template | 1 | .98 / .56 | .318 (88) | ~487 | .0525 | — |
| sort_first_index | 1, block3 | template | 2 | .56 / .31 | .045 (88) | ~487 | .0525 | underpowered |
| div_negative | 4, block4 | range | 1 | .93 / .41 | .172 (93) | ~488 | .0525 | — |
| addsub_negative | 2, block1 | template | 1 | .88 / .50 | .000 (42) | ~213 | .095 | underpowered |
| round_round_up | 3, block1 | template | 1 | .64 / .28 | .106 (104) | ~577 | .0475 | — |
| round_exponent | 6, h | template | 8 | .61 / .60 | .144 (104) | ~577 | .0475 | — |

The four underpowered specs stay in the family of 20 as pre-registered;
dropping them now, after seeing which are underpowered, would change the family
after the fact. A "—" label means only that the lenient ceiling does not rule
the spec out; it does not mean adequately powered.

**C1 job 1 result (mlq 15516, `postraining/runs/ljepa_mech_c1_job1_20261029`).**
- Fail-closed checks passed at all three checkpoints. Parity with
  `env.rollout` was bit-exact (0 answer mismatches, max thought-mean
  difference 0.0). Every recipient batch reproduced its pool answers. Actual
  N at r15438 was within 5% of the expected N, and the power labels came out
  as pre-registered.
- **No primary contrast rejects. All 20 have Holm p = 1.**
- The exact-counterfactual rate under the probe swap is 0 to .0024 in every
  spec at r15438. The 95% upper bounds are .003 to .019, below every MDE.
- The bound is the issue. The whole-state swap at the site, with a
  within-module donor, is itself almost never counterfactual: .000 to .0155.
  It changes the answer in 0.1% to 6% of recipients for place_value, div,
  add_or_sub and round, and in 23% to 25% for sort. When sort's answer
  changes, it is to structurally broken lists (duplicates, drops), never the
  reversed or reordered counterfactual.
- So at these single pre-registered sites, with later thoughts recomputed, no
  subspace can carry the variable to the answer, because the whole state does
  not. Necessity v2's slot-3 foreign-swap effect on place_value (.227) comes
  from mostly cross-module donors. A within-module whole swap there changes
  .3% of answers. That effect is module-level content, not the variable.
- The one non-null subspace effect is non-specific. On place_value digit at
  r15438, the probe swap changes 14.7% of answers and the matched-magnitude
  swap 11.3%, against 0.8% for random subspaces and 0.3% for the whole swap.
  The changed answers are other positions' digits (cf_length 68, cf_left_index
  54, cf_place 22, cf_digit 3), under matched magnitude too (47, 31, 25, 5).
  This is a magnitude, off-manifold effect along a position-sensitive
  direction, not the digit code.
- Secondary checkpoints (parent, r15412) show the same null. The parent's
  pv_digit probe gives .021 against random .005 and matched .029.
- Not tested, and the main open alternative: redundancy across slots. The
  digit is decodable at slots 1-4, and recomputed later slots can re-derive
  it from the question. A single-slot swap cannot detect a code that is
  carried redundantly or re-derived. Multi-slot swaps, or C3's KV-only and
  readout-KV-only paths, are needed.

#### C1 multi-slot and C3 paths (pre-registered 2026-10-29, before either outcome)

Both run in one mlq job, from one snapshot. Their specs are built
mechanically by `mech_c1_spec --kind multislot` and `--kind paths` into
`postraining/runs/ljepa_mech_probe_report_v3_20261029/`, from probe report v3
(the same probes as v2, plus the per-slot rule) and necessity v2 at r15438.
- **Primary checkpoint:** r15438 at iteration 12000 only. The parent runs the
  same specs as reference, outside the family. r15412 and r15482 are not run.
- **Power rule:** as in C1 job 1. The MDE is exact McNemar at α/family,
  power 0.8, p0 = 0.02. A cell is **underpowered** when its necessity ceiling
  minus p0 is below the MDE at its N. The jobs apply the rule at their actual
  N.
- **Ceiling caveat, from C1 job 1:** the necessity ceilings come from mostly
  cross-module donors. At single sites, within-module whole-state swaps moved
  answers 10-100× less than those ceilings. So no "underpowered" label below
  means only that the lenient ceiling does not rule a cell out.

**C1 multi-slot (`mech_multislot`).**
- Each of C1's 10 primary interchanges is swapped at **every slot where its
  probe decodes it**, all at once. Every later state is recomputed from the
  patched ones: each patch acts online on the state as that run computed it.
- **Slot rule (`mech_probe_report.slot_sites`):**
  - per slot, the most selective live cell on the site split, with C1's rank
    rule;
  - kept when the accuracy's 95% lower bound is at least 0.05 above both the
    majority baseline and that cell's control-task accuracy
    (`DECODABLE_MARGIN`);
  - excluding block4 and h at slot 7.
  - Winner's curse: the cell is the best of the slot's layers on the same
    test rows its CI comes from, so the bound is optimistic. The margin
    absorbs that selection. It was fixed after looking at which slots
    margins of 0, 0.05 and 0.1 keep (probe data only), and before any
    multi-slot outcome. At 0.05 it drops pv_length slots 3 and 6,
    sort_first_index slot 0 and addsub_negative slot 0.
- **Conditions at every kept slot:**
  - probe: U Uᵀ (x_d − v);
  - random: a random orthonormal r-frame per recipient and slot;
  - matched: a random direction at the probe delta's norm;
  - complement: (I − U Uᵀ)(x_d − v);
  - whole: the donor's state;
  - whole_z: the donor's thoughts at those slots, everything after
    recomputed;
  - whole_all_z: the donor's thoughts at all 8 slots, everything after
    recomputed (C3's full_all with this job's donors);
  - same-value: a donor that agrees on the variable, expected to leave the
    answer.
  Donors are C1's: within-module, counterfactual on the variable.
- **Holm family:** 10 specs × 2 controls (random, matched) = **20**, at
  familywise α = 0.05. The MDE level is 0.0025. The statistic is the exact
  counterfactual rate, probe against each control.
- **Ceiling:** necessity v2's all-slot foreign change rate, among r15438's
  control-correct prompts.
- **Redundancy test (descriptive, not in the family).**
  - A null whole or whole_z does **not** show re-derivation from the
    question. A site at block4 or h writes no K/V at its own slot, and only
    the recurrence carries it. At a residual site the lower layers' K/V stay
    the recipient's own. Undecodable slots are not patched.
  - whole_all_z is the bound. If it leaves the answer, the answer depends on
    the recipients' thoughts only through the question that the recomputed
    slots attend to. That is re-derivation from the question, and C3's
    full_all and readout knockout should agree with it.
  - If whole_all_z moves answers but probe does not beat its controls, the
    variable is not carried by the probe subspaces at the kept slots.

| spec | kept slots (layer) | ceiling (N) | expected N | MDE | label |
|---|---|---|---|---|---|
| pv_place | 0-7 | .255 (255) | ~1230 | .030 | — |
| pv_left_index | 0-7 | .255 (255) | ~1240 | .030 | — |
| pv_digit | 1-7 | .255 (255) | ~1260 | .030 | — |
| pv_length | 0, 2 | .255 (255) | ~1065 | .0325 | — |
| sort_descending | 0-7 | .636 (88) | ~437 | .0575 | — |
| sort_first_index | 1-4 | .636 (88) | ~437 | .0575 | — |
| div_negative | 1-7 | .247 (93) | ~462 | .055 | — |
| addsub_negative | 1-7 | .262 (42) | ~189 | .1025 | — |
| round_round_up | 0-7 | .144 (104) | ~581 | .0475 | — |
| round_exponent | 0-7 | .144 (104) | ~581 | .0475 | — |

The per-slot layers and ranks are in the spec file. The rule keeps more slots
than the lead's sketch for pv_digit (slots 1-7, not 1-4): the lower bounds
clear the baselines through slot 7. The rule is applied as written.

**C3 paths (`mech_paths`).**
- **Recipients and donors:**
  - recipients are the clean-correct dev prompts after the capture's;
  - each gets a random within-module donor among them with a different
    answer;
  - the donor's thoughts are its own clean (deterministic) thoughts.
- **Primary conditions, at all 8 slots:**
  - full_all: the donor's thoughts, everything recomputed;
  - kv_readout_all: the donor's K/V visible only to `</think>`, `<answer>`
    and the answer steps, so the slot chain is clean (path i);
  - kv_slots_all: the donor's K/V visible only to later slots, while the
    readout sees the clean copies of the resulting chain (path ii);
  - knockout_readout_all: the readout sees no slot key. This is C5's
    question-only readout bound;
  - latest_only: each query sees only the most recent slot key.
- **Structural identities, not run as conditions.** The closers are forced,
  so the thoughts reach the answer only through K/V.
  - Recurrence-only at all slots leaves the clean K/V everywhere, so it is
    null by construction. Recurrence-only (path iii) runs one slot at a
    time.
  - K/V-only at all slots writes each donor thought's K/V in the context of
    the donor K/V before it. That is the full swap's cache exactly, so
    kv_all_all is full_all. The queued CUDA test asserts the identity, at
    all slots and at slot 7 alone.
  - At slot 7, recurrence and slot-K/V reach nothing and are skipped.
    kv_all_s7 equals full_s7 (asserted).
- **The K/V conditions are approximations and do not decompose full_all.**
  - kv_readout_all's donor copy at slot j is the donor thought's K/V
    computed while attending to the recipient's *clean* earlier slots. Only
    its first layer is the donor's own.
  - kv_slots_all's clean readout copies at layers ≥ 2 are computed by queries
    that attended to the donor's earlier slot copies, so they carry donor
    content.
  - So kv_readout_all and kv_slots_all bound path i and path ii only
    loosely. Their sum need not match full_all.
- **Per-slot conditions (descriptive, at each j alone):** full, kv_all,
  recurrence, kv_readout and kv_slots, each against its own null.
  kv_all_s{j} against full_s{j} isolates the recurrence's share at j.
- **Nulls.** Each dual-step condition is scored against the same plan with
  donor = the thoughts of the recipients' own unplanned batch. That null
  differs from the plain run only by reduction order over the extra masked
  key copy, bounded at 1e-3 in the thought means by the CUDA test. full, the
  knockout and latest-only are scored against the plain run.
- **Statistic:** the paired change rate (the answer differs from the
  recipient's clean answer), condition against null, by exact McNemar. CIs
  are donor-clustered bootstrap. Also reported are the donor-answer rate (the
  answer becomes the donor's) and accuracy.
- **Modules:** the 5 primary modules (place_value, sort, div, add_or_sub,
  round) are primary. kth_biggest, closest, pair and gcd are secondary.
- **Holm family:** 5 modules × 5 conditions = **25**, at familywise
  α = 0.05. The MDE level is 0.002.
- **Ceilings:** the all-slot foreign rate for the donor conditions. For the
  removals (knockout_readout_all, latest_only) it is necessity's no-think
  rate.

| module | N expected | MDE | donor-condition ceiling | removal ceiling | label |
|---|---|---|---|---|---|
| place_value | ~1384 | .0275 | .255 | .443 | — |
| sort | ~437 | .0575 | .636 | .511 | — |
| div | ~500 | .0525 | .247 | .151 | — |
| add_or_sub | ~189 | .105 | .262 | .167 | — |
| round | ~585 | .0475 | .144 | .337 | — |

- **Pre-registered readings** (a condition "carries" an effect when it
  rejects under Holm with a positive difference):
  - KV-SCRATCH, read directly: kv_readout_all carries it and kv_slots_all
    does not (within the approximations above).
  - Re-read by later slots: kv_slots_all carries it.
  - KV-RECUR: latest_only is harmless and the per-slot recurrence moves
    answers. The per-slot result is descriptive only.
  - Question-only readout: if knockout_readout_all is null, the readout
    does not need the slot keys, and the answer is re-derived from the
    question.
  - Slot keys needed, but not their within-module content: knockout_readout_all
    moves answers while full_all is null.
  - Statuses stay **inconclusive** unless a multi-site test discriminates.
    A null under a powered cell weighs against the hypothesis that predicts a
    carried effect. It does not refute it: within-module donors share
    module-level content.

**Results (snapshot `mech_multi_v1_20261029`, commit 77416b0).**
- The CUDA rollout tests passed (mlq 15533, 6 tests). They include the
  kv_all ≡ full identity at all slots and at slot 7.
- Multi-slot is mlq 15534 (`postraining/runs/ljepa_mech_multislot_v1_20261029`).
  Paths is mlq 15535 (`postraining/runs/ljepa_mech_paths_v1_20261029`).
- Parity with `env.rollout` was bit-exact at both checkpoints. Every
  recipient batch reproduced its pool answers. N at r15438 matched the
  expected N, and no cell came out underpowered.

*C1 multi-slot, r15438.*
- **No primary contrast rejects. All 20 have Holm p = 1.**
- The probe swap's exact-counterfactual rate at every kept slot is
  .000-.004, the same as random (.000-.003) and matched (.000-.005).
- **The redundancy bound, whole_all_z** (every thought is the donor's):

  | spec | answers changed | exact counterfactual (k/N) | 95% upper bound |
  |---|---|---|---|
  | pv_digit | 3.7% | 2/1262 | .006 |
  | pv_place | 4.0% | 9/1228 | .014 |
  | pv_left_index | 3.6% | 26/1238 | .031 |
  | pv_length | 3.2% | 18/1065 | .027 |
  | sort_descending | 23% | 0/437 | .008 |
  | sort_first_index | 21% | 0/437 | .008 |
  | div_negative | 14.5% | 2/462 | .016 |
  | addsub_negative | 15% | 0/189 | .019 |
  | round_round_up | 12.7% | 17/581 | .046 |
  | round_exponent | 12.9% | 3/581 | .015 |

- So even the donor's whole thought chain almost never brings the donor's
  value of the variable into the answer. Same-value swaps leave 97-100% of
  answers unchanged.
- The large changes under whole at residual sites are non-specific. Sort
  descending changes 83% under whole, against 23% under whole_z, with no
  counterfactual. Matched-magnitude changes pv_digit 14%. Both are
  off-manifold.
- The parent shows the same pattern: whole_all_z counterfactual ≤ .033.

*C3 paths, r15438.* 23 of 25 primary contrasts reject under Holm (all
differences positive). The dual-mode nulls changed 0 answers in every module.

| module (N) | full_all | kv_readout_all | kv_slots_all | knockout_readout_all | latest_only |
|---|---|---|---|---|---|
| place_value (1384) | .021 | .020 | .001 (n.s.) | .250 | .237 |
| sort (437) | .256 | .220 | .057 | .519 | .437 |
| div (500) | .124 | .128 | .020 | .208 | .152 |
| add_or_sub (189) | .127 | .116 | .016 (n.s.) | .254 | .180 |
| round (585) | .142 | .123 | .032 | .431 | .371 |

- **The readout reads the slot K/V directly, and needs more than the latest
  slot.**
  - Removing every slot key from the readout changes 21-52% of answers.
    Latest-only changes 15-44%. Every changed answer is wrong; accuracy
    under each condition is 1 minus the change rate.
  - So the answer is **not** re-derived from the question alone. This
    agrees with necessity v2's no-think cost.
- **A within-module swap of the thoughts mostly breaks answers rather than
  transferring them.**
  - full_all changes 2-26% of answers. The donor's answer appears in
    ≤ 1.5% of rows (0 in four of the five primary modules).
  - kv_readout_all reproduces full_all within 0-4 pp in every module, and
    in the secondary modules. kv_slots_all is 0.1-5.7%.
  - Within the approximations above, the swap effect goes through the
    readout's direct read of the slot keys (path i). Later slots re-reading
    earlier ones (path ii) adds little.
- **The recurrence matters slot by slot (descriptive).**
  - Recurrence-only at a single slot j ≥ 2 changes as much as the full
    single-slot swap. Examples: sort 11-22% against full 12-24%;
    kth_biggest 11-19%.
  - So a perturbed thought propagates through the later thoughts it
    generates and reaches the readout through their keys.
  - Slots 0-1 are nearly inert in every module (≤ 5%). This is consistent
    with SLOT01-CONST.
- **Secondary modules agree:** knockout 16-46%, full_all 4-24%, donor
  answer ≤ 1.5%.
- **The parent agrees on the read path:** kv_readout ≈ full, and kv_slots is
  smaller. In the parent, though, removal is not uniformly costlier than a
  swap. In div, pair and closest the readout knockout changes fewer answers
  than full_all (for example div .287 against .368).

*Reading.*
- The answer depends on the slot keys being present. It uses several slots
  through a direct readout of their K/V, and the thought chain is built by
  the recurrence.
- What the thoughts carry is not a portable, within-module variable code.
  - Swapping a whole chain of thoughts between two problems of the same
    module makes the answer wrong more often than it makes it the donor's.
  - The pre-registered probe variables are not transferred at any kept slot,
    singly (C1 job 1) or jointly (multi-slot).
  - The thoughts behave like question-bound context that the readout
    combines with the question tokens. A mismatched chain corrupts the
    answer rather than redirecting it.
- What this does not rule out:
  - a code that is meaningful only jointly with the question (the readout
    computing f(question, thoughts));
  - a variable that the probes do not name.

### 5.4 Constraint: no BPTT across thinking steps

- Nothing in this study trains, and nothing propagates gradients backward
  through the thought chain to produce evidence.
- The DAS rotations in C1 are fit only on the intervention subspace at one
  site, on frozen weights, with held-out pairs. They are the one fitted
  object, so the lead approves them before any C1 DAS job runs. The
  probe-derived subspaces need no fitting.
- C4's JVPs run forward-mode only.
- Causal jobs (C1-C5) are queued only after the lead reviews this plan and
  ledger.

## 6. Engineering and provenance

- Source: commits on `ljepa-mech-20261029`. Each GPU job runs from
  `.worktrees/latent-jepa-frozen/mech_<what>_v<k>_20261029` (made with
  `git archive <commit>`, with SOURCE, SHA256SUMS, and chmod a-w).
- Outputs go to new `postraining/runs/ljepa_mech_*` directories. The tools
  refuse an existing directory.
- `mlq submit --name pg-ljepa-mech-<what> --max-parallel-runs 1 --priority 9
  --time-limit ≤30m`.
- Fail-closed checks: the deterministic reference reproduction; traced-forward
  parity; parity of the hook-free intervention rollout; checkpoint sha256
  against the `.sha256` file; corpus contract against the checkpoint.
- CPU tests cover only the parsers, exact intermediates, the candidate-set
  builders, the statistics and the probe code. No model runs on CPU.

## 7. Algorithm hypothesis ledger (skeleton; filled in step 6)

Status ∈ {untested, supported, refuted, inconclusive, underpowered}.

| id | family | prediction | intervention | observation | alternatives | status |
|---|---|---|---|---|---|---|
| PV-ptr | place_value | slot code for position k; swapping it → recipient digit at k′ | C1 on z_s / h[l, s], with donors k′ ≠ k and N′ ≠ N | C1 job 1: place (slot 1 block4) underpowered and null; left_index (slot 4 block3) cf .0008 (upper .0045), whole-state swap .0008. Multi-slot (all slots): probe cf ≤ .002; whole_all_z cf place 9/1228, left_index 26/1238 (upper .031) | readout reads k from the question tokens; the swap moves attention nonspecifically | inconclusive (multi-slot null, powered: weighs against a portable code) |
| PV-val | place_value | slot code for digit d; swapping it → donor digit | C1 | C1 job 1 (slot 3 input): cf .0024 (upper .0069), whole swap .000; probe and matched swaps change 15% and 11% of answers to other positions' digits (non-specific). Multi-slot (slots 1-7): probe cf .000; whole_all_z cf 2/1262 (upper .006) while changing 3.7% | digit copied by the answer readout, thoughts only gate | inconclusive (multi-slot null, powered: weighs against a portable code) |
| PV-len | place_value | slot code for length L; swapping it → N[L′−1−k] | C1 | C1 job 1 (slot 0 z): null, underpowered by the necessity ceiling. Multi-slot (slots 0, 2): probe cf .000; whole_all_z cf 18/1065 (upper .027) | length read from the question at the answer | inconclusive (multi-slot null, powered: weighs against) |
| PV-none | place_value | swaps leave the answer unchanged | C1, C5 | foreign −25 pp says the thoughts matter for *something* | thoughts as a constant bias needed in-distribution | untested |
| SORT-rank | sort | rank/π code; donor π′ → recipient elements in π′ order | C1 | — | partial ranks only (first element) | untested |
| SORT-elim | sort | answer-time elimination; v(remaining) > v(emitted) per step; duplicates from failed elimination | C2 values per answer step, C5 | behavioural duplicates dominate (motivation only) | decoder copy noise | untested |
| SORT-dir | sort | direction code; swap → exact reversal | C1 with opposite-direction donors | C1 job 1 (slot 5 h): cf .000 (upper .0084); whole swap changes 25% of answers, all to broken lists, none reversed. Multi-slot (all slots): whole_all_z changes 23%, cf 0/437 (upper .008) | direction read from the question at the answer | inconclusive (multi-slot null, powered: weighs against a portable code) |
| KTH-sort / KTH-elim / KTH-extreme | kth_biggest | k-code swap → (k′)-th element; slot-wise shrinking frontier; extreme regardless of k | C1, C2, behavioural | — | letter priors | untested |
| PAIR-bit / PAIR-ans | pair | the swap answer follows f(rel_r, bit_d) or f(rel_d, bit_d) | C1 with mismatched-relation donors | — | thoughts unused (no_think +0.8 pp) | untested |
| RND-bit / RND-place / RND-copy | round_number | swap → truncated ±ulp; rounded at p′; truncation errors | C1, behavioural | behavioural wrong direction .36 against .00; C1 job 1 round_up (slot 3 block1) and exponent (slot 6 h): cf .000 (upper .0063), whole swap cf ≤ .0155. Multi-slot: whole_all_z changes 13%, cf round_up 17/581 (upper .046), exponent 3/581 (upper .015) | — | inconclusive (multi-slot null, powered: weighs against a portable code) |
| DIV-reduce / DIV-copy | div | sign swap → negation; divisibility code | C1, behavioural | behavioural unreduced a/b .48 against .00; C1 job 1 sign (slot 4 block4): cf .000 (upper .008), whole swap 3.9% changed. Multi-slot: whole_all_z changes 14.5%, cf 2/462 (upper .016) | — | inconclusive (multi-slot null, powered: weighs against a portable code) |
| ADD-col / ADD-copy / ADD-nocarry | add_or_sub | carry code; operand echo; errors at carry columns | probes, behavioural, C1 on sign | — | — | untested |
| ADD-prefix / ADD-tree | add_sub_multiple | prefix subtotals or sub-expression values decodable beyond the prompt state | probes, behavioural | accuracy 7.4%, thoughts null | intermediates absent in a model that cannot do the task | underpowered (causal) |
| LIN-collect / LIN-elim / LIN-prior | linear_1d/2d | collected A, B (det) decodable; wrong answers = prior or echo | probes, behavioural | accuracy 12–14%, thoughts null | — | underpowered (causal) |
| REM-quot / REM-longdiv | div_remainder | q or partial remainders decodable | probes | accuracy 3.5% | — | underpowered (causal) |
| GCD-euclid / GCD-small | gcd | Euclid chain against the smaller operand or a factor | probes, behavioural, C1 | — | — | untested |
| SUPERPOS | all causal families | per-draw candidate entropy high (one state, many candidates) or I(s; c) dominant (separate trajectories) | C2 | I(s; c) 0.001-0.037 nats against a 0.6-1.6 shuffle null; per-draw entropy up to 1.37; sampled reward = per-draw target probability; temperature split: thought content is 0.1-7% of within-prompt reward variance (sort 19%), argmax answers under sampled thoughts equal the det answer in 75-100% of draws (sort 68%) | decoder temperature, rather than thought content, spreads mass (now the leading reading) | separate trajectories refuted; one-state superposition inconclusive (descriptive evidence favours decoder temperature) |
| KV-SCRATCH | all | KV-only patch carries the effect; latest-only hurts | C3 | r15438: kv_readout_all reproduces full_all within 0-4 pp in all 5 primary modules (Holm-rejected, nulls 0); kv_slots_all .001-.057; latest-only changes 15-44%, readout knockout 21-52% | the donor copies attend to the clean earlier slots (approximation); the swap effect is corruption, not transfer (donor answer ≤ 1.5%) | supported, within the documented K/V approximations: the effect of swapping in-module thoughts on the answer runs through the answer's direct reads of slot K/V, not through recurrence alone. What content is read is unidentified; no portable code for the probed variables (multi-slot null). The control is the paired own-thoughts null (a whole-K/V claim); the readout knockout is off-manifold and shows dependence on slot K/V, not use of their content |
| KV-RECUR | all | recurrence-only patch carries the effect; latest-only is harmless | C3 | latest-only changes 15-44% of answers at r15438 (Holm-rejected in all 5 primary modules); per-slot recurrence-only at j ≥ 2 changes as much as the full single-slot swap (descriptive) | the recurrence builds the chain, but the readout needs more than the last thought | refuted as the sole path (latest-only is harmful); the recurrence matters as the chain builder |
| BASIN | all | answer invariant out to α·σ along random directions, then jumps to a frontier candidate | C4 | — | the std head simply keeps σ below the basin radius | untested |
| SLOT01-CONST | all | slots 0/1 are constant "start" tokens with no content: swaps null, knockout costs only the in-distribution bias | C1, C3 | slots 0/1 decode to one constant token; C3 per-slot swaps at slots 0-1 change ≤ 5% in every module, against up to 24% at later slots | position tags used by later attention | inconclusive (consistent; descriptive only) |

## 8. Threats to validity

- **Low task accuracy.** A mechanism for a computation the model fails at
  cannot be measured causally. Causal claims are restricted to recipients the
  policy gets right, and the power is reported.
- **Input-explicit variables.** k, the direction and the relation are literally
  in the question. Decoding them proves nothing; only the C1/C3 causal
  contrasts count.
- **Off-distribution interventions.** Subspace swaps can leave the state
  manifold. The matched-magnitude and random-subspace controls, and
  same-value donors, bound this. The on-manifold whole-thought foreign swap is
  the reference.
- **No mid-training checkpoints** (§1). Statements about "what RL learned" are
  restricted to parent against end checkpoints plus the behavioural trajectory.
- **Interface co-adaptation** confounds cross-checkpoint transplants (§5.3 C5).
