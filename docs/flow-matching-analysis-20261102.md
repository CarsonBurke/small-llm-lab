# Flow matching for thought noise: end-to-end analysis

2026-11-02. Frozen a100@2000 (K = 100, 64-dim thoughts, N 16). Results are from `postraining/runs/` unless noted. FM4 through FM8 results are in the last sections.

## Summary

- **Flow matching has not been tested as a method, and it has not been rejected.** One fit failed: a row-weighted regression (FM2) with 133 rows per prompt, spread evenly over 100 slots.
- **Reward weights do carry direction at N 16.** A per-prompt shift from 16 rows gains +.42 pp [+.29, +.54] over its null, at matched norm, on held-out noise (FM3).
- **The direction is concentrated early, replicated by FM4, and mostly on slot 1 (descriptive).** The same shift and norm in the first 8 slots gains +1.13 pp [+.83, +1.48] over its null and +.90 over plain, because that null sits .23 below plain. This read was not registered in FM3, and norm 32 over 8 slots is 200% of the noise's energy there. FM4 replicated it at matched dose: phi .88 [.82, .94].
- **Other prompts do supply part of it, on slot 1 (FM6, registered).** Signed module and neighbour tables read +1.38 and +1.21 pp on q_mid prompts, 25-29% of the per-prompt oracle, on fresh prompts. The shared part sits in a few modules, mainly place_value. A linear ridge head on the row state did not pass (+.42 [-.01, +.86]).
- **A deployable readout carries it (FM7, registered).** Each row's own slot-1 state looks up its 64 nearest prompts in a bank of train rollouts, with no backbone call. It gains +.99 pp [+.53, +1.48] on fresh q_mid prompts, 22% of the oracle and .96 of the prompt-mean table. Linear heads get about half of that on two prompt sets. Neither ridge choice nor norm allocation explains the gap; it sits mainly in place_value.
- **It transfers to sealed and beats plain sampling (FM8, registered).** Built from train, it gains +.65 pp [+.22, +1.09] over its null on sealed q_mid prompts, 13% of the oracle. On unselected prompts it gains over plain: sealed +.28 [+.05, +.56] on .078, dev +.79 [+.45, +1.17] on .179. That is with no training, measured on sampled q. It is mostly a module-level lookup (75% of neighbours share the row's module), strongest in lcm, gcd, place_value and div.
- **Flow over a mean has no evidence either way.** Covariance tilt energy cannot be resolved at this data rate. At first order a conditional generator gains only what its mean gains. The readout is that mean, and the oracle's remaining 87% is not shared at this bank size, so no flow job is funded yet.

Corrections to my earlier statements: "thought flow stops here", "the tilts did not generalize" and the seen-prompt reading all went past the evidence. They are withdrawn in `NOTES.md`.

## Mechanism

Each step below names what FM2 did and the failure it allows.

**Sampling and conditioning.** At slot s the rollout reads h_s, draws y_s, and writes z = mu + sigma y_s (`text.py:720-735`). So y_s is drawn after h_s, and under behaviour y_s is independent of h_s. FM3 confirms this: held-out linear R2 of y_s from within-prompt h_s is about 0.

**How earlier noise enters h.**

| Slot | 0 | 1 | 2 | 5 | 10 | 25 | 50 | 99 |
|---|---|---|---|---|---|---|---|---|
| Within-prompt share of h variance | 0 | .07 | .02 | .09 | .34 | .67 | .71 | .64 |

Linear R2 of earlier noise from within-prompt h is .017-.020 at lag -1 and about .001 at lag -2 or further. By slot 25 most of the variance in h is row-specific, so h can identify a training row. That is a route for memorization. Linear decoding is weak, so what the row-specific part encodes is not established. In early slots h is close to a prompt-level variable.

**Reward weights.** w = (N a)+, the positive part of MaxRL's coefficient, shared by all slots of a row.

- 27.8% of rows have positive weight.
- Kish share over rows is .050, so FM2's 5.12M row-slot pairs are about 258k effective.
- Prompts in q_mid (37%) hold 97% of the mass. Weighted sampling puts FM2's fit almost entirely on them.

**Tilt target.** With nonnegative weights, CFM's population minimizer generates pi(y | h) E[w | y, h] / E[w | h]. Papers prove this for exponential or nonnegative weights with a fixed function of the sample (QIPO Thm 4.1 and 4.3; FMER Thm 1). Here w depends on sibling rollouts, and h is shared across a row's weights. That extension is my inference. The population target exists; the question is what a finite fit recovers.

**Loss and gradient path.** The target is detached, with no gradient through thoughts, the solve or the backbone. Under Adam, gradient noise moves weights whatever the signal's size, so a fit can reach large outputs from noise alone.

**Inference.** The head reads h at each slot of a new row, then shifts the draw. Gain 1 is the fitted law; larger gains extrapolate.

**Signed first-order flow is a mean head.** On the trig path, E[a u | y_t] = (π/2) κ cos(πt/2) g integrates exactly to κ g. So at first order a signed flow is a signed mean head, and it is the small-ε limit of covered weights 1 + ε a. Flow content begins at a's second Hermite term. This derivation is mine; no paper states it for this setup.

**Why early slots could carry more.** A shift d moves q by d.g, with g = E[(q - qbar) y]. Restricting to a fraction a of the slots at fixed norm gives gain ratio φ/√a, where φ is the range's share of ‖g‖². Uniform g predicts .283; FM3 observed 2.71 [2.24, 3.28], which implies φ about .77, or .62 from the gain over plain. Both assume linearity, which 200% noise energy strains. Other evidence: within-prompt positive-weight signal in the first decile of slots is .267 against a null of .018, and later deciles are noise; TL1's replay of an 8-slot prefix took +.79 of +2.47, about .32. The .32 and the .62-.77 are in tension and come from different fits and norms. Sequential per-slot tilts are also not the joint row tilt; none of these reads separates them. Linear decode of earlier noise was not measured in slots 0-7, and slot 1's larger within-prompt share than slot 2's is unexplained.

## Why FM2 failed on seen prompts with new noise

Raw fits from `ljepa_thought_flow_fm2_v1_20261102/summary.json`, reproduced exactly by the control run:

| Arm | Train tail | Held-out | No residual | Excess |
|---|---|---|---|---|
| flow, true weights | 154.56 | 159.36 | 157.79 | +1.57 |
| flow, permuted | 154.67 | 159.33 | 157.83 | +1.51 |
| flow, uniform | 157.92 | 157.84 | 157.84 | +.0007 |
| mean, true weights | 59.86 | 66.09 | 63.93 | +2.16 |
| mean, permuted | 59.96 | 65.95 | 63.92 | +2.03 |

Train tail uses the live head and held-out uses the average head, so the train gap is not exact. Held-out rows are the last 5%, which are also unseen prompts.

Separating the causes:

| Candidate | Evidence | Status |
|---|---|---|
| Overfitting, row or prompt | Permuted weights fit and overfit the same amount; uniform weights do not. Held-out rows are also unseen prompts, so this cannot say whether the memory is of rows or prompts. Permuted and uniform also differ in how often rows repeat under weighted sampling | Overfitting measured; its object is not. Needs a same-prompt, new-noise loss |
| Prompt-level memory | 460k parameters over 38,400 prompts x 6400 dims cannot hold an unstructured per-prompt tilt | Arithmetic only, for unstructured tilts. Teacher-target capacity of the head was not measured |
| Row noise invalidates the memory | Fresh noise gives new h after the early slots, so a row-specific map does not apply | Inferred from the share table; not separately measured |
| Target dilution | 92% of row-slot pairs are after slot 8, where the signal appears weak | Depends on FM4 replicating |
| Statistical bandwidth | Per-prompt shifts gain about as sqrt(N) at fixed norm: n128/n16 2.84-2.88 [2.28, 3.73] against 2.83; n32/n16 1.29 against 1.41; n128/n32 2.23 against 2 | Measured for per-prompt shifts. It describes those, not FM2's failure, since FM2 fits across prompts |
| Too small a target | Loss excess cannot resolve a signal of this size, and no fit metric showed it | Cannot be read from these fits |
| Optimization | No evidence for or against. A closed-form linear head (TL2) on all slots also failed, so thinning rows alone is unlikely to be the main cause | Open |
| Identifiability | Under behaviour y_s and h_s are independent, so only weights couple them. A tilt shared across prompts may be small because training already moves the actor's mean (untested claim in NOTES 2026-11-01) | Open; this is what the tables measure |
| Measurement | Seen control's +1 pp bar at gain 1 was above the oracle's interpolated +.52 pp. Its intervals still exclude +.52 at gain 1 and +2.08 at gain 4 | The bar was wrong, part of the read stands |

**What the seen control means.** It could not separate memorizing a prompt's tilt from reading a shared one, so it does not show a generalization failure. By construction it was close to a 16-row read on a twelfth of the slots, through a head with no capacity to store it per prompt.

**Unresolved read.** Mean at gain 8 minus null, +.24 pp [+.05, +.42], sits on a null that dropped .20 below plain. No fit reached norm 32, so none of these reads is matched to FM3's or FM4's. FM4's tables ask a different question (shared direction from other prompts) and do not settle this one.

## Measurement audit

Independent red-team review changed the design before any FM3 GPU time.

| Finding | Resolution |
|---|---|
| Recorded states were views of a graph buffer | Cloned, and FM3's first chunk checks parity against replayed states (max 1.6e-4) |
| Covariance estimator computed ‖S‖² - k rather than ‖S - I‖² | Fixed, with a planted-signal test |
| Stein estimate biased by 15/16 | Divided by N - 1 |
| Within-prompt energies and spectrum unpowered | Demoted to descriptive; spectrum dropped |
| Reads at fixed lambda not comparable, and at off-manifold norm | All reads at norm 32, one seed per chunk |
| Float32 normalization lost tiny coefficients | Double precision, with a test |
| Neighbour energy standard error too small | Replaced by transfer reads from separate prompts |
| Claim "gain 8 is the valid comparison" | Withdrawn: norms differ and the oracle saturates |
| M² about .03 per prompt | Order of magnitude only; it assumes w proportional to q |

Instrument checks: n128 at norm 32 gives +1.18 pp against about +1.0 predicted from TL1. All nulls sit within .1 pp of plain except the early null (-.23 [-.48, +.03]). Limits: one checkpoint, a100's reader, prompt-mean h for neighbours, and a sampled-q read rather than deterministic evaluation.

**Gains on sampled q do not yet reach deterministic evaluation.** That read comes only after a deployable shift exists.

## FM4 design audit

Audited against the source and FM3's raw per-prompt file; nothing has been run. Numbers below are FM3's, used for power.

| Decision | Finding | Resolution in schema v2 |
|---|---|---|
| Instrument | The original checked first-8 only, which passes at phi about .12 | n128 all minus null, as FM3 did |
| Early dose | Norm 32 over 8 slots is 200% of noise energy, where FM3's null fell .23 | Equal-dose cell, norm 9.05, 16% of energy in those slots as in the all-slot cell |
| phi | The dose ratio equals phi only if the early energy share r is .08; concentrated signal raises r and biases it low | Each prompt's dose effect times sqrt(r / .08). Still first order, and a ratio over unit-norm prompts rather than a mass-weighted share |
| Table power | First-8 q_mid per-prompt SD 8.50 pp gives half-width about 1.05 on 373 prompts, so Bounded could not fire and Shared needed about +1 pp | Cross-fit over all 240 chunks, reads on 1024 q_mid prompts past the oracle panel's chunks, same read count, fit grows from 156 to 180 chunks. Half-width about .64 if tables share that 16-row oracle's SD; no first-8 table SD exists, and FM3's all-slot tables had 3.4-4.1, so this is a rough guide |
| Table variance | The CI bootstraps prompts with fitted tables fixed, and folds overlap 2/3, so chance overlap with g can pass | Not fixable at this budget. Disclosed; a pass only licenses a fresh head read. Fold means reported |
| Fold gate | "Positive in all four folds" would reject a real +.8 about a quarter of the time and adds no independent evidence | Dropped |
| Reliability | A single null with no margin passes by chance; slot cosine SD is about .044 | Cosine at least .1 above the largest of four null draws. The .1 margin is a judgement, not derived. The gate describes half-size tables (about 104 chunks) on the oracle panel's states, not the 180-chunk tables read on q_mid prompts |
| Neighbour identity | Neighbours may be templated near-duplicates or just the module | Same-module share per slot recorded, with its chance level. Exact-duplicate rate is not measured |
| Bonferroni | Share limits used a 95% interval | 98.3% over the three tables; the denominator is bootstrapped independently, on separate prompts |
| Loss on kill | Results were written only at the end | Partial oracle reads saved every 8 chunks. Table reads are saved only at the end |
| Logging | Readback must cover startup | `DiagnosticEvents` opens before the model loads; chunk, read and table_read progress, then `results/*`. All to the main `postraining/runs/` directory |

Budget: 192 s collect plus 864 cell-chunks at about .52 s gives about 650 s, projected from FM3 under a 900 s limit. Peak memory about 12 GiB. The output directory keeps its `_v1_` name because 16580's command is preserved; the schema field says v2.

Still open: tables are read only at norm 32, so a table's small-gain value is extrapolated. q_mid is one policy's stratum. Shifts are full-prompt reads rather than anything a head has produced.

## Red-team resolution

| Review | Objection | Status |
|---|---|---|
| 1 | Aliased states, covariance estimand, Stein bias, unpowered energies, read norm, float32 | Fixed before FM3; see audit table |
| 2 | phi mechanism uncited, +.90 omitted | Fixed in Mechanism and Summary |
| 2 | FM4 lacks n16, all-slot, per-range nulls, equal dose | Added, except the range cells, which have no null and are descriptive |
| 2 | Instrument and replication | Fixed; see FM4 audit |
| 2 | Branch (3) unreachable; +.3 not scaled | Scaled by the 10% share and helped by cross-fit, not fully fixed. At half-width .64, Bounded needs an n128 first-8 q_mid gain of about 6.4 pp even at zero table effect, and that cell is unmeasured; at phi .32 the linear estimate is 3.6. Bounded may not fire, which reads as unresolved |
| 3 | Panel overlap with oracle prompts made "separate prompts" false | Fixed: panel skips the oracle chunks |
| 2 | Signed objective misdescribed | Fixed: signed flow is a signed mean head at first order, and it ranks first as a mean head |
| 2 | Causal table overclaims | Fixed: overfitting measured, object not; same-prompt new-noise loss is step 3 |
| 2 | Early-slot credit bypasses transfer | Withdrawn; it must generalize through mu(h) |
| 2 | Sequential vs joint tilts, slots 0-7 decode, slot 1 vs 2 | Open and stated under Mechanism |
| 2 | QIPO 16 and FMER 8 candidates | Reported by first readers (QIPO L2403, FMER Table 5); second reviewer's spot-check did not confirm. Treat as unverified |
| 3 | Bonferroni share, reliability, fixed tables, r, seen-batch guard | Fixed, except fixed-table variance, which is disclosed |
| 4 (FM5) | Noise table of either sign could pass Shared | Cosine gate added; it was then shown unable to see a 12% share. Kept as registered, not reinterpreted; dropped in FM6 with reasons |
| 4 (FM5) | Norm 8 lowers slot 1's dose against FM4's table | Corrected: FM5's gain is variance and resolution, not dose |
| 4 (FM5) | h share peak and ".78 of n128" | Corrected to a local bump and .63 of non-additive range sums |
| 5 (FM6) | Ridge chosen for RMS-scaled shift, read per-row normalized | Head now deployed at fixed RMS 8, the shift its criterion scores |
| 5 (FM6) | Best table picked after the read; "linear suffices" from a null difference | Comparison fixed to signed module; no sufficiency claim |
| 5 (FM6) | place_value SE | Corrected to 1.25 |
| 6 (FM7) | Ratio of row to reference needs pairing | Paired bootstrap ratio |
| 6 (FM7) | Head norms unlogged; ridge choice untested | Per-prompt shift norms logged; fixed-ridge head added |
| 6 (FM7) | Branch (4) overclaimed "state lacks it" | Restated: only the readouts tested here |
| — (FM7 raw) | Constant-share diagnostic | Invalid: h has a nonzero mean, values exceed 1. Not read |

Numbers in this report were re-read from `summary.json` of FM2, the seen control and FM3 in this pass. FM3's q_mid Bonferroni intervals were recomputed directly from `per_prompt.npz`, with no model.

## Papers

Read in full (figures not inspected). Claims are the papers'; applicability is my inference.

| Paper | Signal source | Weight | Fit to N 16, no critic |
|---|---|---|---|
| QIPO | Learned Q, 16 candidates per state | Exponential; proof of tilt | No. Tilt identity reusable |
| QVPO | Learned Q, 64 candidates | A+ like ours, with argmax | No |
| FMER | Learned Q, 8 candidates, d 3-17 | Exponential with ESS control | No. ESS control would select on noise here |
| FPO | Learned critic, 2048+ envs | Signed PPO ratio | No |
| ReinFlow | Critic with GAE, large batches | Signed | No. Failed at 3.08% base success |
| FQL | Learned Q, pathwise action gradient | None | No. FAWAC, its weighted baseline, scored low |
| NSPG | Action-space Q ensemble | Signed score modulator | No |
| FLaRe | Supervised codes, CE through a 10-step rollout | Verified traces, binary | No BPTT is a conflict. Selection without the answer loss showed no gain |

None gives a variance or sample-complexity result against action dimension, and none reports a critic-free setup with one terminal reward. So **flow RL evidence in these papers is not evidence for or against our regime**: their signal comes from what we lack. FLaRe's no-answer-loss ablation is the closest analogue and also shows no gain, on one seed.

## Adaptations under N 16, no BPTT, cheap inference

Each must beat its matched simple baseline, the early-slot table or mean head. Ranked by what today's evidence supports; all but item 4 depend on a shared direction existing, which FM4 tests.

1. **Signed mean head on early slots, with flow only on its residual.** Regress on a·u or on a·y directly. By the derivation above these are the same first-order object, so flow is not the first step. FM3 measured signed at +.17 pp [+.10, +.25] over positive at matched norm on 16 rows, a per-prompt read. That does not show a head can reach it. The target is my inference: a linear-response velocity, not a density-preserving tilt, and QIPO's construction does not cover it. FPO's and ReinFlow's signed forms act on likelihoods.
2. **Early-slot restriction for a positive-weight fit.** Fit and sample only the first slots. It removes most row-slot pairs, keeps head evaluations to at most 8 per NFE per rollout, and h there is near prompt level, which shrinks the row-memory route. Needs FM4's replication.
3. **Per-prompt mass balance.** Normalize weights within a prompt, or use inverse-variance weights. This changes which prompts dominate; effects so far live in q_mid regardless.
4. **Early-slot credit in training, no head.** The n16 result needs reward at inference, so it cannot be deployed. Restricting thought credit to early slots is a training question, and it does not bypass transfer: actor credit must still generalize through mu(h). A prompt-specific FM4 result would not license it. Earlier "sparse" credit (15837) used a different slot choice and did not pass.

Not credible here: critic-based methods (Q-weighted, FQL, ReinFlow) under "no critic" constraints, ESS-targeted temperature, BPTT through thoughts, and larger N.

## Next steps, in order

1. **FM4 done; FM5 next.** See the end of this report.
2. **One signed slot-1 mean head, only if FM5's Shared fires.** Against the FM5 table and a permuted null, with flow on its residual only. One job under 15 minutes. Prediction: the head falls below its table unless it fits what the table averages.
3. **Same-prompt new-noise loss, added to whichever fit runs next.** Separates row memory from prompt memory. No standalone job.
4. **Deterministic evaluation** of whichever shift passes, on dev and sealed.

## FM4 result

Job 16580, `postraining/runs/ljepa_thought_early_transfer_fm4_v1_20261102`, 740 s, tests passed. Plain q .1770.

| Read | Result | Reading |
|---|---|---|
| n128 all minus null | +1.20 pp [+.98, +1.43] | Instrument passes |
| Equal-dose first 8 minus null | +1.06 pp [+.86, +1.27] | Replicates on new prompts |
| phi | .88 [.82, .94]; uniform .08 | Above the .62-.77 implied by FM3 and well above TL1's .32 |
| Slot table, q_mid, Bonferroni | -1.33 pp [-2.06, -.57] | CI conditional on a fixed table; not read as harm |
| Module table | +.30 pp [-.40, +1.01]; share upper limit .166 | Neither Shared nor Bounded |
| Neighbour table | +.05 pp [-.67, +.77]; share upper limit .122 | Neither Shared nor Bounded |
| Split-half cosines | slot .041, module -.041, neighbour -.007 | Inside the nulls (largest .042, .050, .032) |

**Registered reading: table noise dominates, so sharing is unresolved, not "prompt-specific".** Oracle first-8 q_mid was +6.32 pp, which sets the 10% bar at .63.

**Descriptive: the concentration is one slot.** At equal per-slot dose, minus plain:

| Slots | 0 | 1 | 2-3 | 4-7 | 8-19 | 20-99 |
|---|---|---|---|---|---|---|
| Gain, pp | +.08 | +.89 [+.72, +1.06] | +.08 | +.10 | +.09 | +.16 |

Slot 1 alone is .78 of n128's all-slot gain, or .63 of the ranges' sum, since these reads are not additive (1.40 against 1.14). This was not registered and the cause is unknown. Compressed positions do not distinguish it. FM3's h share has a local bump there (.07, then .02 at slot 2) and FM4's neighbour module share peaks there, so slot 1 is unusual, without an explanation.

**What changes.** "Early" in this report should be read as "slot 1", pending FM5. The first-8 tables' reads and cosines carried noise from seven other slots. FM5 lowers that variance; it does not raise slot 1's dose, so this is about resolution, not a claim that FM4 missed a large effect.

## Decision after FM4

FM5 tested slot 1 directly; its result and the decision follow.

## FM5 result

Job 16711, `postraining/runs/ljepa_thought_slot_one_transfer_fm5_v1_20261102`, 502 s, tests passed. Plain q .1650. All reads are q_mid unless marked.

| Read | Result | Reading |
|---|---|---|
| n128 slot 1 at 3.2, all prompts | +.89 pp [+.71, +1.09] | Replicates FM4's +.89 exactly |
| n128 slot 1 at 8 (oracle) | +5.02 pp [+4.15, +5.97] | 10% bar .50 |
| n16 slot 1 at 8, all prompts | +.65 pp [+.46, +.84] | Per-prompt N16 direction holds on one slot |
| Module table | +.61 [+.08, +1.16], share .121 [.014, .239] | Effect and share pass; cosine -.050 fails |
| Neighbour table | +.62 [+.10, +1.18], share .124 [.018, .249] | Effect and share pass; cosine .017 fails |
| Slot table | -.71 [-1.37, -.07] | Negative again, as in FM4 |
| Signed module, signed neighbour (95%, descriptive) | +.98 [+.48, +1.51], +1.06 [+.54, +1.58] | About 20% of the oracle |

**Registered reading: unresolved.** Shared fails only on the cosine gate, and Bounded fails because the upper limits are .24-.25.

**The cosine gate was my design error.** At a read share near 12%, a table's cosine with the true direction is of order .1. The split-half cosine of half-size tables goes as its square, about .01, below the nulls' spread. So the gate could not see what the read sees. I record the registered outcome rather than reinterpret it.

**Raw analysis: the shared part is sparse across modules.** This rebuilds the table panel's order from `cross_fit_panel` and runs no model.

| Module (FM5 panel prompts) | Signed module, pp | Slot table, pp |
|---|---|---|
| numbers__place_value (124) | +5.55 +- 1.25 | -3.22 |
| arithmetic__div (34) | +3.85 | +2.68 |
| numbers__lcm (43) | +1.67 | +.57 |
| numbers__gcd (75) | -.01 | -3.92 |
| comparison__kth_biggest (113) | +.13 | -1.51 |

- **Concentration.** Place_value is 68% of the panel's +.98, and the top five modules are 99%.
- **The per-prompt oracle is not sparse.** It gains +2.4 to +4.6 pp in every module checked (FM4). So per-prompt direction is everywhere, and sharing within a module is the exception.
- **Place_value replicates on independent prompt sets, checked after choosing it from FM5.** Module table: FM3 all slots +.75 +- .58; FM4 first 8 +2.36 +- 1.16, signed +3.52 +- 1.68.
- **The global mean table is negative on place_value in all three runs.** It is also negative on gcd. That is consistent with modules wanting different directions, so a global average hurts some of them. It is not shown to be the cause.
- **The cosine gate was diluted twice.** A 12% read share implies a cosine with the truth of order .1. The signal also lives in about an eighth of the prompts. So a whole-table split-half cosine near .01 is what a real effect predicts.

## Decision after FM5: FM6

Job 16775, queued behind tests 16774. Rule and review responses are in `NOTES.md`.

- **What it tests.** It confirms the signed slot-1 module and neighbour tables on fresh prompts, with no cosine gate. In the same job it reads the first deployable shift: a signed ridge head x W on the row's own slot-1 state.
- **The head.**
  - Fit from sufficient statistics, cross-fit by fold.
  - Ridge chosen inside the fit folds by held-out alignment, which is the first-order gain at fixed RMS.
  - Scaled to RMS 8, the shift that criterion scores.
  - Cost: one 513 x 64 product per row, no backbone call, no BPTT, N 16 weights.
  - At first order it is exactly the signed mean that trig-path flow reduces to (Mechanism). So it is the simple baseline flow must beat.
- **Branches.**
  - A table replicates and the head passes: deterministic dev and sealed read of the head at small gains.
  - A table passes, the head fails, and head minus signed module has its CI below zero: nonlinear head on slot 1, with flow compared against it. This is the first place flow has a measured target and a matched baseline.
  - All fail: table and head work stops for a100 at this data rate, and the question becomes why slot 1 carries value.
- **Forecasts.** Confirmation 60%, head 35%.


## FM6 result

Job 16775, `postraining/runs/ljepa_thought_slot_one_head_fm6_v1_20261102`, 476 s, 19 tests passed. Plain q .1706. All reads are q_mid, Bonferroni over three.

| Read | Result | Reading |
|---|---|---|
| Oracle, n128 slot 1 at 8 | +4.77 pp [+3.95, +5.63] | Instrument |
| Signed module table | +1.38 [+.78, +1.99], share .29 | **Confirms FM5 on fresh prompts** |
| Signed neighbour table | +1.21 [+.68, +1.75], share .25 | Confirms |
| Linear ridge head on row h | +.42 [-.01, +.86], share .088 | Fails |
| Head minus signed module (95%) | -.95 [-1.46, -.48] | Registered branch: not linearly readable |

**A shared slot-1 direction from other prompts is now established.** It was registered and confirmed, at 25-29% of the per-prompt oracle on q_mid prompts. That is the first measured target for a head or flow in this line, with N 16 weights, no BPTT, and no inference cost beyond the shift.

**The head's failure is mostly one module, and the folds point at the ridge choice.**

- **place_value:** signed module +8.41 +- 1.31, signed neighbour +5.40 +- 1.00, head -.26 +- .72.
- **Outside place_value:** signed module +.66, neighbour +.79, head +.49.
- **Where the head works:** lcm (+4.30) and div (+5.73).
- **By fold:** the head read -.01 and -.13 where held-out selection took ridge 100 and 10, and +.99 and +.84 where it took .01, near the tables. A heavy ridge shrinks the head toward its unpenalized constant, a global mean, and FM4 and FM5 found the global mean harmful on q_mid.

So the registered "not linearly readable" has two untested rivals: the ridge choice, and how the head spreads its norm. The state the head reads also carries row noise that the tables' prompt-mean query averages away.

## Decision after FM6: FM7

Job 16781, queued behind tests 16780. Rule and review amendments are in `NOTES.md`. Each cell is read against a permuted-weight null on fresh q_mid prompts:

- **Reference:** the signed neighbour table queried with the prompt-mean state.
- **neighbour_row:** the same bank queried with each row's own state during the read. This is a deployable nonparametric head: a 64-nearest lookup, no backbone call.
- **head:** FM6's ridge head.
- **head_unit:** the ridge head at norm 8 per row.
- **head_fixed:** the ridge head at a fixed ridge of .01.

| Branch | Measured by | Next |
|---|---|---|
| A deployable readout passes | Its own CI and share | Deterministic dev and sealed read, then flow compared against that readout on its residual |
| Ridge choice was the failure | head_fixed minus head above zero | Fixed-ridge linear head is the baseline |
| Norm allocation was the failure | head_unit minus head above zero, and head_unit within reach of the reference | Per-row head |
| Row state noise costs readout | neighbour_row against reference, paired ratio | Quantified; weak by prior, since slot 1's within-prompt share is .07 |
| All four fail, reference passes | — | These row readouts do not carry it. A nonlinear readout fit on rows is untested, so this does not show the state lacks it |

Forecasts: neighbour_row 50%, head_fixed 45%, head_unit above head 35%.

## FM7 result

Job 16781, `postraining/runs/ljepa_thought_slot_one_readout_fm7_v1_20261102`, 444 s, 11 tests passed. Plain q .1627. All reads are q_mid, Bonferroni over four.

| Read | Result | Reading |
|---|---|---|
| Oracle, n128 slot 1 at 8 | +4.44 pp [+3.66, +5.29] | Instrument |
| Reference, signed neighbour by prompt mean | +1.03 [+.59, +1.45] | Panel valid |
| neighbour_row, by each row's own state | +.99 [+.53, +1.48], share .22 [.12, .36] | **Passes: deployable readout** |
| Row over reference, paired | .96 [.80, 1.21] | Row noise costs nothing measurable |
| head_unit minus head | -.005 [-.11, +.10] | Not norm allocation |
| head_fixed minus head | +.006 [-.31, +.31] | Not the ridge choice |
| head, head_unit, head_fixed | +.55, +.54, +.55, share about .12 | Descriptive: about half the readout |

**What this establishes.** A shift computed at inference from the row's own slot-1 state carries the shared direction at the strength of the prompt-mean table. It is a 64-nearest lookup in about 7700 stored prompt states, with no extra backbone call, N 16 weights from 128-row groups, and no BPTT. So the earlier worry that row noise would spoil a deployable head did not materialize.

**What it does not establish.**

- It is measured on held-out train prompts from the same plan, not on dev.
- It is a frozen-policy shift, not a trained policy. Whether the gain survives as a training target is a separate question.
- The linear head's gap is concentrated, not general.
  - On place_value, the readout gains +4.24 per prompt and the heads -.9 to -2.0.
  - On div (+3.9 against +1.0) and lcm (+4.8 against +2.6), the heads lead.
  - By fold, the head read .98, -.63, .55 and 1.28. Fold 1 is low even at the fixed ridge, so FM6's "heavy ridge reads near zero" pattern is partly a fold effect.

The constant-share diagnostic was invalid (h has a nonzero mean, so the bias column does not isolate a global mean) and is not read.

**For flow.** A conditional generator is worth fitting only where a mean readout leaves structure. Two places now qualify as candidate residuals, both descriptive:

- place_value, where a linear map fails and a local average works;
- div and lcm, where local averaging loses to the linear map.

Before any of that, the readout itself has to transfer off the train plan.

## Decision after FM7: FM8

Job 16785. The rule is pre-registered in `NOTES.md`. FM7's registered next step was a deterministic dev and sealed read. I replaced it for two reasons:

- **Power.** A deterministic panel's half-width is about .45 pp. The expected all-prompt effect is about .37 x 1 pp, minus any off-target cost, so a deterministic read could not resolve it.
- **Dev is not held out.** Dev is a hash split of train's source, so a dev q_mid read would repeat FM7.

FM8 builds the bank from 240 fresh train chunks and reads on sealed prompts, a harder interpolate split:

| Read | Question |
|---|---|
| Sealed q_mid, row8 against null and oracle | Does the train bank carry slot 1's direction off the train distribution? |
| Unselected sealed and dev panels, row4 and row8 against plain | Is it worth deploying as an inference shift, and at what dose? |
| k 8 and k 256 against k 64 | How local should the lookup be? |
| Without place_value; own-module neighbour share | Is a pass mostly one module's template lookup? |

**If the readout transfers but does not beat plain on unselected prompts,** its use is as a training target, not an inference shift. That is where a learned conditional generator, the flow, would enter: fit to the readout's residual, not to raw weighted noise.

## FM8 result

Job 16785, `postraining/runs/ljepa_thought_slot_one_sealed_fm8_v1_20261102`, 726 s, 11 tests passed. The bank holds 7680 train prompts. 1024 sealed q_mid prompts (share .226) have plain q .333.

| Read | Result | Reading |
|---|---|---|
| Sealed oracle, n128 slot 1 at 8 | +4.93 pp [+4.45, +5.45] | Instrument |
| row8 minus null, sealed q_mid | +.65 [+.22, +1.09], paired share .131 [.045, .217] | **Transfers** |
| row8 minus plain, sealed q_mid | +.42 [+.02, +.80] | Beats plain where it is selected |
| Unselected sealed, row4 / row8 minus plain | +.18 [+.03, +.36] / +.28 [+.05, +.56], plain .0776 | **Deployable at norm 8** |
| Unselected dev, row4 / row8 minus plain | +.49 [+.29, +.71] / +.79 [+.45, +1.17], plain .1795 | Same, larger |
| k 8 / k 256 minus k 64 | -.13 [-.41, +.15] / +.08 [-.16, +.32] | Locality does not matter here |
| row8 minus null without place_value | +.36 [-.04, +.78] | Not only place_value; unresolved alone |

Panel intervals are 95% and not corrected over the four reads.

**What this establishes.**

- A slot-1 shift read at inference from the row's own state raises sampled expected exact match on held-out sealed prompts. It costs one nearest-neighbour lookup per row in about 7700 stored train states.
- It needs no training, no BPTT and no extra backbone call. Its weights come from N 16 groups of 128-row rollouts.
- The off-target cost I expected did not appear: the norm-8 null sat only .04-.11 below plain on unselected prompts.

**What limits it.**

- **Module lookup.**
  - 75% of a row's neighbours share its module.
  - The gain sits in lcm (+8.15), place_value (+3.21), gcd (+3.12) and div (+2.74).
  - It is near zero in comparison and round_number, although their per-prompt oracle is +3.9 to +5.7.
- **Share.** The sealed share, .13, is lower than train's .22.
- **Metric and scope.** It is measured on sampled q, not deterministic accuracy, with one checkpoint, one slot and one bank.

**For flow.** The per-prompt oracle is 7.5 times the readout, and that remainder is not shared at this bank size. A conditional generator fit to weighted noise gains, at first order, what its mean gains, and that mean is now the readout. So a flow job is not justified by these results.

The informative next questions, neither queued yet:

1. **Is the readout limited by data?** Subsample one bank at fixed sealed prompts and see whether the share grows with bank size.
2. **Does the shift survive as a training target?** Distill it into mu at slot 1, so the policy carries it without a bank.
