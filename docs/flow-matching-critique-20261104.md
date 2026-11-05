# Flow matching: requested versus built, and what to do next

2026-11-04. Sections 1-6 are the pre-run analysis, kept for its evidence; section 0 is what was measured and takes precedence where they differ. No sealed outcome was newly read for a decision. One seed throughout; CIs cover prompts only.

## 0. RL1 result and where it leaves the work

**A bounded reader diagnostic, contaminated by design.** Not an accuracy result, not evidence about flow, and the checkpoints are not for deployment. One seed, 1000 iterations per arm, dev only, no sealed read. Jobs 17742 and 17862 (train), 17859 and 17863 (reads), 17744 (asked). Block 0 holds the expression's final reduction, never its result.

| On 628 clean dev expression prompts | Accuracy |
|---|---|
| Real block | .0796 |
| Same weights, gates zeroed | .0382 |
| Same weights, another prompt's block | .0303 |
| Scrambled arm, trained on foreign blocks | .0605 |
| Scrambled arm, gates zeroed | .0573 |
| T0@2000 asked the final step | .0382 |
| T0@2000 on the full expression | .0462 |

| Paired difference | pp | 95% CI |
|---|---|---|
| Real minus trained scrambled | +1.91 | -.32, +4.14 |
| Real minus gates zeroed | +4.14 | +2.07, +6.21 |
| Real minus foreign block, same weights | +4.94 | +2.55, +7.32 |
| Real zeroed minus scrambled zeroed | -1.91 | -3.82, 0 |

Validity: `block_decodes` 1.0; step 0 matches T0 in both arms (clean .0462, other modules .3016); `latent_jepa` is identical across the two snapshots. Gate telemetry came back empty, so opening is inferred from the accuracy gap.

What this supports:
- The reader responds to the true block on the same weights.
- Against the matched arm, the content's value at 1000 iterations is not separated from zero. The upper limit still admits about +4 pp.
- Within-weights gaps overstate value, since the real arm's closed-gate accuracy sits below the scrambled arm's.

What it does not support:
- **It is not a proof that content generation is useless.** The real arm was still rising: clean .0446, .0557, .0685, .0812 at +250 to +1000, against scrambled .0446, .0494, .0430, .0605. One short run on one budget cannot separate slow from unusable.
- It says nothing about a flow, since no flow ran. It tests one kind of content, the final reduction, on 3 of 18 modules.
- Expression-only training damaged other modules (.3016 to .126 real, .189 scrambled). That is a cost of this control's restricted pool, and it also means these arms are not a recipe to continue.

My first summary said RL1 "removes the case" for a generator. That was too strong. FM11 is not ruled out; there is simply no measured content for it to target yet, so it does not come next.

**Inference, not a test:** with only one operation left the reader reaches .08 while a gold-answer block is copied to .95 (16153), and asking the step directly gets .038. So computing the step looks like the limit on this reading.

### Next test: can this model learn to compute at all?

The primitive CE diagnostic (section 4, PC1), dev only. It teaches K=0 small-integer cells and verified steps with a mixed batch, keeping plan rows so other modules stay trained, and it reads cells whose normal form was held out.

How it advances learned-latent think100 and no-VAE flow: think100 and a flow both need thoughts holding something the model computed, and a no-VAE flow's targets are encoder latents of content the model can reach. Nothing on record shows this model can learn held-out arithmetic under any loss. If held cells rise, computed content is reachable, and the next questions are writer and flow questions. If they stay flat while trained cells rise, that points to lookup at this rate and mix, and any thought content would need a different source. A flat result cannot indict the base, since one rate and mix do not separate rate from loss.

Its checkpoint is a capability read, not a deployment candidate. It changes no deployed target and no base, and those remain separate choices for discussion.

### Primitive CE result, and what it changes

Capability read only (17892, 17894; one seed, dev only). Full numbers in NOTES.md, 2026-11-04.

- **Trained cells reach about 1.0** for + - * (/ .778), from .07-.22.
- **Held cells rise, but much of that is lookup plus sign.** With every sign variant of the sizes held, nontrivial + goes .018 to .250 and - .027 to .223; * has only 2 size pairs there.
- **Composition now has value.** On 588 dev prompts with an unseen step, chain .189 vs direct .068, +12.1 pp [+8.5, +15.8]. Direct did not move against the parent (0.0 [-2.6, +2.6]). The chain is scheduled by the parser, outside the model.
- **Base dev .319 to .3346,** +1.56 pp [+.30, +2.78], with real module losses (linear_2d .160 to .004, lcm .164 to .090).

This corrects section 0's inference: computing the step is the limit at RL's rate and credit, not for this model under CE at 10x the rate. Rate and loss are not separated.

Why it matters for think100 and no-VAE flow: a scheduled chain beats the direct answer by 12 pp on this checkpoint, so a thought now has a job. Nothing shows a thought can do it. The natural next read is RL1's reader on these weights, then a mean and flow head on step latents. The checkpoint is parser-supervised and has module losses, so it is not a deployment candidate, and using it or parser targets beyond a diagnostic is a discussion for the user.

## 1. Conclusion, pre-run

- FM2-FM10 did not test the requested idea. No flow was trained in closed loop, no head generated thought content, and nothing was tried with a reader that co-trained on a generator.
- Do not rerun FM10. It cannot change the decision.
- The channel test (16153) held the gold answer, so it showed copying. RL1 was built to ask whether non-answer content helps.
- An independent literature pass found no flow-specific mechanism that clears the bar here. Flow has no measured reason to beat a mean on this line yet. That does not refute it: no flow has had a chance.

## 2. Requested versus built

The request (2026-10-31) was non-VAE flow matching borrowing FLaRe ideas. Inference cost must stay low, sampling must stay useful, and no BPTT is allowed.

| FLaRe element (paper claim) | Non-VAE mapping | FM2-FM10 |
|---|---|---|
| Flow target is a CoT code, information dense (Sec. 3.1) | Frozen encoder latents of verified content | Target is y, the rollout's unit noise, on rows weighted by reward (`thought_flow_probe.py:140`, Kish .05). Zero-residual held-out MSE 157.8; no arm beat it |
| Parallel block, cost 2S passes with guidance whatever the width (A.3-A.4) | One pass over M slots | Per-slot head inside sequential K=100, 6-8x K=0 cost |
| Reader on 50/50 noised codes and detached endpoints: 45.7 to 53.3 direct (Tab. 4) | Reader co-trains on generated content | Frozen a100 reader only |
| Several CoTs per question: 51.9 to 54.0 (Tab. 5) | Several evaluation orders | None |
| Logit-normal t shifted to noise; uniform is worst (Sec. 3.2) | Applies to a real flow; may not transfer to 64 dims a slot | `torch.rand` (`thought_flow_probe.py:141`) |
| Guidance w=4 throughout | Untested here | None |

So a reward tilt of exploration noise on a frozen policy took the place of a generator with a content source. Three consequences:

1. **The funding rule could not fund flow.** "A signed first-order flow is a mean head" is correct for a tilt around a frozen law. Used as the gate, it makes flow unreachable at this data rate. It answers a different question from FLaRe's.
2. **Frozen reads do not bound closed-loop results, in either direction.** That applies to the draft plan's own proposals too.
3. **The student is one offline improvement step on a thought policy without score credit.** a100 is `credit_region: answer`: thought scores are dropped (`rl.py:2416`). Means still move through the shared `mu_proj` and predictor. A positive slot residual is therefore expected before any flow question arises. It says nothing about flow.

What the lane did establish, and should keep:

- FM3: per-prompt direction at N=16 is measurable (+.42 pp).
- FM4/FM5: value concentrates early (phi .88). The slot 1 n16 cell is +.65 [+.46, +.84] on its panel; the sealed q_mid n128 slot 1 oracle is +4.93 [+4.45, +5.45], so a100's reader does respond to slot 1.
- FM8: first sealed transfer gain under the rules.
- FM9, reproduced from `per_prompt.npz`, sealed q_mid, student minus null: +.79 [+.34, +1.24]. Without place_value, lcm, gcd and div (n 833): +.01 [-.40, +.44]; those four (n 191): +4.18 [+2.77, +5.73]. The cut is post hoc on reused prompts, so this is description, and its CI still admits about +.4.

**FM10.** Its own fit bounds slot 1 dose at 1.6-2.9 noise units against a gate of 4, and it forecast a "propose RL target" outcome at 5%. Sampled +.33 pp on sealed is small next to the matched gap: T0@2000 minus a100@2000 is 9.1 pp dev (.2628 vs .1714) and about 2.45 pp sealed (.1209 vs .0959; prompt identity not verified on sealed). The best K=100 on record, 15767, is -4.97 [-5.90, -4.06] dev and -1.48 [-2.29, -.64] sealed against K=0 direct.

## 3. Think100 mechanistically

1. **Interface damage.** Parent at step 0: thoughts in view .030, hidden .173. Gated readers remove this at step 0 by construction.
2. **Reader can copy.** Oracle gold-answer block: emit .95 dev, .80 sealed in 1000 iterations (16153).
3. **Reader discrimination depends on the foil, and real foils defeat it.** All at gold reliability .31 (contaminated controls):

   | Foil | Run | Emit dev | V, copy right minus copy wrong, dev |
   |---|---|---|---|
   | Same-module foreign | 16250 | .2943 (K=0 .2945) | +5.47 [3.88, 7.13] |
   | Near miss | 16256 | .4084 | +20.83 [17.28, 24.54] |
   | Policy's own wrong answer | 16263 | .2908 | -9.74 [-11.96, -7.46] |

   A near-miss-taught reader on real own candidates: +2.08 dev [+1.35, +2.86], -.22 sealed [-.76, +.33], with base capability about 4 pp below K=0 (16318). Answer-level drafts from this writer are finished as a route.
4. **Credit.** Full score credit costs -8.83 pp at K=100. Exploration families stay below z=3 (15837, on 15767, no positive control). Local direct credit gives the best content on record (draft 1 .2856, any-of-5 .3396), and the reader cannot beat draft 1 with it (-2.76 dev).
5. **Primitives.**
   - Small-integer + and - .072, * .147 (16024).
   - Chain with perfect scheduling: dev -.39 pp [-2.34, +1.43], all steps right on at most .008 of prompts.
   - The linear state read of + and - (.323, .253) is above emission (.065, .080), but a random code of the operands explains it, so it does not show computed results (`readout_null.py`).
6. **Objective absorbs sort.** comparison__sort is 0 across K=100 RL runs against .395-.543 at K=0, the largest module deficit.

Not supported: "slot 1 repairs K=100 damage". Module deficit against student gain has r = -.01 over 13 modules, pairing dev deficits with sealed q_mid gains. Without lcm (n 20) it is r = +.46 over 12. Call this underpowered, not refuted.

Reading: think100 loses from interface damage (fixable) and has no content worth reading (not fixed). Whether true intermediates would help is **unmeasured**, because the gold-intermediate reader test (NOTES 18954) was parked and never run. FLaRe starts from a Llama with working arithmetic; this model does not have it.

### What FLaRe does and does not support

- **Direct flatness at S=1 is not free.** Stage 1 reads 55.3 from one step, but its reader trains on one-step endpoints, so flatness may reflect that input. Stage 2 goes 56.7 to 59.1 from S=1 to S=20. Decoded rises 40.6 to 61.3 and 36.6 to 62.6, so thought content does refine with S. All of this uses guidance w=4, so S=1 is 2 passes, with no guidance ablation in the paper. Whether S=1 keeps sampling useful is untested: Tab. 17 is S=20, and direct pass@16 there is 67.1 against greedy 55.3 while direct majority adds +.3. Sampling needs a selector, which failed here (AUC .57).
- **Tab. 6's no-answer-loss arm (55.1/60.7) is a marginal after a 601K-row stage 1.** It does not show that verified regression is useless. Stage 2's legal Detached arm is +1.5 direct, -1.3 decoded at SE about 1.35: no clear gain either way.
- **Stage 1 distillation carries value.** All comparable gains (CODI, KaVa, PCCoT) use supervised CoT. Competitors with no flow reach similar direct accuracy (CODI 55.6, KaVa 56.5, stage 1 55.3, mixed provenance). So FLaRe does not itself show flow beats a mean on the direct reading.
- **Evidence for flow over mean:** ATF, with shared targets, beats MSE in 7 of 8 Table 1 cells (one backbone call plus 24 head steps per thought, gold targets; read by the reviewer). So a future flow-versus-mean test should cover S to 24, with S at most 5 as the cost constraint.
- **Possible second channel: shared weights.** Stage 1 scores 47.4 with mean thought and 40.6 with none against No-CoT 35.0 (Tab. 8). Part of that gap may come through the backbone, with confounded recipes. That is an inference, and it may matter: a train-only head costs nothing at inference.

## 4. Recommendation

### RL1: reader on the final reduction (done, section 0)

**Question.** Can a reader use the best non-answer content a thought could hold? Block 0 holds the expression's last step, such as `35 - 2`, with operands computed and the result never written.

**Why first.** It bounds every thought-generator plan on this line: any generator's chain must arrive at this block or worse. It needs no generator, and it reuses 16153's machinery. A reliability sweep is not needed first: if reliability 1 yields little, lower ones can't help, and own-foil results above already show a low-reliability answer block gives nothing.

**Contaminated by design: a control, never an accuracy result.** It uses parser content only as a test instrument, as 16153 did, so it needs no decision on supervised targets. It reads dev only.

**Code.** On main since the worktree consolidation (356fa26); original tip at tag `archive/ljepa-reader-laststep-20261104`.
- `drafts.py`: `last_step`, `step_leaks`, `OracleDraftEnv(content="last_step" or "last_step_foreign")`, which trains on verified expression prompts only.
- `rl.py`: `--oracle-content`, `--no-sealed-bench`.
- `draft_gate_read.py`: `--splits`, `--modules`, foreign blocks that are other prompts' reductions, leak-free reads, per-row output and `block_decodes`.
- `last_step_ask.py`: the asked floor; imports only, its logic is untested.
- CPU tests pass (27 passed, 1 skipped).

**Panel, CPU-verified.** 768 dev expression prompts; 140 show the answer as an operand up to sign, leaving 628 clean. T0@2000 direct on clean is .0462. Every step fits the block by token count (longest 15 of 18) and decodes back at the encode level.

**Three jobs (exact). Do not submit while mlq is paused.** `R` is `/home/marvin/Documents/repositories/parameter-golf`; expand it, and submit from there so each job runs from a read-only source snapshot. Shared recipe, identical to 16153 except as noted below:

```bash
T0=$R/postraining/runs/ljepa_rl_think0_latent_clip_nokl_lr1e-5_std0.10_enc_dec_marginal_maxrl_group_nocritic_normuon_mwarm_6000_v1_20261030
PRE=$R/postraining/runs/ljepa_bpe_latent_w3_v11recipe_90k_v1_20261026/final.pt
RECIPE="--prompts 128 --group 1 --noise-free-answers 16 --actor-gradient direct --pretrain $PRE \
  --arm latent --estimator score --surrogate clipped --no-kl-control --actor-lr 1e-5 --initial-std 0.1 \
  --plan-seed 0 --seed 0 --think-slots 100 --credit-region answer --init-from $T0/milestone_iter2000.pt \
  --bench-every 250 --outcome-per-module 256 --plateau-window 0 --plateau-delta 0.005 --cull-drop 1 \
  --train-encoder --train-decoder --reward marginal --objective maxrl --baseline group --optimizer normuon \
  --matrix-lr 1e-4 --matrix-momentum 0.95 --matrix-momentum-start 0.85 --matrix-momentum-warmup 300 \
  --iters 1000 --milestone-iters 500,1000 --think-positions 0 --own-thought-rows \
  --draft-blocks 5 --draft-width 18 --gated-thoughts --gate-lr 1e-4 --noise-free-thoughts \
  --oracle-first-draft --no-sealed-bench"
for arm in last_step last_step_foreign; do
  D=$R/postraining/runs/ljepa_rl_think100_drafts5x18_gated_oracle_${arm}_t0init_actordirect_128x1_1000_v1_20261104
  .venv/bin/python scripts/snapshot_submit.py --name pg-rl1-$arm --max-parallel-runs 1 --time-limit 15m -- \
    .venv/bin/python -m postraining.latent_jepa.rl --run-dir $D --tensorboard $D/tensorboard $RECIPE --oracle-content $arm
done
.venv/bin/python scripts/snapshot_submit.py --name pg-rl1-read --max-parallel-runs 1 --time-limit 15m --after-success <job1> --after-success <job2> -- \
  .venv/bin/python -m postraining.latent_jepa.draft_gate_read --out $R/postraining/runs/ljepa_draft_gate_read_laststep_v1_20261104 --pretrain $PRE \
  --checkpoint real=<job1 run>/final.pt --checkpoint scrambled=<job2 run>/final.pt \
  --splits dev --modules arithmetic__add_sub_multiple arithmetic__mixed arithmetic__mul_div_multiple
.venv/bin/python scripts/snapshot_submit.py --name pg-rl1-ask --max-parallel-runs 1 --time-limit 15m -- \
  .venv/bin/python -m postraining.latent_jepa.last_step_ask --out $R/postraining/runs/ljepa_last_step_ask_v1_20261104 --pretrain $PRE \
  --checkpoint $T0/milestone_iter2000.pt --outcomes $T0/outcomes_dev_iter2000.jsonl
```

Differences from 16153:
- Content, the sealed bench (the code refuses last-step arms without `--no-sealed-bench`) and `--cull-drop 1`. The default cull measures all 18 modules, but training sees 3.
- The plan: `--plan-start 1000 --plan-prefix 768000` is dropped because the restricted pool is 354,360 rows, so the plan is a fresh pass. Those prompts can overlap T0's training, which does not bear on a contaminated control.
- Thought rows still start from the full pool's mean length, so they match 16153.

16153 took under 5 minutes. As run, staged: the real arm, its read and the asked floor first, then the scrambled arm once the real arm showed a gain. `--checkpoint` must be `milestone_iter1000.pt`: `final.pt` stores weights under `model`, which is why read 17743 failed and 17859 replaced it.

**Reading rule, clean dev prompts only.**
- G: real own minus real gates zeroed. Closing gates on co-adapted weights can lower zeroed, so G alone can overstate.
- D: real own minus scrambled own, paired per row. This is the matched control: same recipe, same restricted pool, and a same-module foreign block.
- The conservative summary is the lower CI of min(G, D). At n 628 a paired CI is about 2.5 pp either side.
- Instrument: `block_decodes` at least .9, else nothing below is read. The trained encoder may move this.

The forecast rows registered before running (below +5, +5 to +20, above +20 on that lower CI) were the lead's forecasts only. They are not policy and not a pass or fail for any future work, and this document no longer uses them as a rule.

"Asked" is `last_step_ask`'s clean rate: T0@2000 asked the final reduction directly. It is unmatched, since the reader has trained on expression prompts while T0 has not.

Most likely failures:
- Gates stay shut in 1000 iterations because nothing is copyable. Then the read does not separate "unusable" from "slow"; check gate g and the Adam ratio before concluding.
- A pass comes from lookup on small operands. `rows_real_dev.jsonl` allows splitting by held normal form before calling it computation.

### PC1: primitive CE gate (next, section 0)

Registered 2026-11-02. It asks whether supervised CE can teach held-out small-integer cells. It never ran: 16445 failed at pytest plugin autoload, so 16446 was skipped.

- **Status.** Its 4 CPU tests pass with `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1`. Source: `postraining/latent_jepa/primitive_ce.py` on main.
- **Amendment.** It reads sealed in three places, and `chain_ceiling.py:193` adds a fourth. `docs/primitive-ce-dev-only-20261104.patch` removed all of them, now applied on main; CPU tests pass.
- **Power without sealed.** Dev has 588 of 768 expression prompts with an unseen step under the hardened holdout (bank rows before fitting). The 74% in the registration is literal per-step coverage, not per-prompt. So dev `some_step_unseen` keeps power, with direct .068. Replace the registered sealed rule and its "both up on sealed" branch with this dev read, registered before running.
- **Limits.** One rate and mix, so a flat result cannot indict pretraining, per its own registration (rate and loss are not separated). A pass at .5/.3 on single digits is below the chain's need of about .8 on larger operands.

### FM11: first flow with a reachable target (not written, waits on content it can target)

Head on the frozen state generating encoder latents of a parser-derived step. Arms: mean; flow at S 1, 2, 5, 24; logit-normal t; guidance tested. The first draft's version could pass with no content, so these are now requirements:
- Read on normal-form-held-out steps only. 89.2% of dev panel first steps appear literally in train.
- Must beat a control head on a random code of the parsed operands. A random code already reaches rounded a*b .372 and explains the linear + and - reads.
- A permuted-target null alone is insufficient.
- Read it against RL1 and the own-foil curve, not a fixed threshold. Steps25 lifted emission to .185-.396 and the chain still gave +.65 [-1.56, +2.86].
- Dev first steps are 53% division and 45% fractional, so `*` is barely tested. Report this.
- Coverage is 3 of 18 modules. Any larger claim needs a content source for the rest.

### Cheap options outside this sequence

- **Slot 1 credit, K=2.** Open reader, noise and score credit at slot 1 only. The only flow-free, target-free route with a measured N=16 signal at its node. 15837's sparse family was 5 of 100 slots on a noise-free checkpoint, so it did not test this. Frozen n128 gate about 2 minutes, stop below q_mid +2 pp; forecast 35% for the gate, 8% for det at least +1 pp with CI above zero (reviewer's estimates). Requires a slot-mask flag. I would run it after RL1, not instead of it: low odds, and slot 1 may belong to a100's K=100 reader.
- **Train-only step head.** Parser targets, gradient into the predictor, head deleted at inference, zero inference cost. Tests the weights channel. Needs question 1 below. Overlaps PC1; forecast 12% for +2 pp. Prefer PC1 first, since it already exists.

### Not recommended

FM10 rerun; more tilt reads or slot tables; bank growth; answer-side flow (FM0: J - G* +.45); draft selection through this reader; LEPO simplex; FQL or a critic one-step map; FPO, ReinFlow or PolicyFlow as SNR fixes, per the ledger's derivations (not measured here).

## 5. What needs the user

1. **Are parser or verified targets acceptable as a deployed thought content source?** RL1 does not need an answer. FM11 and the train-only head do. FM_STATUS treated supervised targets as out of scope, and all of FLaRe's stage 1 value rests on them.
2. **Priority.** The user put flow ahead of primitive work (NOTES, 2026-11-02). The primitive read comes next because flow needs reachable content, and it does not replace the flow goal.
3. **Is the base decision open?** If RL1 and PC1 both read flat, the blocker is the base at this size and data. `kda8_sft_omi2_drills_e1` has working add and sub (.81-.98), probe .516 and verified CoT data. It is the natural FLaRe base, but it is outside the L-JEPA line and has no encoder latents. That is a change of line.
4. **Is a short parallel block acceptable as "think100"?** FLaRe's cost-effective form is short and parallel, about 2S passes. It has no trajectory, but it drops 100-step sequential history, which earlier direction wanted retained.
5. **The one-hop VJP or one-pass block gradient.** Prior notes call this the user's call (`ASSESS_TPC_RTRL.md:151`, .0045 s against BPTT .25-.34 s). I don't recommend asking: FLaRe's 1-step rollout gives 56.3/60.7 against stage 1's 55.3/61.3, within noise.

## 6. Corrections from review of the first draft

- Pathwise was not fully excluded: local direct credit is legal and on record.
- "Never had reward credit" narrowed to no score credit; means do move.
- "Near 5 pp" K=0 gap replaced with matched numbers.
- FM11's rule could pass on interpolation; its comparator and +5 bar were unmatched.
- "Reader is not the limit" and "true intermediates could be read" were claimed from a gold-answer test.
- PC1 first was withdrawn: it does not gate FM11, and it cannot indict pretraining.
- "Saturates at S=1", "near useless", "largest single effect" and "mostly prompt-determined" were overreadings.
- "FM9 bounds slot 1 closed loop" contradicted the draft's own argument.
- RL1 itself, in a third review: "own and zeroed share weights, so G ignores drift" was false, and the fix is the scrambled arm and min(G, D). The leak check was wrong (now 628 clean, not 673). The cull guard could have ended the run early. `--after` is not a flag. The restricted pool would have shifted thought rows.
- Not adopted: the reviewer's dose-response as a first step, since answer-level reliability is already on record (16250-16318) and reliability 1 decides whether lower doses matter. Its "26% of prompts have an unseen step" misread a per-step figure: the per-prompt share is 77%.
