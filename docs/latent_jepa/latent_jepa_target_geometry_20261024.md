# JEPA target geometry — stopped study, 2026-10-24

**Stopped at the user’s request on 2026-10-25. All running and queued geo workloads were cancelled; artifacts were preserved.** Sixteen of the 30 planned full training runs completed. The requested full multi-seed validation and post-hoc GPU analyses did not complete. No continuous method is established here as a replacement for CE.

## Post-stop optimizer correction

The parent session initially attributed its latent-arm plateau to encoder drift under NorMuon. It subsequently corrected that interpretation: latent input/output interfaces had been routed through NorMuon instead of AdamW. The reported plateau and comparison figures are parent-supplied; this study did not independently reproduce a matched routing ablation. Encoder drift is an untested hypothesis, not an established explanation or a general finding about Muon.

A read-only check of the separate existing `/var/tmp/ljepa_lrdiag/adamw/metrics.jsonl` found step-4000 validation prediction MSE 0.06838, completion bpb 0.59088, and encoder readout accuracy 0.99919. This is a different run from the parent's cited v3 numbers. The planned all-AdamW robustness panel in this study was cancelled before execution.

**The completed geometry results do not settle the question under corrected optimizer routing.** They remain descriptive outcomes for the captured v1 recipe. Fixed-target oracle arms have no learned encoder-target drift, but their regression interfaces also used the earlier routing. The parent reports corrected-routing tests 14833–14835; their results are not imported into this study. The fixed digit-code arms are matched to one another under the captured recipe, so their within-recipe comparisons remain descriptive evidence about the representation intervention. They do not establish robustness to corrected optimization, and changing the shared code changes both predictor inputs and targets. Learned-versus-fixed targets and MSE-versus-CE learning speed require fresh matched runs; none were restarted after the stop request.

After the stop, the main geometry worktree received the upstream v2 optimizer and a focused merge of its interface routing and optimizer defaults, preserving the geometry options. The optimizer file matches the captured upstream source exactly; model and trainer changes are limited to routing, optimizer defaults, and run-contract metadata. [Source hashes and timestamps](latent_jepa_optimizer_sync_20261025.json) identify the read-only snapshot in `/var/tmp/ljepa_optimizer_sync_20261025/`. This is a source correction only: no GPU jobs were restarted. Any resumed experiment would need fresh run directories and matched controls with the corrected routing and a validated learning rate. No resumption is authorized or scheduled here.

## Recommendation and evidence

The central question remains unresolved under a validated latent optimizer. Ordering digit targets alone did not rescue the captured recipe. The fixed ordinal-line oracle finished all three seeds near chance: 9.80%, 10.09%, and 10.42% units accuracy after 30,000 updates. The mean was 10.10% with a sample standard deviation of 0.31 percentage points. These are measured outcomes of the captured recipe, not decisive evidence against aligned MSE or a valid optimizer-controlled comparison with CE.

For literal continuous credit such as “43 ±3”, the best-founded implemented design is a **complete-numeral target predicted before its first digit appears**. A local parser reads only the upcoming written numeral; it never reads the arithmetic prefix or adds operands. A scalar head on the causal predictor learns its value through one direct MSE loss. This changes target granularity and supplies known numeral semantics. It does not ask an encoder to solve the running sum.

The first and only completed numeric-span seed measured pre-numeral MAE 1.608, 85.64% within ±3, and 20.41% rounded whole-value accuracy. The previous-visible-sum plus expected-new-terms heuristic had MAE 41.127. This is evidence of approximate arithmetic in that seed. Its original next-byte units score remained 9.64%; raw free-run final-answer accuracy was 7.32%. It is not evidence of reliable exact arithmetic or superiority across seeds.

## Why this is not CE in disguise

The fixed digit CDF code uses threshold features `1[d > k]`, centered and rescaled. Squared target distance is proportional to `|d − e|`. The full-numeral scalar target is `(value − 600) / sqrt(1200 * 1202 / 12)`, so its squared error grades full-value proximity directly. Neither predictor objective uses categorical log loss or softmax. Fixed-target inverse CE and detached grading probes have no gradient path into the causal predictor; tests check that separation.

CE already has continuous probability gradients before argmax correctness. What these objectives add is an explicit numeric error metric. A plausible advantage is that whole-value addition is much closer to a linear quantity computation than decimal residue prediction. That motivation is analytical; the measured results do not establish faster exact learning.

A token-identity number line represents digit magnitude, not arbitrary full-value proximity across carries. Circular digit codes fix 9↔0 adjacency but retain only a Fourier moment. CDF digit codes retain categorical uncertainty, but they still require the predictor to compute the residue. A linear digit-to-target map does not linearize prefix-to-sum-modulo-ten.

## Completed runs: per-seed results

All rows below completed 30,000 optimizer updates with batch 256, deterministic execution, self-feed passes zero, the captured v1 NorMuon/AdamW recipe, validation every 500 and full benches every 5,000 updates. Seeds share the data-generation recipe. The token control has six causal layers; fixed-code predictors have four. The learned baseline also has its local two-layer encoder. This is not a pure loss-only comparison.

The task's 1/64 hash bucket separates training and held-out problem identities. Final benches use the same fixed panel of 1,024 held-out problems: 3,072 partial-units targets and 1,024 free-run episodes. This validation panel informed the adaptive study; it is not an untouched external test set.

“Units” uses the original encoder-trained detached readout for latent arms and token logits for CE. “Direct units” uses a fixed nearest-code decoder. Free-run accuracy grades the final answer, not correctness of every intermediate partial.

| Arm | Seed | Units | Direct units | Raw free-run | Direct free-run | Metrics |
|---|---:|---:|---:|---:|---:|---|
| line | 0 | 9.80% | 9.86% | 1.27% | 0.98% | [ljepa_geo_line_s0_r1_20261024](/home/marvin/Documents/repositories/parameter-golf/postraining/runs/ljepa_geo_line_s0_r1_20261024/metrics.jsonl) |
| line | 1 | 10.09% | 9.93% | 0.88% | 1.17% | [ljepa_geo_line_s1_r1_20261024](/home/marvin/Documents/repositories/parameter-golf/postraining/runs/ljepa_geo_line_s1_r1_20261024/metrics.jsonl) |
| line | 2 | 10.42% | 9.80% | 1.17% | 0.98% | [ljepa_geo_line_s2_r1_20261024](/home/marvin/Documents/repositories/parameter-golf/postraining/runs/ljepa_geo_line_s2_r1_20261024/metrics.jsonl) |
| circle | 0 | 13.90% | 13.41% | 0.00% | 1.07% | [ljepa_geo_circle_s0_r1_20261024](/home/marvin/Documents/repositories/parameter-golf/postraining/runs/ljepa_geo_circle_s0_r1_20261024/metrics.jsonl) |
| circle | 1 | 35.12% | 34.57% | 1.56% | 2.05% | [ljepa_geo_circle_s1_r1_20261024](/home/marvin/Documents/repositories/parameter-golf/postraining/runs/ljepa_geo_circle_s1_r1_20261024/metrics.jsonl) |
| circle | 2 | 0.16% | 9.31% | 0.59% | 0.88% | [ljepa_geo_circle_s2_r1_20261024](/home/marvin/Documents/repositories/parameter-golf/postraining/runs/ljepa_geo_circle_s2_r1_20261024/metrics.jsonl) |
| simplex | 0 | 14.19% | 16.93% | 3.42% | 4.49% | [ljepa_geo_simplex_s0_r1_20261024](/home/marvin/Documents/repositories/parameter-golf/postraining/runs/ljepa_geo_simplex_s0_r1_20261024/metrics.jsonl) |
| simplex | 1 | 29.62% | 33.17% | 6.35% | 7.32% | [ljepa_geo_simplex_s1_r1_20261024](/home/marvin/Documents/repositories/parameter-golf/postraining/runs/ljepa_geo_simplex_s1_r1_20261024/metrics.jsonl) |
| simplex | 2 | 0.94% | 10.87% | 7.42% | 7.32% | [ljepa_geo_simplex_s2_r1_20261024](/home/marvin/Documents/repositories/parameter-golf/postraining/runs/ljepa_geo_simplex_s2_r1_20261024/metrics.jsonl) |
| cdf | 0 | 19.56% | 20.02% | 2.64% | 2.25% | [ljepa_geo_cdf_s0_r1_20261024](/home/marvin/Documents/repositories/parameter-golf/postraining/runs/ljepa_geo_cdf_s0_r1_20261024/metrics.jsonl) |
| cdf | 1 | 9.64% | 9.77% | 6.64% | 7.91% | [ljepa_geo_cdf_s1_r1_20261024](/home/marvin/Documents/repositories/parameter-golf/postraining/runs/ljepa_geo_cdf_s1_r1_20261024/metrics.jsonl) |
| cdf | 2 | 23.86% | 24.09% | 5.76% | 5.86% | [ljepa_geo_cdf_s2_r1_20261024](/home/marvin/Documents/repositories/parameter-golf/postraining/runs/ljepa_geo_cdf_s2_r1_20261024/metrics.jsonl) |
| latent | 0 | 1.69% | — | 0.00% | — | [ljepa_geo_latent_s0_r1_20261024](/home/marvin/Documents/repositories/parameter-golf/postraining/runs/ljepa_geo_latent_s0_r1_20261024/metrics.jsonl) |
| token | 0 | 93.72% | — | 57.62% | — | [ljepa_geo_token_s0_r1_20261024](/home/marvin/Documents/repositories/parameter-golf/postraining/runs/ljepa_geo_token_s0_r1_20261024/metrics.jsonl) |
| token | 1 | 97.72% | — | 91.50% | — | [ljepa_geo_token_s1_r1_20261024](/home/marvin/Documents/repositories/parameter-golf/postraining/runs/ljepa_geo_token_s1_r1_20261024/metrics.jsonl) |
| cdf_span | 0 | 9.64% | 9.86% | 7.32% | 7.42% | [ljepa_geo_cdf_span_s0_r1_20261024](/home/marvin/Documents/repositories/parameter-golf/postraining/runs/ljepa_geo_cdf_span_s0_r1_20261024/metrics.jsonl) |

The line, circle, simplex and digit-CDF arms each have three completed seeds. The learned baseline has one, CE has two, and the numeric-span candidate has one. No uncertainty estimate or seed-robust winner is claimed for incomplete arms. The cancelled third CE run and brief prefix run are excluded from this full-budget table.

## Geometry measurements

These are the historical benchmark metrics, averaged across completed seeds with sample standard deviation where available. They used the existing autocast benchmark instrumentation. The planned uniform FP32 recomputation on a larger held-out panel was cancelled. Fixed simplex target correlations are undefined in exact arithmetic; tiny numerical distance differences should not be interpreted as semantic order.

| Arm | n | Predicted numeric correlation | Predicted circular correlation | Predicted separation | Hidden numeric correlation |
|---|---:|---:|---:|---:|---:|
| line | 3 | 0.189 ± 0.648 | 0.212 ± 0.220 | 0.195 ± 0.186 | 0.158 ± 0.437 |
| circle | 3 | 0.573 ± 0.574 | 0.490 ± 0.386 | 0.820 ± 0.728 | 0.264 ± 0.647 |
| simplex | 3 | 0.574 ± 0.623 | 0.392 ± 0.445 | 1.155 ± 1.157 | 0.657 ± 0.587 |
| cdf | 3 | 0.705 ± 0.491 | 0.386 ± 0.361 | 1.164 ± 1.188 | 0.672 ± 0.551 |
| latent | 1 | -0.146 (one seed) | -0.122 (one seed) | 0.077 (one seed) | -0.088 (one seed) |
| token | 2 | — | — | — | 0.145 ± 0.011 |
| cdf_span | 1 | -0.122 (one seed) | -0.099 (one seed) | 0.090 (one seed) | -0.130 (one seed) |

Full per-seed target, predicted and hidden geometry metrics are retained in [the results JSON](latent_jepa_geometry_results_20261024.json) and each canonical metrics stream. Ordered centroids alone did not establish successful computation: for example, simplex seed 0 had hidden numeric correlation 0.992 while its original units accuracy was only 14.19%. Separation and exact accuracy matter alongside ordering.

## Candidates, negative results, and stopped validation

- **Ordinal line oracle:** fixed targets had numeric correlation 1 by construction; all three predictor runs stayed near chance. Final traces repeatedly ended numbers in 4 or 5. For example, one trace wrote `56 + 59 + 10 + 84 + 14 = 254` although the sum is 223. Conditional averaging is consistent with this evidence; it is not proven as the sole cause.
- **Circle and CDF digit targets:** some seeds improved, but variability was large and none of the completed runs matched the completed CE controls. A learned encoder-target readout can also misread off-manifold predictions: circle seed 2 scored 0.16% through that readout versus 9.31% through fixed nearest-code decoding. Do not conflate decoder failure with absent arithmetic information.
- **Fixed simplex:** controls for removing the learned encoder/SIGReg and fixes mean pairwise digit energy across fixed-code arms. Changing the shared code changes predictor inputs as well as targets. Geometry attribution is limited to that whole representation intervention.
- **Local numeral-prefix line:** implemented and CPU-tested, but no full run completed. At a units slot, preceding digits already reveal nearly the whole value. The trivial estimate `10 * preceding_prefix + 4.5` has absolute error at most 4.5 without arithmetic. Its benchmark includes this control.
- **Pre-numeral numeric-span target:** one completed seed showed substantial approximate-value learning, but no transfer to original units accuracy. Predictions are scored separately for each computed partial. ANSWER is diagnostic only because it can copy the already visible final sum; it does not train the new head.
- **CRPS refinement:** staged separately, with 127 CPU tests, but never submitted to GPU. Fixed-width Gaussian CRPS is an integrated squared continuous-CDF score, not CE. Width one is a numeric-resolution prior. At weight one it also changes relative task influence, with local curvature roughly 138 times normalized MSE near zero error. It is an unvalidated hypothesis, not the reported solution.
- **Optimizer robustness:** the three line-oracle and three matched four-layer CE all-AdamW runs were cancelled before execution. The negative oracle is specific to the captured optimizer recipe; robustness to another optimizer was not tested. The captured v1 recipe routes regression interfaces through NorMuon; the later routing correction was merged into the main worktree only after cancellation and has no GPU result here.
- **Post-hoc analyses:** CDF-difference readouts, next-output probes, projected generation, scalar-digit injection, paired BF16/FP32 evaluation and gradient-share/consistency diagnostics were implemented but cancelled before GPU execution. No result for those methods is claimed. CDF-difference scoring would have been a digit-conditional diagnostic, not automatically a full-vocabulary policy.

## Causality, collapse, and implementation

The red-team review found an inherited training-time leakage path: the learned encoder’s BatchNorm pools batch/time positions. Eval-only future-token tests were insufficient. The numeric-span option now requires fixed causal input codes; train and eval tests confirm that changing the future numeral changes its label but not the earlier hidden state or scalar prediction. The predictor output projector retains its inherited training-mode BatchNorm, but the new scalar head reads hidden states before it.

Fixed semantic targets cannot shrink or collapse to reduce prediction error, and they deliberately skip SIGReg. The inverse head is separate. Ordinary one-step teacher-forced losses remain; no recurrent differentiable self-feeding is used. The native task writes computed sums after 5, 9 and 12 operands, despite the nominal stride of four; benchmark priors derive those counts from the task.

The tested consolidated package and helpers are in `postraining/latent_jepa/` in this worktree. Options are default-off: `--target-geometry line|circle|cdf|simplex|prefix_line` and `--numeric-span-weight 1` with fixed CDF inputs. Full training examples and exact submitted commands are in [the command log](latent_jepa_geometry_commands_20261024.jsonl). Production cleanup sets TensorBoard’s default to `<run-dir>/tensorboard`, includes the 129-parameter numeric head in actor counts, and keeps distance scoring in FP32. The frozen training copies were not edited by that cleanup.

CPU validation after the focused optimizer sync: all 125 tests passed in 5.29 seconds with `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 CUDA_VISIBLE_DEVICES= ../../.venv/bin/python -m pytest -q postraining/tests/test_latent_jepa*.py` from this worktree. This includes routing partitions for learned, fixed, prefix, numeric-span, and DISReg variants; v2 longer-lane normalization and cautious weight decay; and trainer defaults, contract metadata, and TensorBoard destination. The earlier consolidated release had 118 covered tests. The staging CRPS tree passed 127 tests but is not promoted into this release. An independent focused review found no blocking issue in the sync and confirmed that geometry, loss, and causality paths were unchanged. These are implementation checks, not efficacy evidence. No commits were made.

## Compute and limitations

Fixed-code actor parameters are 915,904; the scalar numeric head adds 129. The learned actor is larger because it retains the local encoder. Fixed code buffers, inverse heads and grading probes are distinct from actor parameters. Training seconds below include the trainer’s clock and compilation overhead but exclude evaluation; cache warming was not controlled. Peak memory is allocated VRAM, not total device reservation.

| Arm | Completed seeds | Mean training seconds | Maximum allocated MiB |
|---|---:|---:|---:|
| line | 3 | 209.3 | 1182.6 |
| circle | 3 | 190.5 | 1182.6 |
| simplex | 3 | 203.5 | 1182.6 |
| cdf | 3 | 200.9 | 1182.6 |
| latent | 1 | 1115.6 | 6876.1 |
| token | 2 | 173.7 | 970.3 |
| cdf_span | 1 | 191.8 | 1182.6 |

Unresolved: seed robustness of full-value targets; exact-precision limits; optimizer/output-rank interactions; readout mismatch; the benefit of using numeric latents during generation; and whether any method beats CE under matched conditions. No H100, FineWeb, or Parameter Golf submission claim is made.

## Prior art

[xVal](https://arxiv.org/html/2310.02989) is the closest precedent: parsed numerals, continuous embeddings and an MSE number head with numeric rendering. It also uses a CE token head, and its arithmetic evidence is not an exact-units guarantee. [Cramér distance](https://arxiv.org/abs/1705.10743) and [Engression](https://academic.oup.com/jrsssb/article/87/3/653/7909013) motivate genuine non-CE distributional scores. HL-Gauss uses CE and was not adopted.

[LeJEPA](https://arxiv.org/abs/2511.08544) supplies marginal anti-collapse geometry, not numeric order. The repository’s `lejepa_2512.19171v3.pdf` is actually JEPA-Reasoner. [MotionJEPA](https://arxiv.org/abs/2609.23881) motivates dynamics preservation, but raw text spans do not automatically encode arithmetic differences. [DA-LeWM](https://arxiv.org/html/2608.18746v1) motivates separating information from decision-metric alignment; its reported three seeds are evaluation seeds, with one training run per configuration. [Detailed literature notes](latent_jepa_geometry_literature_20261024.md) distinguish inspected papers from title screening and document the twelve local PDFs.

## Reproduction and artifacts

Canonical run root: `/home/marvin/Documents/repositories/parameter-golf/postraining/runs`. Every result-table link names its exact run directory and canonical `metrics.jsonl`. New artifacts were never written into the protected original source tree.

- [Exact training commands and job IDs](latent_jepa_geometry_commands_20261024.jsonl). All used `mlq`, max parallel runs 1 and priority 1.
- Exact analysis commands (`latent_jepa_geometry_analysis_commands_20261024.jsonl`, not committed in this repository), all cancelled or skipped before execution.
- [Full results and incomplete-run states](latent_jepa_geometry_results_20261024.json). “Incomplete” in this file includes user-cancelled runs; it does not mean jobs remain queued.
- [Unexecuted AdamW control panel](latent_jepa_geometry_adam_results_20261024.json).
- [Adaptive protocol and hypotheses](latent_jepa_geometry_protocol_20261024.md).

Training source worktrees were `latent-jepa-geometry-20261024` (base/fixed-code arms), `latent-jepa-geometry-prefix-20261024` (prefix diagnostic), and `latent-jepa-geometry-span-20261024` (scalar span). The separate analysis worktree assembled the consolidated helpers without modifying the sources used by active jobs; its package was copied into the main geometry worktree after cancellation. The main worktree then received the post-stop optimizer correction, so its current source differs from the completed-run recipe. The prefix, span, and analysis worktrees retain the earlier source snapshots. The original `.worktrees/latent-jepa-20261024` source was not edited.

The first line attempt (14836) failed at its first benchmark because a newly created fixed decoder was not in eval mode. Circle attempt 14837 was cancelled to fix that bug; neither is efficacy evidence. Fresh `r1` directories were used after the fix. Subsequent planned jobs were cancelled/skipped at the user’s stop request. No further geo workload is running, queued or held.
