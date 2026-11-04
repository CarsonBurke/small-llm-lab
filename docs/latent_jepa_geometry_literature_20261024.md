# Literature and geometry analysis — 2026-10-24

This is a literature/derivation contribution, not experimental evidence. Primary sources were opened through web browsing. Main-text methods, results, limitations, and relevant appendices were inspected for DA-LeWM, LeJEPA, MotionJEPA, and histogram regression; numeracy articles were inspected for their claims and mechanisms. I did not verify every proof or reproduce paper experiments. Local text extractions are in `/var/tmp/ljepa_literature/`.

## Recommendation to test

Keep semantic geometry in a fixed or externally anchored subspace, separate from a learned nuisance/residual subspace. For the first decisive diagnostic, compare fixed scalar digit targets, fixed ordinal/CDF targets, and token CE using identical predictor/data/budget/seeds. A scalar oracle is the cleanest test of the original roughly-linear/MSE claim, but a negative scalar result does not reject all continuous targets: conditional averaging destroys modes. A CDF embedding avoids that particular information loss and gives graded errors without cross-entropy.

For a digit d, let nine coordinates be `phi_k(d) = 1[d > k]`, k=0,...,8. Use unbounded real predictor coordinates and ordinary squared error, without sigmoid, softmax, or log loss. Then `||phi(d) - phi(e)||² = |d-e|`. For a continuous value y, the analogous target is the threshold function `1[y > u]`, optionally smoothed with a fixed bandwidth; integrated squared error is a CRPS/Cramér-style objective. Finite threshold grids are a computational approximation. This mechanism is derived here from the definition; it is not a measured claim about this model.

Unlike scalar regression, the conditional mean of these features identifies all digit probabilities: q_k=P(d>k), so P(d=0)=1-q_0, P(d=j)=q_(j-1)-q_j, and P(d=9)=q_8. A direct neural prediction need not be monotonic during training, so do not claim it is always a probability distribution. For deterministic grading, nearest-codeword decoding remains defined off the manifold. If sampling probabilities are needed, a separately specified monotonic projection/readout is needed. Nearest-codeword decoding of a conditional CDF optimizes absolute-error risk (median), not classification accuracy; distribution recovery plus mode decoding is a separate readout choice and must be stated. Detached learned readouts help compare representation quality but do not remove this distinction.

This objective is not CE in disguise: its output-space Hessian is constant and diagonal, while CE couples categories via softmax; its class costs depend on numeric distance. It nevertheless contains discrete digit supervision and should be called supervised geometric regression, not unsupervised discovery. A finite invertible feature map alone is not enough to prove an advantage over CE. The testable reason to expect a benefit is shared directions for similar numeric errors; the same sharing can impede exact residue computation.

## Topology and what the oracle can establish

The units digit represents a residue modulo 10. A circle gives correct adjacency for 9↔0, but a line gives absolute digit magnitude. Neither by itself represents the full number-line distance between 43 and 46 at arbitrary decoding positions. A digit embedding cannot distinguish 13, 43, and 103 when the local window ending at the units digit is the same. The encoder is deliberately local, so this ambiguity is structural, not fixable by a stronger regularizer.

For modulo arithmetic, a circular target `[cos(2*pi*d/10), sin(2*pi*d/10)]` has smooth graded chord distance and makes additions rotations, but its conditional mean retains only the first Fourier moment: uniform and several multimodal distributions map to zero. Additional Fourier harmonics can restore information while weighting low frequencies to retain graded geometry. Including every harmonic equally recovers a simplex-like distance, so report kernel/distance shape explicitly. Circular and ordinal targets answer different questions.

For the user's literal goal, 'about 43, give or take 3', a full-value target must come from a locally parseable written numeral or an explicit arithmetic-state annotation. The former does not ask the encoder to solve the sum but needs numeral-span alignment and enough local window to parse all digits. The latter is privileged supervision/oracle state, and cannot be silently presented as a self-supervised solution. With a 3-token encoder, 4-digit sums are not fully observable at units slots. Carry boundaries also make individual digit errors poor proxies for full-value error.

## Primary sources

### LeJEPA — actual reference correction

Balestriero and LeCun, *LeJEPA: Provable and Scalable Self-Supervised Learning Without the Heuristics*, https://arxiv.org/abs/2511.08544 (HTML https://arxiv.org/html/2511.08544).

Verified: SIGReg matches random one-dimensional projections to Gaussian characteristic functions through an Epps–Pulley statistic. Its geometry argument concerns worst-case downstream probe risk with unspecified tasks; it does not prove task-specific semantic distances. Isotropic marginal spread does not identify which numeric values should be neighbors. A deterministic ordered block cannot itself have an isotropic Gaussian distribution; regularizing it toward one imposes competing objectives. Applying SIGReg only to a residual block is a design inference, not a paper result.

The repo filename `papers/lejepa_2512.19171v3.pdf` is misleading: arXiv 2512.19171v3 is **JEPA-Reasoner**, https://arxiv.org/html/2512.19171v3, rather than LeJEPA. Do not cite that identifier for SIGReg.

### MotionJEPA

Karmann et al., *MotionJEPA: Preventing Temporal Feature Collapse by Capturing Visual Changes in Latent Space*, https://arxiv.org/abs/2609.23881. Local full edition: `/home/marvin/Documents/repositories/reading-list/markdown/2026-karmann-motionjepa-temporal-feature-collapse/paper.md`; code `/home/marvin/Documents/repositories/motion-jepa/`.

Verified: DISReg embeds raw difference images and predicts that embedding from endpoint image latents; a separate regularizer prevents the difference target collapsing. This retains dynamics information rather than imposing arithmetic distances. The flattened variant computes SIGReg over `emb.reshape(1, b*t, d)`; local code confirms this differs from per-time population regularization. The paper's temporal-collapse evidence does not establish numeric order. Text span prediction differs from visual raw subtraction: a short span may be copied from an endpoint's receptive field. Whether longer spans help here remains empirical.

### DA-LeWM

Wang et al., *Decision-Metric Alignment in Latent World Models: Diagnostics and Action-Conditioned Objectives for MPC Planning*, https://arxiv.org/html/2608.18746v1.

Verified: PushT success rises from 49.3±12.2% to 92.7±1.2%, while noncollapsed probe R² varies by at most 0.03. Crucial caveat: these are three **evaluation** seeds; each configuration has one training run. The inverse-only arm captures most global ranking improvement; combined goal-action training adds control success. Elite-stage latent/real ordering remains weak. The authors explicitly say inverse prediction need not force norm alignment because action information could be directional. Thus this supports auditing the consumed metric separately from information decodability, not assuming an auxiliary inverse loss produces numeric geometry.

### Identifiability conditions

Klindt, LeCun, and Balestriero, *When Does LeJEPA Learn a World Model?*, https://arxiv.org/html/2605.26379.

Verified: their linear identifiability result depends on Gaussian world latents and stationary additive-noise transitions; their converse rejects a general guarantee for non-Gaussian alternatives. Finite optimization and latent dimension are explicit limitations. Inference: running-sum traces with discrete residues, local token observations, and changing syntax do not satisfy these conditions. This theorem cannot justify claiming SIGReg will discover the sum's number line.

### Histogram regression / HL-Gauss

Imani et al., *Investigating the Histogram Loss in Regression*, https://arxiv.org/html/2402.13425; foundational Imani and White paper https://proceedings.mlr.press/v80/imani18a.html.

Verified: HL-Gauss minimizes cross-entropy to a smoothed histogram label. It is explicitly classification-style training; under the user's constraint, merely adopting HL-Gauss is CE in disguise. Its empirical optimization benefits also caution against assuming scalar squared loss matches CE once target order is supplied. Those studies concern their datasets and optimization recipes, not a theorem for Muon arithmetic. No gradient-norm argument from SGD should be transferred to scale-invariant Muon/Adam steps without analyzing gradient direction/share.

### Cramér and proper distributional losses

Bellemare et al., *The Cramer Distance as a Solution to Biased Wasserstein Gradients*, https://arxiv.org/abs/1705.10743. Bellemare et al., *Distributional reinforcement learning with linear function approximation*, https://arxiv.org/abs/1902.03149. Shen and Meinshausen, *Engression*, https://academic.oup.com/jrsssb/article/87/3/653/7909013.

Verified: Cramér compares cumulative distributions, keeps outcome geometry, and allows unbiased sample gradients. The linear distributional-RL paper explicitly allows arbitrary real vectors, losing literal probability interpretation, and warns such methods can underperform scalar approximation. Engression uses an energy-score loss; in one dimension it reduces to CRPS. Thus there is established non-CE distributional regression prior art, but no universal superiority result. For our small deterministic digit task, a threshold-feature MSE is cheaper and clearer than learning a sampler with pairwise energy losses.

### Numeric transformer embeddings

Sundararaman et al., *Methods for Numeracy-Preserving Word Embeddings*, https://aclanthology.org/2020.emnlp-main.384/. McLeish et al., *Transformers Can Do Arithmetic with the Right Embeddings*, https://arxiv.org/abs/2405.17399.

Verified: DICE assigns deterministic magnitude-sensitive embeddings and also explores regularizing contextual embeddings. It provides close precedent for fixed numeric anchors, but not proof of faster JEPA targets. McLeish et al. align digits' positional embeddings within numerals and report arithmetic extrapolation improvements. This changes access to place value; it is not simply an output-geometry change. Inference: an output-target intervention can fail because the predictor still lacks a favorable representation of term boundaries and place values.

## Candidates I would not prioritize

- Confusion bootstrapping without numeric anchors: model confusions may reflect syntax, frequency, or memorization rather than magnitude; arbitrary token permutations are otherwise symmetries. Early errors can reinforce wrong geometry.
- A fully learned metric with no scale/rank anchor: the joint model can make hard distinctions cheap or collapse metric eigenvalues. Fixed full-rank feature targets give a cleaner causal diagnostic.
- Full-space isotropic Gaussian constraints on the ordered target: incompatible priors. A residual block is coherent; accepting arbitrary context variation in that block can still dominate distances unless metrics are reported per block.
- A low-frequency-only circle as a universal solution: modulo appropriate but distributionally incomplete and not full numeric distance.
- Multistep differentiable self-feeding: violates the user's one-step BPTT constraint. Detached inputs can test exposure without claiming long-horizon credit.

## Suggested decisive evidence

Predeclare final held-out units teacher-forced accuracy, free-run exact answer accuracy, numeric/circular geometry, and a numeric error measure. Use matched seeds, data stream, optimizer update budget, and inference readouts. Report per-seed results and paired differences, not just a pooled average. Plot learning curves or a fixed threshold crossing time if making a speed claim. Inspect digit confusion matrices and actual trace/carry failures when geometry improves but exact units accuracy does not. A fixed target's high geometry correlation is an implementation check, not evidence the predictor computed the sum. Do not make 'continuous credit beats CE' claims unless the CE arm is beaten across seeds at a matched budget.

## Follow-up: direct numeral-span regression prior art and local PDF inventory

Coverage added after the first notes. I read the PDF skill from the available replacement path `/home/marvin/.config/Claude/local-agent-mode-sessions/skills-plugin/db39749f-a646-4953-94d5-65be35f89c29/dffe3a23-60fa-470e-9f4e-524eba488cc4/skills/pdf/SKILL.md`; the catalog's synced path was missing. PDF text was extracted with `pdftotext -layout` into `/var/tmp/ljepa_literature/local-papers/`. Cached reading-list Markdown was preferred for Coconut and JEPA-Reasoner because two-column PDF extraction interleaves paragraphs. This is semantic reading, not a visual audit of every PDF page.

### Closest direct precedent: xVal

Golkar et al., *xVal: A Continuous Numerical Tokenization for Scientific Language Models*, https://arxiv.org/html/2310.02989, especially sections 2.1–2.2 and Appendix A.

Verified: xVal parses complete numerals, replaces each with one `[NUM]` token, scales its embedding by the value, and uses a dedicated scalar number head trained by MSE/NMSE. Inference fills predicted `[NUM]` positions from that head. This closely precedes whole-numeral scalar regression and rendering; it is not a novel idea to claim here. Its strongest evidence concerns scientific interpolation. Its arithmetic evaluation includes complete-expression output regression, reporting R² rather than exact units accuracy. Consequently, it supports the architecture's plausibility, not our desired faster-than-CE claim. Our byte stream plus pre-numeral auxiliary target differs from xVal's whole-number input tokenization.

This source's methods, main results, and arithmetic appendix were read. Important distinction: smooth input-and-output numerical maps improve inductive bias for continuous functions; a units-digit projection is still discontinuous. High R² of full-value prediction does not establish exact arithmetic.

### NumGPT

*NumGPT: Improving Numeracy Ability of Generative Pre-trained Models*, https://arxiv.org/html/2109.03137, methods (numeral parser, prototype embedding, output heads, numeral-aware loss).

Verified: it parses complete numerals and represents mantissa by smooth fixed prototype features, exponent by learned discrete embeddings. Output separates selector, text, exponent, and mantissa heads; the mantissa uses Gaussian density around a scalar prediction. Thus numeric parsing plus continuous value prediction is established prior art, but categorical exponent/selector losses remain. Its synthetic arithmetic judgment tasks and generation experiments do not establish pure latent-MSE superiority or seed-robust units computation. Methods and experiment design were read; not all appendix details audited.

### Number Token Loss

Zausinger et al., *Regress, Don't Guess — A Regression-like Loss on Number Tokens for Language Models*, ICML 2025, https://arxiv.org/html/2411.02083 and https://proceedings.mlr.press/v267/zausinger25a.html.

Verified: NTL-MSE regresses the expectation of numeric-token values; NTL-WAS penalizes distribution mass according to numeric distance. The paper states that **all experiments combine NTL with CE**. It also compares a scalar regression head and xVal, and identifies mean-matching degeneracy in NTL-MSE. This directly supports evaluating distance-aware training, but cannot be cited as evidence that pure MSE replaces CE effectively. Token-wise numeric costs do not automatically become complete-number costs. Methods, baseline choices, result summaries, and relevant arithmetic/tokenization appendix findings were inspected; full appendix proofs were not audited.

### Earlier continuous numeral density

Spithourakis and Riedel, *Numeracy for Language Models: Evaluating and Improving their Ability to Predict Numbers*, ACL 2018, https://aclanthology.org/P18-1196/ and https://arxiv.org/abs/1805.08154.

Verified from abstract/introduction/method descriptions: models whole numerals using a continuous density and decimal precision rather than only a fixed numeral vocabulary. It motivates semantic numeral units. It is density likelihood training, not our non-CE MSE claim. I did not read this paper's entire main text during this follow-up; do not describe coverage as exhaustive.

### Classification of every local `papers/*.pdf`

The following inventory is title/abstract screening unless deeper coverage is explicitly stated. It does not imply full-paper reading of unrelated PDFs.

| Local PDF | Actual title / subject | Relevance and coverage |
|---|---|---|
| `lejepa_2512.19171v3.pdf` | JEPA-Reasoner: Decoupling Latent Reasoning from Token Generation | Highly relevant architecture; full main text read via cached Markdown and extracted text, plus targeted appendix checks. Uses CE pretraining, EMA embedding targets, normalized cosine prediction, detached Talker training; no imposed numeric metric or direct whole-numeral regression. Its bounded sphere distance is not a guarantee of arithmetic correctness. |
| `coconut_2412.06769.pdf` | Training Large Language Models to Reason in a Continuous Latent Space | Full main text read, using cached Markdown plus extracted text. Differentiable chained hidden states trained through future text NLL and curriculum. This uses multistep gradient paths and CE, so it does not solve the user's one-step continuous-credit problem. |
| `jedi_2605.13013v1.pdf` | JEDI: Joint Embedding Diffusion World Model for Online Model-Based Reinforcement Learning | Main text read, methods and limitations included; some figure label extraction is corrupt, and those values were not used. Diffusion objective accommodates multimodal future latents, with stop-gradient target, random switching, reward/termination CE, and REINFORCE actor. No numeral alignment. Not a cheap or isolated replacement for this deterministic arithmetic proxy. |
| `self_distilled_reasoner_2601.18734v3.pdf` | Self-Distilled Reasoner: On-Policy Self-Distillation for Large Language Models | Main text read, with targeted appendix limitations. Teacher sees privileged solution; student rollout receives token-distribution divergence. Dense supervision is still distribution matching over vocabulary, not numerical partial credit. No whole-number metric guarantee. |
| `2604.06159v1.pdf` | Target Policy Optimization | Title/abstract screened; policy-space targets for sparse-reward RL, not numeric latent metric construction. No substantive evidence used. |
| `bolmo_2512.15586v2.pdf` | Bolmo: Byteifying the Next Generation of Language Models | Title/abstract screened; byte-level conversion and character reasoning, relevant background for byte tokenization but not geometric latent targets. No substantive evidence used. |
| `diffusionblocks_2506.14202v3.pdf` | DiffusionBlocks: Block-Wise Neural Network Training via Diffusion Interpretation | Title/abstract screened; local network-depth learning to reduce activation memory, distinct from one-step temporal credit. No substantive evidence used. |
| `gtf_deer_parallel_in_time_2605.12683v1.pdf` | Parallel-in-Time Training of Recurrent Neural Networks for Dynamical Systems Reconstruction | Title/abstract screened; sequence-parallel recurrent training, not evidence that numeric output alignment suffices. Parallelizing BPTT does not meet a ban on long BPTT. |
| `delightful_policy_gradient_2603.14608v1.pdf` | Delightful Policy Gradient | Title/abstract screened; advantage/surprisal gating of policy gradients, no numeric output geometry. No substantive evidence used. |
| `delightful_corner_escape_2605.11908.pdf` | Delightful Gradients Accelerate Corner Escape | Title/abstract screened; softmax policy corner escape, no direct claim about supervised arithmetic MSE. Do not transfer its mechanism to this result. |
| `uno_diffusion_augmented_2609.04010v1.pdf` | Unlocking Lossless Speedups in LLMs via Discrete Diffusion | Title/abstract screened; diffusion-augmented parallel sampling with autoregressive distribution retained, not continuous numeric credit. |
| `vapo_2504.05118v3.pdf` | VAPO: Efficient and Reliable Reinforcement Learning for Advanced Reasoning Tasks | Title/abstract screened; value-model PPO with reasoning rewards, not an aligned target-latent objective. |

### Whole-numeral target and fairness of the new candidate

Predicting the entire next written numeral at EQ, before its first digit is visible, addresses the teacher-forced prefix shortcut. The target parser uses only a bounded local numeral span and never computes the input sum. This is semantically local target supervision, analogous in spirit to xVal's number head. It changes the prediction unit and supplies a numeric parser; neither advantage should be hidden.

Scalar injection at inference is a distinct readout policy: predicting one real number and rendering its digits bypasses the learned digit decoder for that span. Report its results separately from detached decoder free-run results. A gain there can establish a useful numeric regression system, but cannot by itself show the original latent decoder learned exact token transitions or that target geometry alone caused improvement.

The new target's numeric correlation is fixed by construction. Meaningful evidence is held-out predicted full-value error, exact/±3 accuracy, free-run result under a clearly stated policy, and seed variation. Token CE should also receive a matched pre-numeral numeric probe if claiming that its internal full-value estimate is worse.
