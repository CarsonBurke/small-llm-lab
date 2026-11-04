# Latent JEPA reasoner: proxy framework plan (2026-10-24)

## Premise (agreed)

- A high-bandwidth continuous latent is a better medium for mental math than text.
- The open problem is credit.
- The actor thinks only in latents, one per token, as a pure latent stream: the predictor consumes its own sampled latents and never decoded tokens.
- A detached decoder reads latents as tokens. It exists only to verify progress and grade the answer.
- Credit comes from a hindsight goal-conditioned critic that predicts which answer the current policy will reach. Only the critic is queried with the privileged true answer a*; the actor never sees it.
- The actor follows the critic's pathwise action gradient, the TD7 analogue with the latent as the action. There is no backprop through generated history.

## Order of operations

1. Framework: this plan, the code and CPU tests (`postraining/latent_jepa/`, `postraining/tests/test_latent_jepa.py`).
2. Pretrain the proxy latent model (`pretrain.py --arm latent`), plus the matched token control (`--arm token`).
3. Pretrain the decoder on the frozen latent model (`decoder.py`).
4. Build the critic from the latent model and pass the frozen-policy gate (`gate.py`).
5. RL (`rl.py`). It is fail-closed on the gate.

Everything runs on the proxy. Nothing derives from earlier latent code in this repo.

## Task

- Prompt: `BOS a1 + ... + a12 =`, with two-digit terms.
- Completion: `<think> a1 + ... + a5 = s5 ; s5 + a6 + ... + a9 = s9 ; s9 + a10 + a11 + a12 = s12 ; </think> <answer> s12 </answer> EOS`.
- A partial sum is written every `write_every` added terms (default 4). Between partials the running sum is silent.
- Held-out problems are a deterministic hash bucket of the term tuple (1/64). Training never samples it.
- The pretraining corpus is half traces and half a fixed random sparse bigram language (branching 4, Dirichlet weights) over the disjoint tokens 20-255.
- Reward is 1 iff the decoded answer span parses and equals the sum. The verifier is structural.

## Latent model (MotionJEPA adapted to text)

- **Encoder E.** It maps token t's local window (tokens t-2..t, no absolute position) through a small transformer and a BatchNorm projector to e_t in R^64.
  - It is local on purpose. A contextual encoder reads the prompt as tokens, so it could compute the sum and hand it to the predictor; the latent stream would then not be where the reasoning happens.
  - The contextual arm is `--encoder-window 0`, which requires `--target-detach`.
- **Predictor P.** A causal transformer over latents only. In a latent-only LM the latent is the action, so there is no action conditioning. It regresses the next latent directly. The traces are deterministic given the prompt, so pretraining has no noise model; exploration noise is an RL choice (see RL).
- **Loss:**
  - pred = MSE(mu_t, e_{t+1}), with targets not detached, as in MotionJEPA;
  - plus .5 times the inverse-dynamics CE of token_{t+1} from (e_t, e_{t+1});
  - plus .25 times SIGReg(e), per position across the batch.
  - MotionJEPA's difference-image encoder becomes the token that changed: for text, the change between consecutive frames is exactly one discrete token.
- **Exposure.** Two extra predictor passes feed back the detached prediction sg(mu) at half the input positions, so errors chain over up to two self-fed steps. Fed passes score against detached targets. Pred averages over all passes.
- **Monitor readout.** A 2-layer probe on detached encoder latents (`readout_ce`), trained alongside pretraining so free-run benches are readable mid-run; it sends no gradient into the model, and stage 3 fine-tunes it. A linear monitor read `<think>` at 0% while the predictor was 94% nearest-neighbour accurate (first run, job 14802), so it is not linear.

## Decoder (detached)

- The pretraining monitor readout, started from its pretraining weights and fine-tuned with the same objective (encoder latent e_t -> written token t, clean text) on the frozen final encoder, so it settles on exactly the latents RL is graded against.
- It trains only on encoder latents, never on P's outputs, so it reports what a latent says and cannot learn to correct P toward the reference.

## Benches (every stage, held-out bucket, fixed seeds)

- **Free-run (primary).** Mean rollout (noise 0) on 1024 held-out prompts. Reported:
  - accuracy, validity, per-partial accuracy and length;
  - sampled rollouts at exploration scales 0.1, 0.2 and 0.4 (per latent dimension; latents are near unit variance), 8 per prompt: accuracy, mixed-group rate, any-reach.
- **Readout fidelity:**
  - clean and corrupted (counterfactual) encoder latents;
  - teacher-forced mu_t against token_{t+1}.
- **Re-encode consistency.** Relative MSE between the latent stream and E(decoded text), and the decoder's agreement on the re-encoded stream.
- **Latent geometry and sanity:**
  - effective rank (trace and general positions);
  - copy-baseline MSE against pred;
  - BN train/eval parity.
- **Token control.** The same corpus, steps and schedule with a 6-layer LM (about 1.24M params; the latent actor, E+P, is 1.45M). Its greedy accuracy and its T=1 sampled accuracy and mixed-group rate are the "cot" references.

## Pre-fixed success criteria

- **Pretraining (bed calibration).**
  - Held-out mean free-run accuracy must be between 10% and 60%, and validity at least 95%.
  - If accuracy is outside the band, change `write_every` (silent terms per segment) and rebuild, rather than tuning RL around it.
  - The matched token control is reported on the same panel.
- **Decoder.** Counterfactual readout fidelity (corrupted encoder latents) must be at least 99%.
- **Sampled exploration.** At the chosen scale, the mixed-group rate must be at least 30%. The scale is picked from the {.1, .2, .4} sweep, extending it if needed.
- **Gate.** All of the following, on all prefixes and on prefixes where a* was never reached:
  - on think-span roles, the critic's gradient direction raises a*'s reach rate (cluster-bootstrap 95% lower bound above zero);
  - it beats matched random directions and the gradient for a near-miss wrong answer, each by more than two prompt-clustered standard errors;
  - the Spearman correlation between the predicted and measured change in p(a*) has a 95% prompt-bootstrap lower bound above zero.
- **RL.**
  - Held-out mean free-run accuracy beats the pretrained base and the token control's greedy accuracy, beyond the panel's binomial standard error.
  - The exploit rate and critic fresh/after gap stay flat.

## Critic

- It is initialized from P's trunk, with a grammar-masked autoregressive answer head: a digit or null first, then digits or END, at most 4 digits. The head is a normalized distribution over answers.
- Its input is the latent history, prompt then completion. Output p gives p_C(answer | z_<=p).
- Training uses hindsight labels: every scored position of a rollout is labelled with the answer that rollout produced. There are no reference traces.
- Rollouts come in branch groups: a shared prefix up to a random branch point, then 8 continuations. Within a group, outcomes differ only through latents at and after the branch, which gives interventional data for C's z pathway.
- `diagonal` gives output p a gradient only into its own input z_p, never into z_<p. This is exactly the pathwise term with no cross-time credit.

## Frozen-policy gate

- Train C on fresh rollouts of the frozen policy, logging its loss on each fresh batch before stepping on it.
- Calibration: the critic's p(a*) before any action against the empirical reach rate over 32 samples, bucketed.
- Directional test on held-out prefixes of one sampled base trajectory per prompt, at one slot per role chosen from its decoded text: a written partial-sum digit and the EQ that ends a silent span (think roles), a copied term digit and an answer digit (reported only):
  - perturb z_t by eps * sqrt(k) * s (eps exploration-noise lengths), for eps in {.5, 1}, along the critic's gradient of p_C(a*) (the natural gradient under isotropic noise), along 4 matched random directions, along the gradient for a near-miss wrong answer a', and back toward the mean;
  - continue 32 branches with common random numbers;
  - measure the change in a*'s and a''s reach rates, and the within-prefix rank correlation of predicted against measured change.

## RL

- **Actor:** the predictor (input map, trunk, mean projector). Frozen: the encoder (prompt only), BatchNorm statistics and the decoder.
- **Exploration:** z_t = mu + s * eps_t with an explicit per-dimension scale s, the gate's.
- **Loss (pathwise):** minus the mean over valid latents of p_C(a* | sg(z_<t), z_t(theta)), where z_t(theta) = mu_theta(sg(z_<t)) + s * eps_t uses the recorded eps, through the critic's diagonal forward. Add kl_coef times KL(N(mu_old, s) || N(mu_new, s)); 4 actor epochs per batch against the critic as it was before seeing the batch, so the KL binds and the critic is out of sample.
- **Controls:** `--estimator score` (group-relative score function on the same Gaussian policy, no critic) and `--credit-region think` (the answer span is a copy of the last partial).
- **Critic:** 4 steps per iteration on a replay of the last 4 iterations. Fresh and after losses are logged.
- **Telemetry:**
  - reward, mixed groups, null answers;
  - the critic's fresh/after CE and calibration error at the branch point;
  - exploit rate (p_C(a*) > .5 at any position of a rollout that missed a*);
  - mean move in units of s, after the step;
  - per-module gradient-norm shares of the think, answer and KL terms;
  - Adam |m_hat|/sqrt(v_hat);
  - the full bench every 250 iterations.

## Engineering

- GPU work goes through `mlq --max-parallel-runs 1`.
- Training uses torch.compile, bf16 autocast and fused AdamW, with data generated on the GPU in 50-batch chunks.
- Each run directory holds a manifest whose contract includes the package source SHA-256s; a changed contract is rejected on resume. It also holds a source snapshot, `metrics.jsonl`, `samples.jsonl` and atomic checkpoints with recorded SHA-256s. TensorBoard goes to `<run>/tb`, except pretraining, which writes to the main checkout's `tb_logs/<run name>` (the pretraining dashboard); the manifest records the location.
- Every stage verifies its parents' digests.
