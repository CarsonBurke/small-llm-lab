# H-Net v1 and "v2": implementation notes

Compiled 2026-11-04. Provenance tags used throughout:

- [PAPER] Hwang, Wang, Gu, arXiv 2507.07955v2.
- [CODE] goombalab/hnet at 3673fe1 (clone: `code_v1/`), read, not executed.
- [BLOG1], [BLOG2] Cartesia, "From Tokens to Bytes" parts 1 and 2, both dated 2026-10-28.
- [DATA] My own parse of the data embedded in the blog's JS bundles (`blog_raw/assets/`). The numbers
  are measured; what they mean is my inference. The prose never states them.
- [3P] A third party. Unverified unless stated.
- [INF] My inference. Not stated by any source.

"v1" = the paper and public code. The blog calls it "LH-Net".
"v2" = the user's name for what the blog calls "our current internal H-Net".

## 0. Bottom line

1. **No public code implements v2.** Section 5 has the evidence and the limits of that claim. The blog
   says only "which we plan to release" and "We plan to release some of these architectures to the
   community over time."
2. **The blog does not specify v2.** It gives no equations, no router form, and no statement about
   the STE, EMA, or loss form. It states exactly one architectural difference, and that one is
   qualitative: v1 "aims to draw chunk boundaries only after it sees the start of the next chunk."
   Everything else about v2's mechanism has to be inferred, or treated as a variant (section 4).
3. **The best evidence is not in the prose.** It is in the chunk-viewer data: v2 boundaries are
   labelled as the last byte of a chunk, v1 boundaries as the first byte, v2's p values are strongly
   bimodal (v1 has no p in the data, so this cannot be compared directly), and byte 0 is usually not a
   boundary.
4. **A caution about the blog's comparison.** v1 and v2 often fire on the same byte (d=0 is the largest
   offset for most sources, but not all; section 2.5). The two are rendered under different labelling
   conventions, so some of the visual contrast in the viewer may come from labelling and not from
   the model. This does not explain everything: character-end alignment clearly improves for Hindi,
   Thai, Korean, and Chinese (section 2.5).

---

## 1. V1 specification

### 1.1 Overall structure

[PAPER] eqs 1-3, stage s = 0..S-1:

```
xhat^s = E^s(x^s)
(x^{s+1}, p^s) = Chunk(xhat^s)
zhat^S = M(x^S)
z^s = Dechunk(zhat^{s+1}, p^s) + Linear(xhat^s)
zhat^s = D^s(z^s)
```

[CODE] `hnet/models/hnet.py`, forward order:

1. `pad_dimension`: concat a shared `nn.Parameter` (zeros init, size D^s - D^{s-1}), only if the
   dimension grows.
2. encoder
3. `residual = residual_proj(h)`, computed in fp32 from the encoder output
4. router, on the encoder output
5. chunk
6. `main_network` (recursive)
7. dechunk
8. `out = out * STE(selected_probs) + residual`
9. decoder
10. truncate `h[..., :D]`, where D is the outer stage's dimension

Returns `(h, [bpred_output, *inner])`. The innermost network has layout length 1, all others have 3
(encoder, main, decoder). [PAPER] widths are monotone, and reduction takes the first D^s dims.

### 1.2 Routing: boundary prediction

[CODE] `hnet/modules/dc.py`, `RoutingModule`:

```python
# q_proj_layer, k_proj_layer = nn.Linear(d, d, bias=False), identity-init, flagged _no_reinit
cos_sim = einsum("b l d, b l d -> b l",
                 F.normalize(q(h[:, :-1]), dim=-1),
                 F.normalize(k(h[:, 1:]), dim=-1))
boundary_prob = clamp((1 - cos_sim) / 2, 0, 1)
boundary_prob = F.pad(boundary_prob, (1, 0), "constant", 1.0)   # first position forced to p=1
# packed mode: boundary_prob[cu_seqlens[:-1]] = 1.0
boundary_prob = stack((1 - p, p), -1)
selected_idx = argmax(-1)
boundary_mask = selected_idx == 1        # & mask when masked
selected_probs = boundary_prob.gather(-1, selected_idx.unsqueeze(-1))   # max(p, 1-p), shape (..., 1)
```

Details that matter:

- **Inputs.** q is applied to t-1 and k to t. Paper eq 4 writes q_t, k_{t-1}, so the names are swapped
  relative to the code. Follow the code when loading checkpoints.
- **Decision is deterministic.** There is no Gumbel, no sampling, no temperature, and no softmax
  anywhere in the router. Boundaries are argmax in both training and inference.
- **Tie.** argmax picks index 0 at p=0.5, so the boundary condition in forward is p > 0.5, and `step`
  also uses `> 0.5`. The paper says p >= 0.5. [3P] main-horse's implementation uses `>= .5`.
- **Eq 6 confidence.** c_t = p_t if b_t else 1 - p_t, which is `selected_probs`.
- **Init.** With identity q/k on near-orthogonal states, cos is about 0, so p is about 0.5.
  [3P] vaibhav-iint reports the stage-1 router "never leaves its initialization" in small runs.
- **Inference state.** `RoutingModuleState(has_seen_tokens, last_hidden_state)`. It stores the hidden
  state, not the projected key. `step` computes the same cosine against `last_hidden_state`, with p=1
  if no tokens have been seen.

### 1.3 Chunk layer: downsampling

[CODE] `ChunkLayer` is pure selection of h at boundary positions. There is no pooling.

- Packed mode: `h[boundary_mask]`,
  `next_cu_seqlens = F.pad(mask.cumsum(0)[cu_seqlens[1:] - 1], (1, 0))`, `next_max_seqlen = max(diff)`.
- Masked mode:
  ```python
  token_idx = arange(L)[None] + (~mask).long() * L
  sorted = argsort(token_idx)        # then gather first next_max_seqlen
  next_mask = arange(M)[None] < num_tokens[:, None]
  ```
- `step`: `h[boundary_mask]`.

[PAPER] E.1: max pooling, mean pooling, and cross-attention pooling within a chunk all perform
"on-par" with selection (Fig 13).

### 1.4 Dechunk: EMA and plug-back

[CODE] `DeChunkLayer(d_model, dtype=bfloat16, block_size=256, headdim=32)`; d must be divisible by 32.

```python
p = clamp(boundary_prob[..., -1].float(), 1e-4, 1 - 1e-4)
# packed: p = p[boundary_mask].unsqueeze(0); seq_idx = get_seq_idx(cu_seqlens)
# masked: gather p by the sorted indices [:, :M]
dt = log(1 / (1 - p)).to(bf16)
x  = (h / dt[..., None]).to(bf16)
A  = -ones(nheads, fp32)
b  = p.to(bf16)
c  = ones_like(b)
out = mamba_chunk_scan_combined(
    rearrange(x, "b l (h p) -> b l h p", p=headdim),
    repeat(dt, "b l -> b l h"), A,
    rearrange(b, "b l -> b l 1 1"), rearrange(c, "b l -> b l 1 1"),
    chunk_size=256, seq_idx=seq_idx)
plug_back_idx = cumsum(boundary_mask) - 1
out = gather(out, index=plug_back_idx expanded)
```

- **Algebra.** With A=-1 and dt=-log(1-p), exp(A dt) = 1-p and dt B x = p h. So this is exactly the
  chunk-indexed recurrence of paper eq 5:
  `zbar_k = P_k zhat_k + (1 - P_k) zbar_{k-1}`, where P_k is p at chunk k's selected position, with zero
  initial state and seq_idx resetting it at document boundaries. The Mamba kernel is only a fast
  implementation. It is exact only up to bf16 rounding, because dt, x, and b are each rounded separately.
  [INF] I derived this from the arguments and confirmed it against the closed form in `step` below. An
  independent review confirmed it by hand against the local mamba-ssm kernels (`ssd_chunk_state.py`,
  `ssd_chunk_scan.py`, `ssd_state_passing.py`, at a newer HEAD than the pin).
- **The EMA runs over chunks, not bytes.**
- **There is no "step back", pad, or shift in v1.** The index is `cumsum(b) - 1`, so byte t uses the
  latest chunk at or before t, *including its own boundary*. Paper eq 8 says the same:
  `ztilde_t = zbar_{sum_{k<=t} b_k}`. The first position is always a boundary, so the index is >= 0.
- **Causality.** Chunk k consumes h_t at its firing position t, and its output reaches the decoder at
  t, which predicts byte t+1. This is causal only because the output label is the next byte.
- **Step.** `result = p * current + (1 - p) * last_value`, with the p clamp done in the hidden dtype
  (not float as in forward) and p=0 on a non-boundary, so `last_value` is carried unchanged. State: `DeChunkState(last_value)`. Prefill
  stores `out[:, -1]`.

### 1.5 STE confidence (upsampler)

[CODE] `hnet.py`:

```python
class STE: forward returns ones_like(x); backward is identity
residual_func = lambda out, residual, p: out * ste_func(p) + residual
```

[PAPER] eqs 7, 9: `STE(c) = c + stopgradient(1 - c)`, `upsampled_t = STE(c_t) * ztilde_t`.
The forward value is 1, so confidence does not scale the forward signal. It only creates a gradient
path to p: d/dc of the output is ztilde. The router receives gradient through this path and through
p/dt inside the dechunk EMA.

Commit 9ba5b1f (2025-07-12) removed a duplicated `ste_func`, so an early copy of the code differs.

[3P, Cartesia staff] brwa-cartesia on issue #17: removing the STE (upsample = c*z) increases router
confidence; p typically drops to about 0.53, then goes back up.

### 1.6 Ratio loss

[PAPER] eq 10; [CODE] `hnet/utils/train.py::load_balancing_loss`:

```python
F = boundary_mask.float().mean()      # no gradient
G = boundary_prob[..., -1].float().mean()
L = ((1 - F) * (1 - G) + F * G * (N - 1)) * N / (N - 1)
```

- L_total = L_AR + alpha * sum_s L_ratio^s, with **alpha = 0.03** [PAPER].
- Targets: N^0=6 for 1-stage; N^0=N^1=3 for 2-stage; N^S=1.0 for the LR rule.
- At F=G=1/N, L=1. It is not a strict minimum: L can go below 1.
- [INF, derivation] dL/dG = N/(N-1) * (N*F - 1). The gradient is on G only, uniform in p over positions
  (not uniform in parameters: dp/dtheta varies through the normalized cosine and vanishes at cos near
  +/-1), and it vanishes when F is exactly on target. So the ratio loss has no term that favours one
  position over another. Discrimination must come from the AR loss via the EMA and STE paths.
  [3P] vaibhav-iint reaches the same algebra and blames it for the stuck stage-1 router.
- The code's docstring: "This is the loss we used for all experiments. It computes the loss on each device/minibatch, and then averages the loss over all devices/minibatches. It is
  possible that computing the loss on each example is better, or that computing the statistics over
  the entire (global) batch would have been better."
- First-position forced p=1.0 values are included in F and G as written.

### 1.7 Residual and norm balance

- **Residual.** [CODE] `residual_proj = nn.Linear(d, d, dtype=fp32)`, weight zero-init, `_no_reinit`.
  The bias keeps the default init; it is **not** zeroed.
  [PAPER] says the residual is "initialized close to 0" and that this mattered in earlier versions.
  [3P] main-horse: with default kaiming init the characteristic early ratio spike disappears.
- **Separation of streams.** [PAPER] The projection is on the residual path only.
- **Norm balance.** [CODE] There is no parameter norm balancing. Each Isotropic network ends in
  `rmsnorm(prenorm=False, residual_in_fp32=True)`, so "norm balance" means [PAPER] RMSNorm at the end
  of each E, D, and M. Layers use prenorm RMSNorm (eps 1e-5) with fp32 residuals.

### 1.8 Layers and configs

[CODE] `isotropic.py`, `block.py`, `configs/*.json`. Layout regex is `([mMtT])(\d+)`; lowercase means
no MLP. SwiGLU has no bias, multiple_of=128. Mamba2: d_conv=4, expand=2, d_state=128, chunk=256.
All configs: vocab 256, no tying, num_heads 16 per stage.

| Config | arch_layout | d_model | d_intermediate | rotary_emb_dim | window_size |
|---|---|---|---|---|---|
| 1stage_L | ["m4",["T22"],"m4"] | [1024,1536] | [0,4096] | [32,48] | [1023,-1] |
| 1stage_XL | ["m4",["T24"],"m4"] | [1024,2048] | [0,5504] | [32,64] | [1023,-1] |
| 2stage_L | ["m4",["T1m4",["T26"],"m4T1"],"m4"] | [1024,1024,1536] | [0,2816,4096] | [32,32,48] | [1023,1023,-1] |
| 2stage_XL | ["m4",["T1m4",["T27"],"m4T1"],"m4"] | [1024,1536,2048] | [0,4096,5504] | [32,48,64] | [1023,1023,-1] |
| 2stage_XL_code | same as XL with T28 | | | | |
| 2stage_XL_chinese | same as XL with T30 | | | | |

[PAPER] Table 1 (params, BPIC = bytes per inner chunk):

| Model | Arch | D | Params | BPIC |
|---|---|---|---|---|
| Transformer L | T24 | 1536 | 760M | 4.6 |
| LlamaByte | T16 | 1024 | 210M | |
| MambaByte | M28 | 1024 | 190M | |
| SpaceByte | T8+T16+T8 | 768/1536 | 570M | 6.0 |
| SpaceByte++ | M4+T28+M4 | | 850M | |
| H-Net pool/space | | | 850M | |
| H-Net 1-stage L, 6-DC | M4+T22+M4 | | 680M | 4.8 |
| H-Net 2-stage L, (3,3)-DC | M4+T1M4+T26+M4T1+M4 | 1024/1024/1536 | 870M | 7.0 |
| Transformer XL | T24 | 2048 | 1.3B | 4.6 |
| SpaceByte++/H-Net space XL | M4+T31+M4 | 1024/2048 | 1.6B | |
| H-Net 1-stage XL | M4+T24+M4 | | 1.3B | 4.7 |
| H-Net 2-stage XL, (3,3)-DC | T27 main | 1024/1536/2048 | 1.6B | 6.9 |

Parameter rule of thumb [PAPER]: Mamba layer about 6D^2, Transformer about 12D^2 (4D^2 attention +
8D^2 MLP). Always 4 Mamba-equivalent layers in each E and D.

Chunk size reality check [PAPER]: BPIC differs from the product of targets. Targets are 6 and 9, and
achieved BPIC is 4.7-4.8 and 6.9-7.0. On Chinese it is 5.81, on code 7.23.

### 1.9 Init and per-stage gradient scaling

- There is **no per-stage gradient scaling**. Stage balance comes from per-stage LR multipliers.
- [CODE] `_init_weights`: Linears normal(0, 0.02), except names containing "out_proj" or "fc2", which
  use std 0.02/sqrt(n_residuals). n_residuals accumulates from parents: encoder.height +
  decoder.height, then main.height for the innermost. Height: lowercase layer +1, uppercase +2.
  The router and `residual_proj` are never visited, because the traversal covers only encoder, decoder,
  and main (`hnet.py:125-147`); the `_no_reinit` flags appear redundant in practice. mixer_seq: lm_head normal 0.02, embeddings normal
  std 1.0.
- [CODE] `_apply_lr_multiplier(list)`: applies to all params at stage idx, overridden recursively by
  inner stages. Embeddings and lm_head use stage 0's multiplier.
- [PAPER] eq 11, Appendix C:
  ```
  lambda^s = sqrt( N_GPT * (prod_{i=s..S} N^i / prod_{i=0..S} N^i) * (D^S / D^s) ),  N^S = 1.0
  ```
  N_GPT = 4.6 bytes/token on FineWeb-Edu with GPT-2. The paper says this comes from
  LR proportional to sqrt(batch size) and inverse sqrt(hidden dim), and calls it heuristic. It also
  says "a reasonable set of multipliers (e.g., lambda0=2.0, lambda1=1.5, lambda2=1.0) works well in
  general."
- [INF, arithmetic from eq 11]:

  | Config | Lambda |
  |---|---|
  | 1stage_L (N=6) | 2.63, 0.88 |
  | 1stage_XL (N=6) | 3.03, 0.88 |
  | 2stage_L (3,3) | 2.63, 1.52, 0.72 |
  | 2stage_XL (3,3) | 3.03, 1.43, 0.72 |

  The `group_params` docstring example [3.0, 1.7, 0.9] exactly matches none of these. The eq 11 values
  and the "2.0, 1.5, 1.0" example also differ. Which one was used for which run is not stated.
- [3P] main-horse argues the D ratio should be removed under muP, and that the rule implies
  significantly lower base LR for byte H-Nets than BPE.

### 1.10 Optimizer and schedule

- [PAPER] AdamW; WSD with 10% linear warmup and 20% inverse-sqrt decay; peak LR 6.25e-4 (Large), 5.0e-4
  (XL). The paper states **no** weight decay value and no gradient clip (grep finds neither).
  Batch 256, 8192 bytes per sequence for byte models vs 1792 GPT-2 tokens.
- [CODE] `group_params`: weight_decay=0.0 where `name.endswith(".bias") or ".norm." in name`. Requires
  `param._optim` on every parameter, so call the LR multiplier first.
- **Gotcha** [INF, static reading of names]:
  - `.norm.` matches the Mamba mixer's own `...mixer.norm.weight` (mamba_ssm `mamba2.py@a6a1dae`
    `rmsnorm=True`), and `.bias` matches `conv1d.bias` and `residual_proj.bias`. Those get decay 0.
  - `norm1`, `norm2`, and `rmsnorm` do **not** contain `.norm.`, so those RMSNorm weights get base decay.
  - `mixer.dt_bias` fails `endswith(".bias")`. `A_log`, `D`, and mamba's `_no_weight_decay` flags are not
    consulted. Router q/k weights, embeddings, and `pad_dimension` also get base decay.
  - The paper gives no decay value, and nothing shows `group_params` matches the actual runs.
    (The file header says it is not used inside the package; the ratio-loss docstring does claim its
    own use in "all experiments", but `group_params` makes no such claim.)

### 1.11 Generation and inference

[CODE] `generate.py`, [PAPER] section 2.4:

- BOS 254 prepended; EOS 255. `add_bos=True`. Cache: `allocate_inference_cache(1, len + max_tokens, bf16)`.
- Prefill: `forward(mask=ones, inference_params=cache)`, as in training. Router asserts no tokens seen.
- Then `model.step` per byte: pad, encoder step, residual, router step; if boundary, chunk and step
  the inner network, then dechunk; otherwise dechunk carries `last_value`. Then STE (=1), add
  residual, decoder step.
- **Teacher-forced vs free.** The bytes are teacher-forced in training and prefill. Boundaries are
  **never** teacher-forced; the router runs freely on whatever bytes it sees, including sampled ones
  in generation. The only supervised boundary case in the paper is the Appendix F distillation BCE.
- `step` is B=1 only (`mixer_seq.py:141-143`; `Isotropic.forward` also asserts on `seqlen_offset`). Batched stepping is unsolved upstream; [PAPER]
  flags it. [3P] transformers PR #50167 handles it by giving sequences that close no chunk a padding
  position in inner stages, with their state not moved.
- Position ids are unsupported. Load with `torch.load(weights_only=False)`.
- Sampling config: bf16 forward with fp32 residuals.

### 1.12 Paper's own ablations (useful as prior for v2 variants)

- **w/o smoothing**: compression ratios "fluctuate severely", "substantial performance degradation".
- **w/o cosine routing** ("direct probability prediction from individual inputs"): "less critical than
  the smoothing module", but worse stability and final performance. It is therefore the **v1-era
  evidence against** a unary router. It does not test one combined with v2's other changes.
- **w/o STE**: also less critical, also worse.
- **Encoder composition**: M4-M4 best; T2-T2 worst; monotone in Mamba share. Holds for byte and BPE inputs.
- **Hybrid main** (20 Mamba + 7 Transformer, 3:1 interleaved): better than T-only.
- **MoE comparison**: LlamaByte-MoE is much worse than either H-Net.
- **DNA**: M3T1 encoder slightly better than M4.
- Numeric tables for these are at figure level in [PAPER] Figs 7-12. I read captions and text, not the
  chart images.

---

## 2. V2: what the blog actually claims

### 2.1 Exact wording on architecture

> "Throughout this post, we show results with a much improved version of H-Nets, which we plan to
> release." [BLOG1]

> "Since we published the concept of hierarchical networks in 2025, we've made many significant
> improvements to the core architecture and learning mechanisms. We plan to release some of these
> architectures to the community over time. Here we discuss some concrete qualitative areas of
> improvement." [BLOG1]

> "For the purposes of this comparison, we'll call the earlier model the LH-Net, where L can be
> thought of as meaning "lazy" or "lookahead". In brief, this original model aims to draw chunk
> boundaries only after it sees the start of the next chunk.[fn2] This allows LH-Net to have more
> context in creating chunks, but turns out to negatively impact its ability to perform next-token
> (byte) prediction as well as model multiple hierarchies." [BLOG1]

> fn2: "This shares some similarities with BPE as well, which also implicitly looks ahead into the
> future." [BLOG1]

> "Qualitative differences between LH-Net and our current internal H-Net can especially be seen when
> examining recursive hierarchical networks with multiple stages." [BLOG1]

> "Stage 0 chunks from H-Net are generally more meaningful than LH-Net's. For example, when they occur
> in the middle of English words, they generally align better with linguistically meaningful stems."
> [BLOG1]. H-Net: `trackers` -> `track` `ers`, `wondered` -> `wonder` `ed`, `nearby` -> `near` `by`.
> LH-Net: `rhino` -> `r` `hino`, `from the fact` -> `fro` `m the` ` fact`, `mass` -> `mas` `s`,
> `Over` -> `Ove` `r`, `ethical` -> `e` `thical`.

> "In scripts where characters are represented with multiple bytes, such as CJK..., a multistage
> LH-Net doesn't segment characters correctly, even after both stages of chunking." [BLOG1]

> Fig 1 caption: "(4) the chunks are decompressed back into the input resolution and summed with a
> residual". Fig 10 caption refers to "the router's boundary probability p". [BLOG1]

> Footnote: "other improvements (gated attention, MoE, hybrid state space model/linear attention
> layers) are orthogonal, and internally we've found that H-Nets synergize with" them. [BLOG1]

### 2.2 Change list: specified vs underspecified

| # | Claim | Unambiguous | Underspecified | Variants |
|---|---|---|---|---|
| 1 | v1 "aims to draw chunk boundaries only after it sees the start of the next chunk". The blog says this of LH-Net only; that v2 lacks it is implied by the contrast, never stated | v1's description | Whether and how v2 differs. Router function, firing rule, selected vector, dechunk alignment, first chunk | R, S, F |
| 2 | "many significant improvements to the core architecture and learning mechanisms" | Others exist | All of them. None are named | E, T, L, G |
| 3 | "matched to the BPE compression rate (4.57) by using a strong auxiliary loss" | An auxiliary loss achieves the match on the ladder | Form (ratio-type is my assumption), coefficient, batch scope, match tolerance | A |
| 4 | Ladder outer stage "FLOP- and parameter- matched to the tokenization layers" | The match criterion | Width, layer counts, seq length | section 2.4 |
| 5 | 2-stage layout: 4 Mamba-2 at stage 0; "a sliding-window attention block and four more Mamba-2 layers on each side"; 40-layer global Transformer main; "targeting 4x and 2x" | Counts, targets | Widths (not printed), order of SWA vs Mamba, window size, heads | section 2.4 |
| 6 | Optimizer: ladder "Muon optimizer and WSD ... fixed-fraction warmup and decay"; 2-stage "AdamW (0.9, 0.95), weight decay 0.1, clipping 1.0, peak LR 2e-4", "5B token-equivalents of warmup", cooldown last 15% | Those values | Ladder LR, batch, warmup and decay fractions; whether LR modulation stays | L |
| 7 | Multi-stage works much better | Claim | Whether caused by #1 alone | |
| 8 | Boundaries change in context and over training | Observed behaviour | | Use as checks |

Not mentioned at all: STE, confidence, Gumbel, temperature, EMA or smoothing (except "decompressed"),
residual projection or init, RMSNorm, cosine similarity, seq lengths, grad scaling, pad dimension,
torch.compile, batching.

**Note on "stage ... each side" order**: [CODE] v1 uses `T1m4` in the encoder and `m4T1` in the
decoder, which has the same counts as the v2 description. [INF] v2's stage-1 layout may simply be
unchanged, with only widths and the main network differing.

### 2.3 Evidence from the blog's embedded data [DATA]

All from `chunk-viewer-{text,code}-data` (32 sources, 3 examples each; 327,081 bytes in total;
small samples, curated by the authors, not a random panel).

0. **Not one homogeneous export.** 27 examples have p on a .01 grid (English, Chinese, Hindi, Spanish,
   Japanese, Korean, Italian, Python, 2/3 of C++, 1/3 of C), and 69 have 3-decimal p (everything else). The same
   first byte gets different p0 across the two sets (`#` .78 vs .701; `-` 0.0 vs .422; `E` .14 vs .077).
   Within the 3-decimal set p0 is effectively a function of the byte (`<` .858 six times, `/` .422 six times).
   Different checkpoint or different pipeline: I cannot tell. Pooled and cross-source comparisons mix them.
   Mean p|b and p|!b are nonetheless similar: .921/.091 (grid) and .912/.094 (3-decimal).

1. **Labelling.** All current H-Net examples have `ends: true`; the tooltip is
   `i.ends ? 'ends here' : 'starts here'`, and "unfinished (no boundary yet)" marks trailing bytes.
   The viewer parses `e.v1` with ends=false. So: **v2 firing byte = last byte of its chunk; v1 firing
   byte = first byte of its chunk.** [3P] vaibhav-iint independently reads it the same way.
2. **First byte.** v1 always has a boundary at byte 0 (forced). v2 data usually does not: 0% of
   examples for English, Spanish, Hindi, Russian, Go, Java and others; 100% for Chinese, Japanese,
   LaTeX, HTML, Ruby, PHP, Shell. p at byte 0 takes free values (Spanish 0.15, Russian 0.87).
   [INF] p at byte 0 is computed, not forced. Because identical first bytes give near-identical p0 within
   an export, the model evidently saw no varying prior context, so examples are probably run from
   document start. This is compatible with either a unary head or a pairwise router against a BOS that
   the viewer strips. The data cannot distinguish them.
3. **Last byte.** v2 last byte is a boundary in nearly all examples (exceptions: Python .67, C++ .67,
   Korean .33). [INF] Possibly excerpts trimmed to chunk ends; this is a display choice, not evidence
   about the model.
4. **p threshold.** At stage 0, every boundary has p >= 0.5. Outside the anomaly in item 6, non-boundaries
   have p < 0.5, except 50 cases that all display exactly .500 (rounding ties; 64 boundaries also display .500).
   So the threshold is 0.5 and the tie direction is undeterminable from this data.
5. **Confidence.** Per-source mean p|boundary is .806-.966 (Persian .806, Thai .822, Python .897; most
   above .9), and mean p|non-boundary is .010-.253 (Korean .010, Persian .253, Japanese .168; English
   .930 and .111). Mean p over all stage-0 bytes is .19-.53. Stage 1 is less confident.
   **There is no v1 comparison in this data**: `e.v1` holds boundaries only, with no p. The only v1 reference
   I have is issue #17's remark, which describes a transient ("drops to about 0.53, then goes back up"), and
   the paper says the router approaches 0 and 1. So "v2 is more confident than v1" is not established.
   Candidates if it is true: no STE (brwa's remark), a different head, or a loss on confidence.
6. **Unexplained anomaly; do not over-read.** Lead bytes of 2-byte UTF-8 chars with p >= .5 are
   non-boundaries in exactly Greek (0xCE: 259), Russian (0xD0: 311), Persian (0xD8: 30, 0xD9: 146,
   0xDA: 1, 0xDB: 1). In contrast, boundaries with p >= .5 on lead bytes occur for 0xC3-0xC6 (English,
   Spanish, Vietnamese: 28). Chinese, Japanese, Hindi, Korean, Vietnamese have boundaries on lead
   bytes of 3-byte chars. Stage-1's p length equals the boundary count, not the p >= .5 count, so
   the boundary array is not derived from p alone in these sources. 0xD1 and 0xCF show none, but that
   is vacuous: p never reaches .5 on them (max .366 and .408). The p of .87 at Russian byte 0 is itself an
   instance. I have no explanation: possibly a data-processing artifact, possibly a real rule. It is not a
   general "no boundary inside a character" mask, since 3-byte lead bytes do fire in other scripts. All three
   sources are in the 3-decimal export, but so are others (Vietnamese) without the effect.
7. **Stage ratios** (bytes/chunk; chunk/chunk; bytes/inner), pooled over each source's examples, v2 vs v1:

   | Source | v2 r0 | v2 r1 | v2 total | v1 r0 | v1 r1 |
   |---|---|---|---|---|---|
   | English | 3.54 | 1.98 | 7.00 | 3.93 | 1.89 |
   | Spanish | 4.11 | 2.15 | 8.82 | 3.65 | 1.91 |
   | Chinese | 2.32 | 1.62 | 3.76 | 1.85 | 1.78 |
   | Japanese | 2.11 | 1.87 | 3.93 | 2.19 | 1.77 |
   | Korean | 3.18 | 1.76 | 5.60 | 1.93 | 1.79 |
   | Hindi | 5.60 | 2.23 | 12.52 | 3.53 | 2.06 |
   | Russian | 5.14 | 2.43 | 12.51 | 3.78 | 2.20 |
   | Greek | 5.16 | 2.80 | 14.47 | 3.69 | 2.29 |
   | Python | 3.50 | 2.53 | 8.86 | 3.50 | 2.16 |
   | C++ | 3.42 | 2.09 | 7.15 | 3.50 | 2.02 |
   | Go | 3.01 | 1.65 | 4.95 | 3.20 | 1.99 |
   | Aggregate, all 96 examples | 3.56 | 2.10 | 7.48 | | |

   Aggregate 7.48 is consistent with the blog's stated "~7.6x" (a corpus average); my aggregate is
   weighted to these curated samples.

### 2.4 Inferred dimensions of the 3.67B model

[INF] Arithmetic from [BLOG1] Fig 8 params (stage 0: .22B; stage 1: .32B; main: 3.13B), with the
Mamba 6D^2 rule:

- Stage 0 at D=2048: 8 x 6 x 2048^2 = 201M, plus router (8.4M), residual (4.2M), embed and head (1M) = about 215M.
- Stage 1 at D=2048, with 8 Mamba and 2 Transformer blocks of FFN 5504: about 320M.
- Main at D=2048 with FFN 11008 and 4 kv heads: about 78M per layer, x 40 = 3.13B. Blog's SmolLM3 main,
  2.81B / 36 layers, gives the same 78M per layer.

So d_model [2048, 2048, 2048] fits all three figures. [3P] vaibhav-iint's `configs/hnet_3p7b_smollm3.yaml`
reaches the same guess. This is a fit, not a statement: other width mixes may fit as well. Flat widths
are allowed by [PAPER] and used in `2stage_L`'s outer stages; no `pad_dimension` would exist between them.

Ladder outer stages [INF]: the embed and head are about 2 x 128000 x D params. That gives 164M at L08
and about 520M at L28, which matches table total minus backbone. "FLOP- and parameter-matched" then
means outer stages that large. The blog does not state layer counts or widths.

### 2.5 V2 semantics: what I can and cannot conclude

[DATA] Firing-position overlap: fraction of v2 firings t where t+d is a v1 firing.

| Source | d=-1 | d=0 | d=+1 |
|---|---|---|---|
| English | .211 | .636 | .295 |
| Spanish | .216 | .650 | .229 |
| Chinese | .330 | .887 | .543 |
| Hindi | .503 | .582 | .202 |
| Python | .363 | .609 | .481 |
| Java | .226 | .647 | .335 |
| C++ | .359 | .574 | .473 |
| Go | .340 | .679 | .402 |

v2 is **not** v1 shifted by one byte. d=0 is the largest offset for most sources, with three cautions.
It is not universal (Korean d=+1 .621 vs d=0 .617; Thai .433 vs .410). The metric is one-directional (the
fraction of v1 firings hitting v2 at d=0 is lower: Hindi .367, Korean .376, Thai .383, Russian .489). And
there is no base-rate correction: v1 fires on about half of Chinese and Korean bytes, so Chinese .887
is less impressive than it looks and its d=+1 .543 is about chance. What differs in the marginal:

| Measure | v2 | v1 |
|---|---|---|
| English: fired on a space | .580 | .528 |
| English: fired on the byte right after a space | .021 | .117 |
| English: fired on the byte right before a space | .176 | .149 |
| Python: fired on a space | .43 | .174 |

And for multi-byte scripts, the fraction of firings on the first and last byte of a UTF-8 char:

| Script | v2 first | v2 last | v1 first | v1 last |
|---|---|---|---|---|
| Chinese | .095 | .783 | .319 | .585 |
| Japanese | .231 | .695 | .276 | .631 |
| Korean | .412 | .900 | .533 | .432 |
| Hindi | .474 | .986 | .246 | .519 |
| Thai | .160 | .977 | .265 | .433 |
| Russian | .461 | 1.000 | .489 | .806 |
| Greek | .468 | 1.000 | .458 | .846 |
| Persian | .282 | 1.000 | .453 | .819 |

(First and last overlap because ASCII is one byte.) Under end-labelling, a firing cleanly respects a
char only if it is on the last byte.

**The Russian, Greek, and Persian 1.000 values are confounded by the anomaly in section 2.3 item 6.** If v2
firings are recomputed as p >= .5, they become Russian .779 (v1 .806), Greek .922, Persian .901. On firings at
multi-byte chars only, Russian is .656 vs v1 .725, which is worse than v1. So the shift to char ends is clean
for Hindi, Thai, Korean, and Chinese, weak for Japanese, and unsettled for those three.

**Mechanical point [INF]**: under v1's code, firing at t selects h_t, and z reaches the decoder at t.
Encoder input region for that vector is (t_prev, t], and the decoder-predicted region is (t, t_next].
This means v1's firing byte is *already* the end of an encoder region in index terms. Relabelling
alone changes no tensor operation, so v2's "end" labelling **need not** imply any index change. It does not
exclude one either: the viewer data does not record which vector v2 selects or when its output is consumed.
The router's information access doesn't separate them: a pairwise router and a unary head both see only
bytes up to t. A plausible reading of the substance:

- v1's pairwise form compares encoder states at t-1 and t under learned projections. [INF] This may bias it
  toward firing once a change has happened, which is one sense of "only after it sees the start of the next
  chunk". It is not forced: v1 already fires on spaces 52.8% of the time. [3P] main-horse
  (2025, before the blog) framed this exact problem: on `Maryhadalittlelamb`, the 1-stage model picked
  the 'hard' strategy, "Force the decoder to predict the first character of each next word without the
  main network's help" (`[M][aryh][ada][l][ittle]`), rather than "break chunks on the last character of
  each word" (`[M][ary][had][a][little]`). He called it "objectively a bad thing".
- A decoder predicting the first byte of the next word wants the main network's output *before* that
  byte is seen. So firing on the last byte of a word gives main-network context at exactly the hardest
  prediction. [INF] This matches the blog's "negatively impact ... next-token (byte) prediction". For English,
  v2 mainly removes firing right after a space (.117 to .021); firing on a word's last letter barely moves.

The blog does not say how this is achieved. The evidence is compatible with a new router head, with a
new learning signal that moves v1's router to fire earlier, or both.

**Excluded by author** on v1 semantics: Hwang on issue #12: "we actually have experimented with
selecting the previous token at each boundary (i.e., a one-step look-ahead), but it performs much
worse." and "the information embedded in the vector at `_` can be viewed as a mixture `new_` and
`pro`". That is select h_{t-1} with a decision depending on h_t. It differs from an end-of-chunk router
with S1 alignment. But its selected vector and output timing are the same as S2's (section 4), so this is
direct evidence against S2 too, not only against S3. I read the issue before the review and did not recheck it.

---

## 3. Reported results and reproduction checks

### 3.1 V1 [PAPER]

BPB and downstream, Table 2 (Large: FLOP-matched to 760M; XL: to 1.3B). Average is over seven tasks.

| Model | GFLOPs/byte | F-Edu BPB | Average acc |
|---|---|---|---|
| Transformer L | 0.42 | 0.756 | 53.3 |
| LlamaByte L | 0.42 | 0.859 | 44.1 |
| MambaByte L | 0.42 | 0.845 | 44.3 |
| SpaceByte L | 0.41 | 0.791 | 49.4 |
| SpaceByte++ L | 0.42 | 0.760 | 53.6 |
| H-Net pool L | 0.42 | 0.780 | 51.6 |
| H-Net space L | 0.42 | 0.755 | 53.4 |
| H-Net 1-stage L | 0.43 | 0.755 | 53.6 |
| H-Net 2-stage L | 0.43 | 0.743 | 55.5 |
| Transformer XL | 0.69 | 0.730 | 55.5 |
| SpaceByte++ XL | 0.72 | 0.733 | 56.1 |
| H-Net space XL | 0.70 | 0.726 | 57.1 |
| H-Net 1-stage XL | 0.72 | 0.728 | 56.2 |
| H-Net 2-stage XL | 0.69 | 0.715 | 58.2 |

- Crossovers vs XL Transformer: space 200B bytes, 1-stage 100B, 2-stage 30B.
- Chinese (Table 4): BPB Transformer .7404, space .7478, 2-stage .7032. XW-zh acc .599, .629, .663. BPIC 3.62, 3.38, 5.81.
  Main T15, T19, T30.
- Code: BPB .3376, .3163, .3161; BPIC 3.58, 7.97, 7.23; main T13, T40, T28.
- DNA HG38: Transformer T9 29M 2.769 ppl, Mamba-2 M10 33M 2.757, H-Net M3T1+T15+M4 64M 2.705, H-Net
  M3T1+M15+M4 66M 2.697. About 3.6x data efficiency.
- Distillation from Llama 3.2 3B (189B bytes): average .617 vs teacher .647; MMLU .519 vs .561.
- FLOPs [PAPER] Appendix B: backward = 2 x forward. Formulas per component are in the appendix
  (`refs/paper_clean.txt`). [3P] vaibhav-iint: Table 2 is reproduced only by Appendix B taken literally
  (forward only, non-causal attention, embedding counted); the blog's Fig 8 needs causal-halved attention.

### 3.2 V2 [BLOG1], [BLOG2]

**Ladder and data.** 70/20/5/5 English/code/math/multilingual by bytes (tokens 64.7/23.7/6.1/5.5).
In-corpus BPE vocab 128k: 4.57 bytes/token (Llama-3 4.45). Rung rules: D multiple of 128 with D/L about
75; heads=L; head dim 128; SwiGLU FFN about 3.6D rounded to 128.

| Rung | Total | Backbone | D | FFN |
|---|---|---|---|---|
| L08 | 221M | 56.4M | 640 | 2304 |
| L12 | 399M | 169M | 896 | 3200 |
| L16 | 673M | 378M | 1152 | 4096 |
| L20 | 1.22B | 822M | 1536 | 5504 |
| L24 | 1.81B | 1.35B | 1792 | 6400 |
| L28 | 2.62B | 2.10B | 2048 | 7424 |

**Multipliers vs BPE** (1-stage, matched inner): val BPB 1.28x (22% less compute), Paloma 1.83x, OLMES 2.06x.
Code in-mix 1.49x (Markdown) to 2.40x (Go), median 2.04x over 15 languages. Out-of-domain 10 languages
median 3.10x, from 2.19x (Haskell) to 5.37x (Prolog). Fig 6 compression relative to BPE: sql 1.40, go
1.26, typescript 1.21; chinese 0.43, arabic 0.64, russian 0.65. "setting them equal to a BPE model is
suboptimal".

**Compute-to-loss and loss-to-loss, vs H-Net** [BLOG2]:

| Model | compute-to-val | val-to-OLMES | compute-to-OLMES |
|---|---|---|---|
| BLT-like | 1.40 | 1.32 | 1.84 |
| BPE | 1.28 | 1.61 | 2.06 |
| BPE-NP | 1.89 | 2.02 | 3.82 |
| Byte | 9.19 | 1.05 | 9.60 |

Other: BPE-NP vs Byte 4.86x compute, 6.03x compression; BPE vs BPE-NP 1.48x, 7.18x vs Byte. Loss-to-loss:
BPE-NP vs Byte 1.93x, BPE vs BPE-NP 1.26x, BPE vs Byte 1.54x, H-Net vs BPE 1.61x.

**Table 2 of BLOG2 val BPB (entropy proxy / H-Net proxy / H-Net):**

| FLOPs (proxy FLOPs) | Entropy | H-Net proxy | H-Net |
|---|---|---|---|
| 1e19 (1e18.5) | 0.8160 | 0.8139 | 0.8001 |
| 1e19.5 (1e19) | 0.7623 | 0.7504 | 0.7488 |
| 1e20 (1e19.5) | 0.7138 | 0.7057 | 0.7027 |

BLT-like rule: chunk when the proxy's "conditional predicted distribution of the next byte has an
entropy exceeding a fixed threshold", tuned to 4.57. Proxy FLOPs are uncounted. Off-frontier runs lie on
curves within about 1% RMSE.

**2-stage vs SmolLM3** [BLOG1]: stage-1 mix bytes 76.5/10.9/10.3/2.2 (tokens 73.2/12.1/12.0/2.7).
Params 3.67B vs 3.08B.

| Stage | Params | GFLOPs/byte | Share |
|---|---|---|---|
| Stage 0 | .22B | 1.37 | 31% |
| Stage 1 | .32B | .52 | 12% |
| Main | 3.13B | 2.55 | 57% |
| H-Net total | | 4.44 | |
| SmolLM3 emb + LM head | .26B | .35 | |
| SmolLM3 main, 36 layers | 2.81B | 4.00 | |
| SmolLM3 total | | 4.36 | |

- Compute match within 2% FLOPs/byte. Trained model ~7.6x compression; Fig 9 abstract: 8.4 bytes/chunk, 208
  chunks at step 71,856, 671.0B bytes.
- Reaches SmolLM3's final six-task average after about 1T vs about 11T tokens. Per-checkpoint data for
  Fig 7 are in `blog_raw/assets/smollm3-figure*.js.txt`, e.g. .005898T avg 39.2; about .3T avg about 59.
  [3P] already extracted to `vaibhav-iint/hnet/configs/reference/blog1_fig7_*.csv`.

**DNA**: 6x target; val 5.95x, gtdb_valid_small 5.83x, gtdb_test 7.06x. 8192-nucleotide segments.
H2BC17 window: "86 chunks in 680 letters", 7.9 letters each.

**Behavioural checks** (cheap, no large run needed):

- Multi-byte chars not split by stage 1 (Chinese clean). [3P, secondhand] vaibhav-iint describes a video by
  Albert Gu: split characters 2, 7, 11, 2, 2, 2, 2, 2, 0 at 56, 62, 68, 75, 127, 218, 343, 459, 500B training
  bytes. I did not see the video.
- `wondered` -> `wonder` `ed`, `trackers` -> `track` `ers`, `nearby` -> `near` `by`.
- Firing on the byte following a space about 2%, not 12% (English).
- p distribution bimodal: mean p|b about .9 or more for most sources (Persian .806, Thai .822), mean p|!b
  about .1 (Persian .253).
- In-context behaviour: repeated new words merge over a passage; large chunks on repeated formats;
  motifs (`LURD`, `WHYV`, `FYB`, `2526`, `3987`, `3526`).

**Not given anywhere**: ladder seq length, batch sizes, LR values, warmup and decay fractions, outer
stage layer counts. So the ladder is not reproducible from the post.

### 3.3 Independent small-scale evidence: treat as a warning

- [3P] main-horse, 2025-09, thousands of v1 runs under HEBO sweeps at 1e16-1e18 FLOPs on FineWeb-10BT:
  "none of the H-Net (S>0) runs ever achieve more compute efficiency than L2". Sample:

  | FLOPs | BPE BPB | Byte H-Net BPB |
  |---|---|---|
  | 3e16 | 1.42522 | 1.43770 |
  | 1e17 | 1.30214 | 1.29588 |
  | 3e17 | 1.20598 | 1.21250 |
  | 1e18 | 1.11295 | 1.12724 |

  Paper explanations he offers: identical bytes-per-batch gives BPE a suboptimal (low) batch; paper's BPE
  LR likely 2x to 10x too low; dynamic-seqlen FLOP uncertainty. His hedges: H-Nets may still be better in
  the overtrained regime, or his experiments may be invalid. **This predates and tests v1, not v2.**
- [3P] KidIkaros README extends this to "the blog's 1.28x multiplier rests on a batch-size (and possibly LR)
  confound". The blog says BPE batch and LR were tuned and then "directly transferred" to H-Net. Nothing I
  read establishes this confound for the blog's ladder. Treat it as an unverified claim. Its own measured
  18.6M-param H-Net result: BPB 1.4900 -> 1.4173 for 1.92e16 -> 3.01e16 FLOPs.
- [3P] vaibhav-iint at 1e16-1e17 with end-of-chunk MLP router vs paper router:
  - End router: 72% of stage-1 starts follow whitespace (paper router 13%; blog-derived 92%), 67% of stage-0
    decisions confident. Yet "the main network's help only rises from 0.04 to 0.06 bpb, and bpb improves by just
    0.01. Better chunks alone don't unlock the hierarchy here."
  - Main-network gradient norm falls to 1-3% of stage 0's by step 20 in every variant.
  - Their reading: "Their chunker was still unstable at 56-75B bytes." They saw 0.5-2.1B bytes.
  - [INF] A small-budget gate may fail for both v1 and v2 for reasons unrelated to routing. Boundary quality is
    a separate, cheaper verifier than BPB.

---

## 4. Variant matrix for v2 underspecifications

IDs below are mine. Ordering is my rough prior [INF], not evidence of what Cartesia did.

### R: router function

- **R0**: v1 pairwise cosine on (q h_{t-1}, k h_t). Control.
- **R1**: unary end-of-chunk classifier: `p_t = sigmoid(MLP(h_t))` or linear. Against: paper's ablation in v1.
  For: fits free p at byte 0, a sharper p, and direct end-of-chunk semantics.
- **R2**: cosine between h_t and a *learned prediction of the next state*: `cos(f(h_t), g(h_t))`; a
  self-comparison requiring no future byte. Keeps "similarity-based" inductive bias. [3P] also proposed
  by vaibhav-iint.
- **R3**: pairwise with BOS handling: R0 where first compare is against BOS (explains unforced byte 0).
- **R4**: AR-informed: end-of-chunk derived from next-byte entropy or logit features of the decoder or a
  small head. [INF] speculative; related to BLOG2's BLT-like rule but learned.
- Threshold: p > 0.5 (all); check tie convention.

### S: boundary semantics and alignment

- **S1**: same indices as v1 (fire at t, select h_t, `cumsum(b) - 1`, available at t). "End" is only the
  meaning of the firing. [INF] my leading interpretation; it is causal, and needs no code change beyond R
  provided the first position fires (otherwise the gather index is -1; see F).
- **S2**: strictly delayed: fire at t, select h_t, chunk output available from t+1 (index `cumsum(b[:t]) - 1`,
  which is -1 at position 0 even when the first position fires, so S2 always needs a start vector).
  [INF] loses the main network's help at exactly the first byte of the next chunk, so it probably loses to
  S1. Hwang's "much worse" for S3 is evidence for that. [3P] vaibhav's SPEC says "Dechunking must shift by one chunk", then "only sees chunks that ended at or
  before t", which reads as S1's rule.
- **S3**: negative control per Hwang: decision at t, select h_{t-1}, output usable from t. Same selected vector
  and timing as S2 firing at t-1; S3's router merely sees one more byte.
- **S4**: pooled chunk vector: end-selected plus mean or attention over the chunk. [PAPER] E.1 says this
  was on-par under v1.

### F: first chunk before any boundary

- **F1**: BOS always fires (the mask forces it) and viewer strips it. Same as v1 with BOS under S1.
- **F2**: no forced first boundary; a learned start vector (or zeros) stands in for `zbar_{-1}` until the
  first firing. Needs an index of -1 handled. [3P] lucidrains has a learned start key, for a related purpose.
- Trailing bytes after the last firing are simply not consumed by the main network ("unfinished"); no
  variant needed in forward, but relevant to packed-document ends.

### E: dechunk

- **E0**: EMA over chunks, kept as in v1 (paper: "essential"). [INF] default.
- **E1**: repeat with no EMA. Blog viewer doesn't discriminate. Paper's ablation predicts failure in v1.
- **E2**: scale inner vector before the EMA in another way. [3P] lucidrains on 2026-10-29 moved the p factor from the
  main network's *input* to its *output*, just before the EMA ("gate inner network output instead"; gates = 1 - p).
  [INF] The new placement is what [CODE] does via b=p; the old one was his departure from it. Not a v2 statement.

### T: confidence path

- **T0**: STE as v1. **T1**: no STE, direct `c * z` (brwa says raises confidence; [DATA] v2 is confident).
  **T2**: none. Paper ablation says worse in v1. **T3**: a confidence penalty or margin loss.

### A: auxiliary ratio

- Coefficient: **A0** .03 (v1), **A1** .1, **A2** .3, **A3** 1.0. "strong" is unquantified. [3P] main-horse: raising
  it hurt runs that wanted to spike: "runs with spiking compression would outperform the ones without".
- Form: **Af0** eq 10; **Af1** two-sided penalty on (G - 1/N)^2 with a gradient on all p. [INF] eq 10 applies no
  push when F is on target.
- Scope: **As0** batch; **As1** per-sequence; **As2** per-document in packed mode; **As3** global across devices. Code
  docstring flags this.
- Targets: 1-stage 4.57 ladder; 2-stage (4, 2). Viewer: 3.56 and 2.10 realized in samples.

### L: optimizer

- **L0**: eq 11 LR modulation kept. **L1**: only the batch term (D-term removed, muP-style, per main-horse). **L2**: none
  (uniform LR, 2-stage AdamW "without additional tuning" reads as this, but the statement does not exclude
  modulation).
- Muon: blog says all ladder runs. Which params get Muon vs Adam isn't stated. [3P] main-horse: routing and
  residual weights Muon, `pad_dimension` Adam.

### G: gradient flow

- **G0**: residual zero-init as v1. **G1**: residual stop-gradient or gated. **G2**: auxiliary losses at inner stages.
  [3P] vaibhav-iint observed residual-path dominance; nothing in the blog addresses it.
  Listed because "learning mechanisms" is plural and unnamed.

### Suggested first panel [INF]

R0 S1 F1 E0 T0 A0 (control); R1 S1 F1; R2 S1 F1; R1 S1 F2; R1 S1 F1 T1; R2 S1 F1 T1; R1 S2 F2 (alignment test);
R0 S3 F1 (negative control). Then A1/A3 on the winner. Verifiers before BPB: firing rates in section 3.2's
behavioural checks. Compare at matched FLOPs and account for dynamic stage lengths.

---

## 5. Is there public v2 code? Search evidence

**Conclusion: none found.** The claim is bounded: private repos can't be excluded, and third-party guesses exist.

| Checked | Result | Date evidence |
|---|---|---|
| github.com/goombalab/hnet, all refs (`git ls-remote`, 2026-11-04) | main 3673fe1; `brwa/visualize` d55081c; `train-utils` 3ae01de. No tags | `pushed_at` 2025-11-20, 11 months before the blog (2026-10-28). `updated_at` 2026-11-04 is stars and metadata |
| Commits on main | d33a56d 2025-07-11; 9ba5b1f 2025-07-12; cd51d82 2025-07-31; ce712c4 2025-08-29; merge 3673fe1 2025-09-30 | All v1 |
| `brwa/visualize` | Adds only `hnet/utils/boundaries.py`, `inspect_boundaries.py`; v1 routing | 2025-11-20 |
| goombalab PRs | #30 dvattk 2026-10-30 (third-party training config, open, no router); #24-26 closed, third party; #13 main-horse | None v2 |
| github.com/cartesia-ai repos | 100+ listed; no name match on hnet/h-net/byte/chunk/hier. Pushed since 2026-10-01: SDKs, `line`, `skills`, `cookbook`, etc. | Megatron-LM fork has no hnet files; its branch listing was truncated at 30 |
| goombalab org | `fla` has only "chunk" kernels; `raven` none; goombalab.github.io only 2025-07-11 posts | |
| Blog links | Only cartesia social links; code links are allenai/olmes, openai/tiktoken | Prose: "plan to release" |
| HF cartesia-ai | 6 `hnet_*` models, all created 2025-07-11 | Re-queried 2026-11-04 |
| huggingface/transformers PR #50167 (2026-10-30, open) | Ports `hnet_1stage_L`, `hnet_2stage_XL` original checkpoints; router is cosine with first p=1 and `> 0.5` | Post-blog, but v1 |
| `gh search code 'LH-Net'`, `from-tokens-to-bytes` | Digests and summaries only | |
| lucidrains/h-net-dynamic-chunking | 82d61a5a 2026-10-29 "gate inner network output instead"; v0.6.0 | v1-derived, with a `start_key_token` improvisation. Not v2 |
| vaibhav-iint/hnet | Created 2026-10-28; explicit `causal_end_of_chunk (ours)` router; "three end-router guesses" | Third-party guess, explicitly so |
| KidIkaros/hnet-kaggle | 2026-10-30; 1-stage small scale | Not v2 |
| main-horse/hnet-impl | Last substantive commit 2025-09-03; MIT license added 2026-10-13 | v1 |
| avikds/h-net-from-scratch..., ahkharsha/cs-hnet-artifacts | Post-blog; found, **not read** | Unknown, small |
| Blog-author X posts | x.com returned 403; not read | Unknown |

URLs:

- https://github.com/goombalab/hnet
- https://github.com/cartesia-ai
- https://huggingface.co/cartesia-ai
- https://github.com/huggingface/transformers/pull/50167
- https://github.com/lucidrains/h-net-dynamic-chunking
- https://github.com/vaibhav-iint/hnet
- https://github.com/KidIkaros/hnet-kaggle
- https://github.com/main-horse/hnet-impl
- https://main-horse.github.io/hnet/

---

## 6. Known issues and gotchas

The blog says nothing about batching, compile, dynamic shapes, or numerics. All items below are from v1 sources.

**Numerics**

- `dt = log(1/(1-p))` in bf16, `x = h/dt`, clamp p to [1e-4, 1-1e-4]. Selected p >= .5 always, and the forced first
  has p=1 before the clamp.
  [CODE] Forward clamps in float, then casts dt and b. bf16 rounds .9999 to 1.0, so b can be exactly 1 while dt is
  finite. `step` clamps in the hidden dtype.
- Mixed precision: residuals in fp32. [3P] main-horse trains with bf16 amp and fp32 weights; vaibhav-iint lists an "fp32 router" among ideas worth keeping.
- Cosine: `F.normalize` default eps; p is clamped to [0, 1].
- [3P] stochastic rounding was tried and failed for memory efficiency.

**Dynamic shapes, batching, memory**

- Inner lengths vary per batch; [PAPER]: "unlucky batches of sequences that are too long and overflow the device
  memory", "up to 2x slower". [3P] main-horse's "hockey-stick": selection falls, then spikes above its starting level, then settles within
  ~500 steps. So inner lengths swing both ways: the spike phase is the memory risk. vaibhav-iint saw the opposite
  extreme, up to 104 bytes/chunk at step 20 with the paper router.
- Packed mode: `cu_seqlens`, `seq_idx`; a packed batch needs the forced boundary at each document start. Packed vs
  masked equivalence is worth a test.
- `next_max_seqlen`: inner attention window and RoPE lengths follow dynamic sizes.
- `seq_idx` resets the EMA at document boundaries. Without it, chunks leak across documents.
- [3P] main-horse sorted documents by byte length for stable FLOPs, with a token limit per batch and BOS per
  document, and scheduled LR by FLOPs consumed, not by steps.
- Loss-scale: [3P] main-horse: ratio loss "far below 1 (lower bound N/(2(N-1)))" means "your network is trying very hard
  to shut down the main network"; far above 1 means the opposite; spikes do not on their own signal failure.
  [INF] That bound holds for N >= 3 (.75, .667, .6 at N=3, 4, 6). At N=2, the blog's stage-1 target, the formula gives
  1.0 but the true minimum under p_b >= .5, p_nb <= .5 is .875 at F about .25, G about .625, which is not a shutdown.
- FLOPs: runtime FLOPs depend on routing. Static estimates need realized BPIC, and paper's Table 2 FLOPs are at
  eval time.

**torch.compile**

[3P] main-horse's post: Mamba2's `mamba_split_conv1d_scan_combined` needed a patched fork (non-contiguous custom ops,
`best_config` missing at dynamo trace, `pre_hook` unsupported, `reset_to_zero` workaround, inductor math import).
All `Block.forward`s share a code object, so dynamo sees one super-dynamic function; S=2 fails with recompile limits
unless the forward is copied per block variant. NJTs double eager CPU overhead. Fused q/k/res prevents overlapping
the blocking D2H of `cu_inner`. [3P] vaibhav-iint wraps fused kernels in `torch.compiler.disable`.

**Generation and eval**

- Issue #8: illegal CUDA access at dechunk step (env-specific, closed).
- Issue #9: repeated bytes aren't compressed by 1-stage; 2-stage solves it. Hwang: boundaries come when grouping frequent inputs or on unexpected input.
- Issue #15: lm-eval misaligns if BOS is added to the continuation. Official snippet (brwa): `add_bos` on context only, log probs from context_len-1.
- Issue #10: flash-attention compatibility with PyTorch 2.4+. Not read in detail.
- Issue #18: H-Net (space) = no router, no EMA; `spacelike` from SpaceByte; norm placement and residual projection matched.
- Issue #3: no official training code; PR13 README cites α=.03, fp32 residuals, autocast vs bf16; ratio loss hovers around 1.
- A merge named `mha-window-fix` (2025-09-30) touches the SWA code; v1 attention details differ across early commits.
- Deps: mamba_ssm@a6a1dae, flash_attn==2.8.0.post2, triton>=3.2, torch>=2.5.1. README recommends the latest mamba.
- [PAPER] says SWA 1024; configs say `window_size` 1023. [INF] presumably 1023 previous positions plus self.

**Scale-dependent learning**

[3P] main-horse: "What ratio loss wants & what the main network wants are different... The latter wins over the former
after many steps & compute." [BLOG1] says chunking keeps changing during training ("a lot of these biologically adherent
behaviors aren't learned until late into training", DNA). So short gates can measure an unsettled tokenizer.

---

## 7. What I did and did not read

- Read fully: BLOG1 and BLOG2 prose, including asides and footnotes (extracted from HTML). Interactive figures via their JS data, as text.
- Paper: abstract through conclusion, all appendices, and all tables as extracted text. **Not read**: the reference
  list. **Figure images were not inspected**; I relied on captions and surrounding text.
- Code read: `dc.py`, `hnet.py`, `mixer_seq.py`, `isotropic.py`, `block.py`, `generate.py`, `utils/train.py`, configs. `mha.py` and
  `rotary.py` by outline only. `ssd_combined.py`: fwd orchestration and scale lines only.
- Third-party: main-horse's eng-1gpu, intuitions, and scaling-laws posts in the main; param-s1 partly (LR modulation,
  routing, P grads, residual); param-s0 and inference post not read. vaibhav-iint: SPEC and worklog excerpts. Its router code was not read.
- Not reached: X threads (403), the author video (secondhand only).
- The notes were red-teamed by an independent reviewer against code, paper, blog, and viewer data, and corrected.
  That review did not cover the GitHub issues, the transformers PR, or the vaibhav, lucidrains, and KidIkaros repos.
- Nothing was executed from any download. Scripts: `scripts/`. Paper text: `refs/paper_clean.txt`.

---

## 8. Re-read for per-token results, 2026-11-06

Sources: both posts re-read in full; `smollm3-figure` and `train-dynamics-figure` modules decoded; main-horse's
pages; a red-team pass recomputed these, and its corrections are applied here. Our matched runs and the queued
step-count arms are in `NOTES.md`.

**The per-token result (Fig 7), from the figure's data.** Columns: tokens, HellaSwag, ARC, PIQA, WinoGrande,
CommonsenseQA, MMLU, average, phase. H-Net's phase 1 (cooldown) starts at .855T; SmolLM3's phases change at 8.02T
and 10.0T.

| Tokens | H-Net avg | SmolLM3 avg |
|---|---|---|
| .094T | 55.7 | 53.9 |
| .47T | 59.9 | 57.8 |
| .94-1.0T | 63.1-63.8 (cooling) | 59.0-60.0 |
| 11.04T | | 63.8 (cooled) |

The vertical gap is about 2 points at .1T and about 4 near 1T (2.2-3.3 before H-Net cools). ">10x" is a horizontal
reading across a plateau: 62 is reached at .77T vs 8.3T, and 60-61 gives only 3.6-5.3x.

**Val BPB.** 1.28x compute is about .011 BPB at their rungs (Table 2, about .05 per half decade). At our slope
(about .105 per half decade) it would be about .022. The large multipliers are on downstream evals.

**Scale.** Same FLOP convention as ours (head about 6 FLOPs per param per token). Fig 7's first checkpoint (.0059T,
about 26B bytes, 4.44 GFLOPs/byte) is about 450x our 2000-step run's 2.5e17 FLOPs; 1T is about 75,000x. The ladder
starts near 1e18. Fig 8: outer stages 43% of FLOPs, stage 0 alone eight Mamba-2 layers (ours: four layers in all).

**Chunker over training (Fig 9).** One text, 9.34M bytes per step, frames carry no p or batch rate; that it is the
Fig 7 run is unproven. Toggles index code points (decode with `Array.from`, not UTF-8 bytes).

| Train bytes | Step | S0 bytes/chunk | S1 | Note |
|---|---|---|---|---|
| 0-.5B | 0-54 | 1.8-2.5 | cuts vanish by step 54 | |
| 1-2B | 110-210 | 4.5-12.7 | no cuts | spaces avoided, after-space .015 at 2B vs base rate .135 |
| 3.5B | 374 | about 70 (minimum 23 chunks at step 343) | no cuts | |
| 5.1B | 546 | 27 | no cuts until step 937 | after-space .53, midword .06: word cuts are back |
| 26B | 2826 | 5.5 | 13 | Jaccard to final .62 (chance about .11) |
| 100B | 10627 | 4.6 | 9 | Jaccard .85 |
| 671B | 71856 | 4.4 | 8.4 | |

The main network gets almost nothing for the first 1000 steps, and word cuts arrive with cuts sparse and the rate
far from its target. Our arms hold about 2.7 bytes per chunk from step 10 on.

**main-horse's table.** Near parity at 3e16-1e18 on tuned v1 (byte H-Net 1.29588 vs BPE 1.30214 at 1e17). His BPB
is on training batches, so absolutes don't compare with our val. The FLOP multiplier isn't stated; his BPE rows imply
his units are about ours. His step ratio H-Net/BPE is 2.0, 8.0, 2.7, 1.3: the 69k-step row is an outlier.

**Ladder matching.** "FLOP- and parameter-matched" cannot hold for blocks evaluated per byte: FLOP-matching a head
allows about 28k x D params, 1/9 of the 2 x 128k x D total. It's loose, or params run at chunk rate. Nothing
published settles this.

**Still unstated:** router mechanism, auxiliary loss, chunk pool, gradient path, batch sizes, sequence length.
