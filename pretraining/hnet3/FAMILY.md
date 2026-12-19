# `hnet3`: Causal HiT-HNet (Rotary Soft-Chunk Pooling + Trie Lexical Readout)

Byte-native hierarchical language model synthesizing:

- **Cartesia "From Tokens to Bytes" I & II (H-Net v2):** end-of-chunk (non-lazy)
  boundaries, unforced byte 0 (`first="start"`), parameter- and FLOP-matched
  scaling, and dual compute-to-loss / loss-to-loss evaluation.
- **HiT (`arXiv:2611.22962`):** differentiable soft-to-hard group pooling
  ($A^\top \mathcal{M}(H)$) causalized to an $O(L)$ complex-rotary linear scan,
  batch-wide compression budget, and projected skip connections.
- **H-Net++ (`arXiv:2508.05628`):** multi-timescale conditioning, annealed
  early routing exploration, and staged multi-stage warmup.

```bash
.venv/bin/python scripts/snapshot_submit.py --name hnet3_g1_lex --priority 1 -- \
  .venv/bin/python -m pretraining.train --family hnet3 --variant g1_lex \
  --name hnet3_g1_lex --step-budget 600 --schedule-steps 2000
```

## Core mechanisms

1. **Causal HiT Soft-Chunk Rotary Pooling (`scan.py`).**
   With continuation gate $g_t = 1 - p_{t-1}$ (resetting at $t = 0$ and after
   `BYTE_EOT`), a fused 2-pass Triton scan computes:
   $$S_t = g_t R(\theta) S_{t-1} + \omega_t W_v h_t, \qquad Z_t = g_t Z_{t-1} + \omega_t, \qquad \tilde{h}_t = \mathrm{RMSNorm}(S_t / (Z_t + \epsilon)) + W_{\text{end}} h_t.$$
   Half of the channels use $\theta = 0$ (DC bag-of-bytes pooling) and half use
   rotary phases $\theta_m \in (0, \pi/4]$ (exact within-chunk byte ordering).
   Every non-boundary position ($b_j = 0$) receives direct, unbiased task
   gradients through $g_{j+1} = 1 - p_j$, removing the STE lock-in ratchet.

2. **Non-lazy `UnaryDeltaRouter` + Deadband Batch Budget.**
   Reads $[h_t, h_t - h_{t-1}]$ through a 2-layer MLP with logit softcap
   $6 \tanh(\ell / 6)$ ($p \in [0.0025, 0.9975]$) to prevent permanent sigmoid
   saturation. Compression loss is batch-wide with a deadband $\delta = 0.015$
   around $\rho = 1/N$: inside $[\rho - \delta, \rho + \delta]$, 100% of the
   router's gradient comes from next-byte prediction.

3. **Boundary-Invariant Lexical Capacity + Trie Readout.**
   Engram-gated multi-scale byte n-grams ($n \in \{2, 3, 4, 5, 6\}$) on input,
   FiLM multiplicative trunk conditioning in every decoder block, and a
   prefix-modulated trunk readout
   $W_{\text{trie}}(\bar{z}_k \odot (1 + \gamma m(x_{t-3:t})))$ on output
   ($<1\text{M}$ FLOPs/byte).

4. **Packed `cu_seqlens` Execution & Enlarged Main Trunk.**
   Selected chunks across the microbatch pack into one flat static-grid tensor
   with `cu_seqlens` (FLA KDA + document-masked FlexAttention + segment-reset
   Dechunk EMA), eliminating `plan_step` double-encoding and cutting padding
   from ~40% to <3%. Reinvesting the `45.5M` FLOPs/byte saved from GPT-2's 50k
   LM head funds a 2.3x--3.4x larger main trunk within the same 64M param and
   <=71M FLOPs/byte budget.

## Contracts

- **Causality:** Strictly causal across every component (Engram n-grams,
  `UnaryDeltaRouter`, Triton rotary scan, packed `cu_seqlens` KDA/FlexAttention,
  segment-reset Dechunk EMA, FiLM decoder, Trie readout). Verified by f32
  future-byte perturbation tests.
- **Batched stateful stepping (`step_batch`):** Exact parity with `forward`
  for autoregressive generation and future VAPO dynamic-chunk RL adapters.
- **Post-training:** Fails closed (`UnsupportedStage`) until the dynamic-chunk
  VAPO adapter is added in Gate 4.

## Results

Measured on the shared 8192-byte FineWeb-Edu protocol (1 seed; full table in
`NOTES.md` under `2026-12-19: hnet3`):

- **`hnet3_g1_hybrid_s2000`** (`63.4M` params, `49.7M` FLOPs/byte, `1.56 s/step`,
  `96.0%` pack utilization): **1.3210 val BPB** at 2,000 steps (**-0.0771 BPB**
  below prior 2,000-step H-Net `1.3981`, within `+0.0139` of GPT-2 control
  `1.3071` while using **20% fewer total FLOPs**: `1.76e17` vs `2.21e17`).
- Emergent non-lazy boundaries without STE: `boundary_on_space_fraction = 0.543`,
  `boundary_after_space_fraction = 0.092`, `p_given_end = 0.944`,
  `p_given_rest = 0.004`, `s0_bytes_per_chunk = 3.42`.
- Downstream `pretraining/task_benchmark.py` (`ctrl_h1743_vs_hnet3_g1_hybrid_s2000.json`):
  0/5-shot average **51.92% / 50.10%** (vs old 2k H-Net 46.51% / 46.77%, GPT-2
  57.56% / 56.17%), and **84.0% 0-shot `basic_addition`** (+23.5 pp over GPT-2's
  60.5% and +63.0 pp over old H-Net's 21.0%).
