# `hnet`: H-Net dynamic chunking around KDA8

Byte-native H-Net (Hwang, Wang, Gu, arXiv 2507.07955) and readings of the
improved model Cartesia describes in "From Tokens to Bytes" (2026-10-28), built
on this repository's mini nanoGPT stack. No public code implements the blog's
model, and the blog gives no equations, so `v2_*` are readings rather than a
reproduction. Sources, evidence and every open choice are in
`docs/hnet_notes_20261104.md`; section 4 defines the variant IDs.

```bash
.venv/bin/python scripts/snapshot_submit.py --name hnet_v2_unary -- \
  .venv/bin/python -m pretraining.train --family hnet --variant v2_unary \
  --name hnet_v2_unary --step-budget 280
```

## Mapping onto this stack

| Upstream | Here |
| --- | --- |
| Mamba-2 byte encoder/decoder | KDA (`k`), with attention (`a`, `t`) in the layouts; upper case adds an MLP |
| Transformer main network `T1m1...` | KDA8 layout `k3T1k3T1`, dim 512, the pretraining base's mixers |
| Packed or masked variable-length batches | Causal right-padded slots on a geometric capacity grid |
| `D0=1024`, `D1=1536` | 256 and 512: half rather than 2/3, because attention heads are 128 wide |

## What a variant decides

`pretraining/hnet/variants.py` registers each configuration by name.

| Field | Values | Reading |
| --- | --- | --- |
| `router` | `pair`, `unary`, `self` | Cosine of adjacent projections (v1); a classifier on the current byte alone; a cosine of two views of the current byte. The last two start firing at about `1/N` |
| `first` | `forced`, `start` | Byte 0 forced to fire, or free to fire like any other byte |
| `alignment` | `same`, `delayed`, `previous` | Which chunk's context a byte's decoder reads. `previous` is the paper's negative control |
| `pool` | `end`, `mean` | Chunk vector: the end byte, or the mean |
| `dechunk` | `ema`, `repeat` | Sharpened EMA plug-back, or repeating the chunk vector |
| `confidence` | `ste`, `direct`, `none` | Boundary confidence on the chunk vector |
| `ratio_form`, `ratio_scope` | `eq10`, `two_sided`; `batch`, `row` | Shape and pooling of the rate loss |
| `lr_mode` | `uniform`, `eq11`, `batch_only` | Per-stage learning-rate scale, normalized so the main network is 1. `v1` uses `eq11`; compare `v2_*` with `v1_uniform` |

`*_local` variants add hashed n-grams and an attention layer in the byte
decoder, which earlier `hbyte` runs measured as useful. Neither is in either
source, so read them as this repository's model rather than as H-Net.

## Contracts

- **Causality.** A byte's prediction reads only chunks that end at or before it.
  GPU tests perturb a later byte and check earlier predictions under every
  reading, up to the KDA rounding bound.
- **Exact plug-back.** The EMA runs by pointer jumping in 6 doublings. It is
  exact whenever the selected boundary probability is at least 1/2.
- **Capacity guard.** A row may use at most `max_chunk_fraction` (0.5) of its
  bytes as chunks. The guard is causal and per row, and `dropped_end_fraction`
  reports what it removed. A nonzero value late in training is a finding.
- **Compute.** Parts compile per static shape. Capacity comes from a geometric
  grid with one `.item()` host sync per stage. Compiling is off the clock, but a
  step that compiled costs the mean timed step, so dynamic shapes buy no free
  training. Exceeding dynamo's recompile limit is an error, not an eager fallback.
  `scripts/profile_hnet.py` and `--time-components` report per-part cost.
- **Numerics.** Compiled equals eager, and padding capacity changes no score, to
  about 1e-6 nats on an f32 model. In bf16 the same changes move a score by about
  0.02 nats and a router's `p` by about 5e-4, which flips boundaries at the
  threshold (3 of 367 in one test). KDA's future influence is about 1e-3 nats in
  f32 and 0.03 in bf16, within the kernel's chunks. `model.float()` gives the f32
  model.
- **Post-training.** None. `families.get_family("hnet").posttrain()` raises
  `UnsupportedStage`, see `docs/families.md`.

## Verifiers

Bits per byte alone cannot tell a good boundary from a lucky one, and the notes
warn that short runs may never beat the BPE control. Each diagnostic
validation also records:

- `boundary_{on_space,after_space,before_space}_fraction`. The blog's samples fire
  on the byte after a space about 2% of the time for v2, against about 12% for v1.
- `boundary_end_rate_mid_character` against `boundary_end_rate`: firing inside a
  multibyte character compared with firing anywhere. The panels are mostly ASCII
  and include no multilingual text, and this reads the byte stage only, so it
  tests less than the blog's per-script claims.
- `boundary_end_rate_after_eot`, `p_given_end`, `p_given_rest`. The blog's v2 has a
  document's first byte usually unforced, with mean p near 0.9 on boundaries and
  0.1 elsewhere.
- `random_minus_router_bpb`: the same weights with data-blind ends at the same rate
  and boundary confidence. A value near zero means the router is not placing
  chunks usefully.
- `global_contribution_bpb`: knock-out of the inner network, an upper bound
  rather than a matched ablation.
- Byte-class and context-length breakdowns, sampled boundaries, and the extra
  domain panels.

## Where a step's time goes

`scripts/profile_hnet.py` on 8192 bytes, 216 rows and microbatch 12, after 60
warmup steps (job 17786, one run, before `v2_unary_k2` existed):

| | `v1` | `v2_unary` |
| --- | --- | --- |
| Gradients, per step | 2078 ms | 2103 ms |
| Optimizer | 40 ms | 49 ms |
| Data | 0.2 ms | 0.2 ms |
| Encoder / main / decoder, per microbatch | 32 / 32 / 32 ms | 34 / 35 / 32 ms |
| Embed + router + merge + readout, per microbatch | 4.5 ms | 4.5 ms |
| Peak memory | 17.0 GiB | 16.9 GiB |

So a 600 s run gets about 280 steps against the token control's 523. Microbatch
24 runs out of memory. Collecting stats cost 50 ms on `v1`, but on `v2_unary` the
10-step medians differ by more than that in the wrong direction (2428 against 2273
ms), so that comparison shows only how noisy they are.

`m1t1_value` on the same settings, with the encoder-free plan that arm had (job
18067): data 0.14 ms, plan 1.2 ms (118 on `m1t1_matched_ceiling`, job 18060), merge
0.64 ms (3.27), optimizer 20 ms, free step about 1660 ms (about 1860), noisy, and part
of that is its lower rate. Microbatch 18 gained nothing at 19.2 GiB; 24 ran out of memory.
The GPU is busy 88% of a step (job 18062), so compiling KDA can gain at most about 12%.
The rest is GEMM about 35%, KDA kernels 28%, flash attention 14%. Compiling costs 44 s
of a 3635 s run. Earlier measurement: the control does about 1.5x more FLOPs per second.

## Not implemented

- Mamba-2 itself: `mamba_ssm` is not installed, and the point here is H-Net's
  hierarchy around this repository's measured mixers.

## Results

See `NOTES.md` under "H-Net family" for runs, including negative results.
