"""Registered variants of `hnet3` (Causal HiT-HNet).

Gate 1: matched-trunk ablations on the exact 12.5M KDA8 trunk (d=512).
Gate 2: FLOP- & param-matched 1-stage champions reinvesting the 45.5M FLOPs/byte
        freed by dropping GPT-2's 50k softmax head into a 2.3x larger main trunk.
Gate 3: 2-stage recursive hierarchy (3.5x2=7.0 B/chunk) with a 3.4x larger trunk.
"""

from __future__ import annotations

from dataclasses import replace

from pretraining.hnet3.model import HNet3Config, MainConfig, StageConfig

ENGRAM_ORDERS = (2, 3, 4, 5, 6)
TRIE_ORDERS = (1, 2, 3, 4)

# Lean, fast Stage 0: d0=256, k1A1 encoder (w=256), A1k1 decoder (w=512) -> ~21M FLOPs/byte
STAGE0_N4 = StageConfig(dim=256, encoder="k1A1", decoder="A1k1", target=4.0, kda_heads=2, encoder_window=256, decoder_window=512)
STAGE0_N45 = replace(STAGE0_N4, target=4.5)
STAGE0_2S = replace(STAGE0_N4, target=3.8)
STAGE1_2S = StageConfig(dim=384, encoder="k1A1", decoder="A1k1", target=2.0, kda_heads=3, encoder_window=256, decoder_window=256)

# Trunks
TRUNK_KDA8_D512 = MainConfig(dim=512, layout="k3T1k3T1", kda_heads=3, mlp_hidden=2070)
TRUNK_KDA12_D640 = MainConfig(dim=640, layout="k3T1k3T1k3T1", kda_heads=5, mlp_hidden=2560)
TRUNK_KDA8_D768 = MainConfig(dim=768, layout="k3T1k3T1", kda_heads=6, mlp_hidden=3072)
TRUNK_KDA12_D768 = MainConfig(dim=768, layout="k3T1k3T1k3T1", kda_heads=6, mlp_hidden=3072)

# Gate 1 base (matched 12.5M trunk, pure causal HiT-HNet without lookup tables)
G1_PURE = HNet3Config(
    stages=(STAGE0_N4,),
    main=TRUNK_KDA8_D512,
    engram_orders=(),
    trie_orders=(),
    film_decoder=True,
    confidence="none",
)

# Gate 1 + boundary-invariant Engram (15.7M) + Trie readout (16.8M) -> ~48M total, ~42M FLOPs/byte
G1_LEX = replace(
    G1_PURE,
    engram_orders=ENGRAM_ORDERS,
    engram_buckets=12_288,
    trie_orders=TRIE_ORDERS,
    trie_buckets=8_192,
)

# Gate 2: FLOP- & param-matched 1-stage champions (<=64M params, <=71M FLOPs/byte vs GPT-2's 64.05M / 71.11M)
G2_KDA12_D640 = HNet3Config(
    stages=(STAGE0_N45,),
    main=TRUNK_KDA12_D640,
    engram_orders=ENGRAM_ORDERS,
    engram_buckets=10_240,  # 13.1M
    trie_orders=TRIE_ORDERS,
    trie_buckets=5_632,  # 14.4M -> total 63.8M params, ~70.8M FLOPs/byte
    film_decoder=True,
    confidence="none",
)

G2_KDA8_D768 = HNet3Config(
    stages=(STAGE0_N45,),
    main=TRUNK_KDA8_D768,
    engram_orders=ENGRAM_ORDERS,
    engram_buckets=10_240,  # 13.1M
    trie_orders=TRIE_ORDERS,
    trie_buckets=5_120,  # 15.7M -> total 63.6M params, ~69.3M FLOPs/byte
    film_decoder=True,
    confidence="none",
)

# Gate 3: 2-stage recursive hierarchy (3.5 x 2.0 = 7.0 B/chunk, 42M main trunk, ~69M FLOPs/byte)
G3_2STAGE_D768 = HNet3Config(
    stages=(STAGE0_2S, STAGE1_2S),
    main=TRUNK_KDA12_D768,
    engram_orders=ENGRAM_ORDERS,
    engram_buckets=8_192,  # 10.5M
    trie_orders=TRIE_ORDERS,
    trie_buckets=4_096,  # 6.3M (d1=384)
    film_decoder=True,
    confidence="none",
    stage1_warmup_frac=0.15,
)

# Chunk-anchored lexical upgrades (ChunkWordMemory into Lift + ChunkPrefixReadout with
# dedicated row-0 next-chunk-start slot, strictly <=64M total params & <=71M FLOPs/byte!)
G1_WORD = replace(
    G1_PURE,
    engram_orders=(2, 3, 4, 5),
    engram_buckets=8_192,  # 8.4M
    trie_orders=(),
    chunk_mem_bits=14,  # 8.4M (16,384 x 512)
    chunk_trie_bits=14,  # 8.4M (16,384 x 512) -> total 41.2M params, 44.4M FLOPs/byte!
)

G2_KDA12_D640_WORD = HNet3Config(
    stages=(STAGE0_N45,),
    main=TRUNK_KDA12_D640,
    engram_orders=(2, 3, 4, 5),
    engram_buckets=6_144,  # 6.3M
    trie_orders=(),
    chunk_mem_bits=14,  # 10.5M (16,384 x 640)
    chunk_trie_bits=14,  # 10.5M (16,384 x 640) -> total 63.6M params, 71.6M FLOPs/byte!
    film_decoder=True,
    confidence="none",
)

G2_KDA8_D768_WORD = HNet3Config(
    stages=(STAGE0_N45,),
    main=TRUNK_KDA8_D768,
    engram_orders=(2, 3, 4, 5),
    engram_buckets=4_096,  # 4.2M
    trie_orders=(),
    chunk_mem_bits=14,  # 12.6M (16,384 x 768)
    chunk_trie_bits=14,  # 12.6M (16,384 x 768) -> total 63.7M params, 69.3M FLOPs/byte!
    film_decoder=True,
    confidence="none",
)

# Hybrid Champion: combines BOTH ChunkWordMemory + ChunkPrefixReadout (Cartesia v2
# non-lazy boundaries + dedicated row-0 word-start readout) AND boundary-invariant
# Engram (2..6) + TriePrefixReadout (1..4) for compositional inside-word & code accuracy,
# strictly <=64M total params and <=71M FLOPs/byte!
G1_HYBRID = HNet3Config(
    stages=(replace(STAGE0_N4, target=3.6),),
    main=TRUNK_KDA8_D512,
    engram_orders=ENGRAM_ORDERS,
    engram_buckets=12_288,  # 15.7M
    trie_orders=TRIE_ORDERS,
    trie_buckets=7_168,  # 14.7M
    chunk_mem_bits=14,  # 8.4M
    chunk_trie_bits=14,  # 8.4M -> total ~63.3M params, ~48M FLOPs/byte!
    film_decoder=True,
    confidence="none",
)

G2_KDA12_D640_HYBRID = HNet3Config(
    stages=(replace(STAGE0_N45, target=4.7),),
    main=TRUNK_KDA12_D640,
    engram_orders=(2, 3, 4, 5),
    engram_buckets=6_144,  # 6.3M
    trie_orders=TRIE_ORDERS,
    trie_buckets=4_096,  # 10.5M
    chunk_mem_bits=13,  # 5.2M
    chunk_trie_bits=13,  # 5.2M -> total ~63.5M params, ~70.4M FLOPs/byte!
    film_decoder=True,
    confidence="none",
)

# v2 Hybrid Champions:
# - Reallocates the 3.54M dead rows in TriePrefixReadout order=1 to an exact 257-row
#   unigram table + larger order 3/4/5 tables (0 dead rows, +1 order of context).
# - Dual-hash ChunkWordMemory (2 x 8192) to cut word-lookup collisions at 0 extra FLOPs.
# - Raises max_chunk_fraction 0.5 -> 0.65 to eliminate the 2.0% val dropped_end_fraction.
# All stay strictly <= 64.05M total params and < 71.1M FLOPs/byte (GPT-2 control budget).
TRIE_V2_ORDERS = (1, 2, 3, 4, 5)
TRIE_V2_BUCKETS = (257, 2_048, 8_192, 9_216, 9_216)  # 28,929 rows x 512 = 14.81M (0 dead rows!)
TRIE_V2_BUCKETS_D12 = (257, 2_048, 6_144, 7_168, 7_168)  # 22,785 rows x 512 = 11.67M

G1_HYBRID_V2 = replace(
    G1_HYBRID,
    stages=(replace(STAGE0_N4, target=3.6),),
    max_chunk_fraction=0.65,
    trie_orders=TRIE_V2_ORDERS,
    trie_order_buckets=TRIE_V2_BUCKETS,
    chunk_mem_bits=13,
    chunk_mem_hashes=2,  # 2 x 8,192 x 512 = 8.4M -> 63.50M total, 48.05M FLOPs/B
)

G1_HYBRID_V2_D12 = replace(
    G1_HYBRID_V2,
    main=MainConfig(dim=512, layout="k3T1k3T1k3T1", kda_heads=3, mlp_hidden=2070),  # +6.24M trunk params
    engram_buckets=10_240,  # 13.11M
    trie_order_buckets=TRIE_V2_BUCKETS_D12,  # 11.67M
    chunk_mem_bits=13,
    chunk_mem_hashes=2,  # 2 x 8,192 x 512 = 8.39M -> 63.97M total, 60.36M FLOPs/B
)

G1_HYBRID_V2_T30 = replace(
    G1_HYBRID_V2,
    stages=(replace(STAGE0_N4, target=3.0),),  # 63.50M total, 53.95M FLOPs/B
)

# v3 Mechanistic / MinMax Variants (EXACT 12.5M d=512 k3T1k3T1 trunk, <=64.05M params, <55M FLOPs/B!):
# 1. Factored low-rank lexical tables: 4x more unique n-grams/words in the exact same param
#    budget + 4x less HBM gather BW (ChunkWordMemory hits 65,536 words > GPT-2's 50k vocab!).
# 2. Training-only Next-Chunk Multi-Byte MTP directly on z_k (0 inference FLOPs): gives the
#    trunk a direct whole-word planning gradient mirroring GPT-2's 50k softmax.
# 3. Prev-chunk transition readout + decoupled EMA gate (fixes word-start blindness & pool/EMA conflict).
# 4. SM120 FA4 varlen attention (eliminates BlockMask/argsort + 64x64 flex tiles on global T layers).
TRIE_V3_ORDERS = (1, 2, 3, 4, 5)
TRIE_V3_BUCKETS = (257, 8_192, 24_576, 32_768, 36_864)  # 102,657 rows x 128 = 13.14M (0 dead rows, order 2 > v1!)

G1_HYBRID_V3_FACTORED = replace(
    G1_HYBRID_V2,
    engram_dim=64,
    engram_buckets=49_152,  # 5 x 49,152 x 64 = 15.73M (4x unique n-grams!)
    trie_orders=TRIE_V3_ORDERS,
    trie_order_buckets=TRIE_V3_BUCKETS,
    trie_dim=128,  # 13.14M (3.5x unique n-grams!)
    chunk_mem_bits=15,
    chunk_mem_hashes=2,
    chunk_mem_dim=128,  # 2 x 32,768 x 128 = 8.39M (65,536 slots > GPT-2 50k vocab!)
    chunk_trie_bits=16,
    chunk_trie_dim=128,  # 65,536 x 128 = 8.39M (4x prefixes!)
)

G1_HYBRID_V3_MTP = replace(
    G1_HYBRID_V3_FACTORED,
    mtp_bytes=4,  # +0.53M train-only params, 0 inference FLOPs!
    mtp_weight=0.25,
)

G1_HYBRID_V3_FULL = replace(
    G1_HYBRID_V3_MTP,
    prev_chunk_bits=14,
    prev_chunk_dim=64,  # +1.05M prev-word -> next-word-start transition table!
    decouple_ema_gate=True,  # +257 params: decouples chunk-cut from EMA overwrite weight
)

G1_HYBRID_V3_FULL_FA4 = replace(
    G1_HYBRID_V3_FULL,
    attn_backend="fa4",
)

G1_HYBRID_V3_FULL_FA4_T30 = replace(
    G1_HYBRID_V3_FULL_FA4,
    stages=(replace(STAGE0_N4, target=3.0),),  # combines v3 full + FA4 + winning t30 resolution!
)

# Clean v1-table target-compression experiments (isolating target=3.0, inequality cap,
# and pure Lagrangian Rate-Distortion WITHOUT any target N, no order-2 shrinkage!)
G1_HYBRID_T30 = replace(
    G1_HYBRID,
    stages=(replace(STAGE0_N4, target=3.0),),
    max_chunk_fraction=0.65,
)

G1_HYBRID_RD = replace(
    G1_HYBRID,
    stages=(replace(STAGE0_N4, target=3.0),),  # only used for initial router bias calibration!
    max_chunk_fraction=0.65,
    ratio_mode="lagrangian",
    rate_lambda=0.15,  # pure compute price in nats/chunk (~0.22 bits/chunk), NO target N!
)

G1_HYBRID_V3N_MTP_T30 = replace(
    G1_HYBRID_V3_MTP,
    stages=(replace(STAGE0_N4, target=3.0),),
)

# Chunk-Level NextLat (reuses NextLatDynamicsModel on packed chunks, 257-way anchored KL,
# 0 inference FLOPs!) directly on clean v1 tables + target=3.0 for exact apples-to-apples
# comparison vs g1_hybrid_t30 and g1_hybrid_v3n_mtp_t30.
G1_HYBRID_NEXTLAT_T30 = replace(
    G1_HYBRID_T30,
    trie_buckets=6_912,  # trim 256 rows (-0.52M) so +0.59M nextlat stays <= 64.05M total!
    nextlat_weight=0.25,
    nextlat_proj_factor=0.25,
    nextlat_kl_weight=1.0,
    nextlat_cos_weight=0.5,
)

# Champion 2,000-step candidate: combines v2_t30's record step-600 win (1.4572 BPB,
# on_space=0.463, drop=0.0004, dual-hash ChunkWordMemory, 0 dead order-1 rows)
# while restoring order=2 to 7,168 for code/math parity with v1.
G1_HYBRID_CHAMP_T30 = replace(
    G1_HYBRID_V2_T30,
    trie_order_buckets=(257, 7_168, 7_168, 7_168, 7_168),  # 28,929 rows x 512 = 14.81M
)

# Principled target-free Homotopy Rate-Distortion (RD) sweep (NO target N at steady state!):
# Warms up the trunk with deadband only for progress < 0.15 (while val_bpb drops 8.0 -> ~1.9),
# then switches permanently off the equality target to pure D + lambda * E[p] with a gentle
# ramp over rd_ramp_frac=0.10. Gives a true compute-distortion Pareto frontier across domains!
_RD_BASE = replace(
    G1_HYBRID,
    max_chunk_fraction=0.65,
    trie_orders=TRIE_V2_ORDERS,
    trie_order_buckets=(257, 7_168, 7_168, 7_168, 7_168),  # 0 dead rows, order 2 = 7,168!
    chunk_mem_bits=13,
    chunk_mem_hashes=2,
    ratio_mode="rd_after_warmup",
    rd_warmup_frac=0.15,
    rd_ramp_frac=0.10,
)
G1_HYBRID_RD_L01 = replace(_RD_BASE, rate_lambda=0.01)
G1_HYBRID_RD_L03 = replace(_RD_BASE, rate_lambda=0.03)
G1_HYBRID_RD_L08 = replace(_RD_BASE, rate_lambda=0.08)
# Combine principled RD (lambda=0.08) + light Chunk-Level NextLat (0.06) to keep
# pool/EMA gradients aligned (cos > 0) without dominating main!
G1_HYBRID_RD_L08_NL06 = replace(
    G1_HYBRID_RD_L08,
    trie_order_buckets=(257, 7_168, 6_912, 6_912, 6_912),  # trim 768 rows to keep <= 64.0M with NextLat!
    nextlat_weight=0.06,
    nextlat_proj_factor=0.25,
    nextlat_kl_weight=1.0,
    nextlat_cos_weight=0.5,
)

# v4 Ambitious Architecture (fixed 12.49M d=512 trunk, <=64.05M params, ~49M FLOPs/B):
# - Pillar 3 (PKM): replaces ChunkWordMemory's 8.39M random-hashed table with a 65,536-slot
#   content-addressed Product-Key Memory queried directly from trunk z_k (targets entity recall).
# - Pillar 2 (Tuned NextLat): light Chunk-Level NextLat (0.06 vs 0.25) for aligned pool/EMA (cos > 0).
# - Pillar 1 (Pure Counterfactual VoI): ZERO target N, ZERO deadband, ZERO constant lambda!
#   Router pays relu(tau - voi) * p only for low-value chunk updates (voi = NLL_skip - NLL_update).
G1_HYBRID_PKM = replace(
    G1_HYBRID,
    trie_orders=TRIE_V2_ORDERS,
    trie_order_buckets=(257, 7_168, 7_168, 7_168, 7_168),  # 0 dead rows, order 2 = 7,168!
    chunk_mem_bits=0,
    pkm_n_sub=256,  # 256^2 = 65,536 learned slots (> GPT-2 50k vocab!)
    pkm_key_dim=64,
    pkm_val_dim=128,  # 8.39M values (replaces ChunkWordMemory's 8.39M hash table!)
    pkm_top_k=8,
    max_chunk_fraction=0.65,
)

G1_HYBRID_PKM_NL06 = replace(
    G1_HYBRID_PKM,
    trie_order_buckets=(257, 7_168, 6_656, 6_656, 6_656),  # trim 1,536 rows so +0.72M NextLat stays <=64.0M
    nextlat_weight=0.06,
    nextlat_proj_factor=0.25,
    nextlat_kl_weight=1.0,
    nextlat_cos_weight=0.5,
)

G1_HYBRID_V4_VOI = replace(
    G1_HYBRID_PKM_NL06,
    ratio_mode="lagrangian",
    rate_lambda=0.0,  # ZERO equality target, ZERO deadband, ZERO scalar tax lambda!
    ratio_weight=0.0,
    voi_mode="nextlat",
    voi_weight=0.60,  # Per-byte units (nats/byte): self-gated wakeup when voi_tau > 0.05!
    voi_quantile=0.50,
    voi_tau_cap=0.25,  # Prevents moving-quantile ratchet; zero tax on any chunk delivering >=0.25 nats
)

# v5 Architecture (grounded directly in 44010/44011/44021/44035 ground-truth audits!):
# - Combines our two verified winners: 65,536-slot PKM (code=0.839, math=0.805, -1.53 GiB)
#   + target-free Homotopy RD (rd_after_warmup, 0 NaNs, cos > 0).
# - 3-way decoupling: separates rotary pool forget gate (r_t), EMA write gate (alpha_t),
#   and pure binary compute trigger (e_t) to eliminate pool/EMA conflict & p_end drooping.
# - Rank #1 VoIRegressor: predicts exact H=64 full-pipeline counterfactual VoI (19-93x bf16 SNR
#   in 44035!) with AdamW-benign Huber loss in shadow mode during warmup, then switches to
#   pure Bayes-optimal threshold trigger e_t = (V_phi(s_t) > voi_lambda) with comp=0 forever!
G1_HYBRID_PKM_RD_L03 = replace(
    G1_HYBRID_PKM,
    ratio_mode="rd_after_warmup",
    rate_lambda=0.03,
    rd_warmup_frac=0.15,
    rd_ramp_frac=0.10,
)

G1_HYBRID_PKM_3WAY_RD_L03 = replace(
    G1_HYBRID_PKM_RD_L03,
    decouple_pool_gate=True,
    decouple_ema_gate=True,
)

_V5_VOI_BASE = replace(
    G1_HYBRID_PKM,
    trie_order_buckets=(257, 7_168, 6_912, 6_912, 6_912),  # trim 768 rows so +0.13M VoIHead stays <=63.6M
    decouple_pool_gate=True,
    decouple_ema_gate=True,
    voi_mode="regress",
    voi_weight=1.0,
    voi_horizon=64,
    voi_spacing=256,
    voi_probe_rows=1,
    voi_probe_every=2,
    voi_warmup_frac=0.15,
)
G1_HYBRID_PKM_V5_VOI_003 = replace(_V5_VOI_BASE, voi_lambda=0.03)
G1_HYBRID_PKM_V5_VOI_006 = replace(_V5_VOI_BASE, voi_lambda=0.06)
G1_HYBRID_PKM_V5_VOI_010 = replace(_V5_VOI_BASE, voi_lambda=0.10)
G1_HYBRID_PKM_V5_VOI_020 = replace(_V5_VOI_BASE, voi_lambda=0.20)
G1_HYBRID_PKM_V5_VOI_05 = replace(_V5_VOI_BASE, voi_lambda=0.50)
G1_HYBRID_PKM_V5_VOI_10 = replace(_V5_VOI_BASE, voi_lambda=1.00)

# v6 VoIRegressor (fixes all 4 verified v5 limitations from the 44058 audit):
# 1. voi_loss="mse" (strictly proper scoring rule for E[VoI | s_t]; fixes Huber -0.47-nat bias!)
# 2. voi_real_dt=True (2-pass causal fixed-point dt from actual trunk fires, NOT pool_gate!)
# 3. voi_shift_prob=0.5 (paired 10<->01 shift probes break The c|at -> The |cat Nash trap!)
# 4. voi_horizon=256, voi_spacing=320 (4x longer credit for carries & entity memory; 9-88x SNR!)
_V6_VOI_BASE = replace(
    _V5_VOI_BASE,
    voi_loss="mse",
    voi_real_dt=True,
    voi_shift_prob=0.5,
    voi_clip=30.0,
    voi_horizon=256,
    voi_spacing=320,
    voi_probe_every=2,
)
G1_HYBRID_PKM_V6_VOI_010 = replace(_V6_VOI_BASE, voi_lambda=0.10)
G1_HYBRID_PKM_V6_VOI_020 = replace(_V6_VOI_BASE, voi_lambda=0.20)
G1_HYBRID_PKM_V6_VOI_010_NOSHIFT = replace(_V6_VOI_BASE, voi_lambda=0.10, voi_shift_prob=0.0)

# v7 Out-of-the-Basin Memory Architecture (fixed 12.49M d=512 trunk, <=64.05M params):
# Shifts lookup budget from random-hashed tables (61.7% of params!) into content-addressed
# multi-head Product-Key Memory — both inside `main` AND directly before `self.head` (0
# chunking dependence for entity/word-initial recall!).
G1_HYBRID_MHPKM = replace(
    G1_HYBRID_PKM,
    pkm_heads=4,
    pkm_n_sub=128,  # 4 x 128^2 = 65,536 slots, 4 independent compositional lookups
    pkm_key_dim=32,
    pkm_val_dim=512,  # 128-dim per head -> exact 8.39M values (matches single-head g1_hybrid_pkm!)
    pkm_top_k=8,
)

G1_HYBRID_DUALPKM = replace(
    G1_HYBRID_MHPKM,
    chunk_trie_bits=0,  # replace chunk_trie's 8.52M random-hash table with byte-level dec_pkm!
    prev_chunk_bits=0,
    dec_pkm_heads=4,
    dec_pkm_n_sub=128,  # 4 x 128^2 = 65,536 byte-level slots directly before self.head!
    dec_pkm_key_dim=32,
    dec_pkm_val_dim=512,  # 128-dim per head -> exact 8.39M values!
    dec_pkm_top_k=8,
)

G1_HYBRID_DUALPKM_V5_VOI_010 = replace(
    G1_HYBRID_DUALPKM,
    trie_order_buckets=(257, 7_168, 6_912, 6_912, 6_912),  # trim 768 rows so +0.13M VoIHead stays <=63.69M
    decouple_pool_gate=True,
    decouple_ema_gate=True,
    voi_mode="regress",
    voi_weight=1.0,
    voi_lambda=0.10,
    voi_horizon=64,
    voi_spacing=256,
    voi_probe_rows=1,
    voi_probe_every=2,
    voi_warmup_frac=0.15,
)

# Grand synthesis (v7 Dual 4-head PKM + v6_noshift unbiased MSE/real_dt/H=256 VoIRegressor):
G1_HYBRID_DUALPKM_V6_NOSHIFT_010 = replace(
    G1_HYBRID_DUALPKM_V5_VOI_010,
    voi_loss="mse",
    voi_real_dt=True,
    voi_shift_prob=0.0,
    voi_clip=30.0,
    voi_horizon=256,
    voi_spacing=320,
)

# v8 PKM placement, optimization stability, direct logit readout & hash-bloat reallocation:
# - Fixes s2000 high-LR gain collapse: fp32 values @ AdamW lr=0.20, wd=0.0; keys @ per-head Muon wd=0.0.
# - Moves trunk PKM inside main (after block 3: k3T1 -> PKM -> k3T1) so k3/T1 attend over retrieved facts.
# - dec_pkm projects 512 -> 257 logits directly pre-softcap (+512 params, eliminates rank-256 bottleneck).
G1_HYBRID_V8_DUALPKM_MID_OPT = replace(
    G1_HYBRID_DUALPKM,
    pkm_placement="mid",
    pkm_values_fp32=True,
    pkm_opt_mode="v8",
    dec_pkm_logit_out=True,
)

G1_HYBRID_V8_DUALPKM_MID_OPT_V6_NOSHIFT_010 = replace(
    G1_HYBRID_DUALPKM_V6_NOSHIFT_010,
    pkm_placement="mid",
    pkm_values_fp32=True,
    pkm_opt_mode="v8",
    dec_pkm_logit_out=True,
)

# Reallocates 17.84M random-hash table params (while INCREASING unique n-grams!) into:
# - mid_pkm + post pkm (2x content-addressed trunk reasoning hops = 131k trunk slots)
# - dec_pkm 8x128^2 = 131k byte-level slots with direct 1024 -> 257 logit head
G1_HYBRID_V8_REALLOC_TRIPKM = replace(
    G1_HYBRID_V8_DUALPKM_MID_OPT,
    engram_dim=64,
    engram_buckets=16_384,  # 5 x 16,384 x 64 + 64x256 = 5.26M (saves 10.47M, 1.33x unique n-grams!)
    trie_dim=128,
    trie_order_buckets=(257, 8_192, 16_384, 16_384, 16_384),  # 57,601 x 128 + 128x512 = 7.44M (saves 7.37M, 2x unique!)
    pkm_placement="both",  # mid_pkm + post pkm (131k trunk slots!)
    dec_pkm_heads=8,
    dec_pkm_val_dim=1024,  # 8 x 128^2 = 131k byte-level slots, 128-dim per head!
)

# Adds train-only Chunk-Level InfoNCE (+0.13M params, 0 inference FLOPs) for atomic whole-chunk
# identity gradients targeting entity/knowledge recall (basic_capitals / sciq).
G1_HYBRID_V8_REALLOC_TRIPKM_INFONCE = replace(
    G1_HYBRID_V8_REALLOC_TRIPKM,
    chunk_infonce_weight=0.05,
    chunk_infonce_dim=128,
    chunk_infonce_temp=0.1,
)

# v8 synthesis targeting BOTH wins discovered in 44118 (task_benchmark) + 40-run basin scan:
# - Every run in history with on_space > 0.30 (The |cat, = |3 -> basic_addition 84.0%) kept
#   chunk_trie (row 0 = dedicated chunk-start readout) and/or target=3.0 (3-for-3 on_space=0.44-0.46).
# - Replaces chunk_memory with v8 mid_pkm (4x128^2, fp32 values lr=0.20 wd=0.0, per-head Muon keys wd=0.0)
#   so k3T1 attends over 65k learned entity slots while keeping chunk_trie's on_space basin!
G1_HYBRID_V8_MHPKM_MID_OPT_T30 = replace(
    G1_HYBRID_MHPKM,
    stages=(replace(STAGE0_N4, target=3.0),),
    pkm_placement="mid",
    pkm_values_fp32=True,
    pkm_opt_mode="v8",
)

# Pure control: adds target=3.0 to v8_dualpkm_mid_opt (no chunk_trie) to isolate whether
# target=3.0 alone vs chunk_trie row-0 triggers the on_space (The |cat) basin.
G1_HYBRID_V8_DUALPKM_MID_OPT_T30 = replace(
    G1_HYBRID_V8_DUALPKM_MID_OPT,
    stages=(replace(STAGE0_N4, target=3.0),),
)

VARIANTS: dict[str, HNet3Config] = {
    # Gate 1: matched-trunk mechanism isolation (12.5M KDA8 trunk)
    "g1_pure": G1_PURE,
    "g1_lex": G1_LEX,
    "g1_word": G1_WORD,
    "g1_hybrid": G1_HYBRID,
    "g1_hybrid_v2": G1_HYBRID_V2,
    "g1_hybrid_v2_d12": G1_HYBRID_V2_D12,
    "g1_hybrid_v2_t30": G1_HYBRID_V2_T30,
    "g1_hybrid_v3_factored": G1_HYBRID_V3_FACTORED,
    "g1_hybrid_v3_mtp": G1_HYBRID_V3_MTP,
    "g1_hybrid_v3_full": G1_HYBRID_V3_FULL,
    "g1_hybrid_v3_full_fa4": G1_HYBRID_V3_FULL_FA4,
    "g1_hybrid_v3_full_fa4_t30": G1_HYBRID_V3_FULL_FA4_T30,
    "g1_hybrid_t30": G1_HYBRID_T30,
    "g1_hybrid_rd": G1_HYBRID_RD,
    "g1_hybrid_v3n_mtp_t30": G1_HYBRID_V3N_MTP_T30,
    "g1_hybrid_nextlat_t30": G1_HYBRID_NEXTLAT_T30,
    "g1_hybrid_champ_t30": G1_HYBRID_CHAMP_T30,
    "g1_hybrid_rd_l01": G1_HYBRID_RD_L01,
    "g1_hybrid_rd_l03": G1_HYBRID_RD_L03,
    "g1_hybrid_rd_l08": G1_HYBRID_RD_L08,
    "g1_hybrid_rd_l08_nl06": G1_HYBRID_RD_L08_NL06,
    "g1_hybrid_pkm": G1_HYBRID_PKM,
    "g1_hybrid_pkm_nl06": G1_HYBRID_PKM_NL06,
    "g1_hybrid_v4_voi": G1_HYBRID_V4_VOI,
    "g1_hybrid_pkm_rd_l03": G1_HYBRID_PKM_RD_L03,
    "g1_hybrid_pkm_3way_rd_l03": G1_HYBRID_PKM_3WAY_RD_L03,
    "g1_hybrid_pkm_v5_voi_003": G1_HYBRID_PKM_V5_VOI_003,
    "g1_hybrid_pkm_v5_voi_006": G1_HYBRID_PKM_V5_VOI_006,
    "g1_hybrid_pkm_v5_voi_010": G1_HYBRID_PKM_V5_VOI_010,
    "g1_hybrid_pkm_v5_voi_020": G1_HYBRID_PKM_V5_VOI_020,
    "g1_hybrid_pkm_v5_voi_05": G1_HYBRID_PKM_V5_VOI_05,
    "g1_hybrid_pkm_v5_voi_10": G1_HYBRID_PKM_V5_VOI_10,
    "g1_hybrid_pkm_v6_voi_010": G1_HYBRID_PKM_V6_VOI_010,
    "g1_hybrid_pkm_v6_voi_020": G1_HYBRID_PKM_V6_VOI_020,
    "g1_hybrid_pkm_v6_voi_010_noshift": G1_HYBRID_PKM_V6_VOI_010_NOSHIFT,
    "g1_hybrid_mhpkm": G1_HYBRID_MHPKM,
    "g1_hybrid_dualpkm": G1_HYBRID_DUALPKM,
    "g1_hybrid_dualpkm_v5_voi_010": G1_HYBRID_DUALPKM_V5_VOI_010,
    "g1_hybrid_dualpkm_v6_noshift_010": G1_HYBRID_DUALPKM_V6_NOSHIFT_010,
    "g1_hybrid_v8_dualpkm_mid_opt": G1_HYBRID_V8_DUALPKM_MID_OPT,
    "g1_hybrid_v8_dualpkm_mid_opt_v6_noshift_010": G1_HYBRID_V8_DUALPKM_MID_OPT_V6_NOSHIFT_010,
    "g1_hybrid_v8_realloc_tripkm": G1_HYBRID_V8_REALLOC_TRIPKM,
    "g1_hybrid_v8_realloc_tripkm_infonce": G1_HYBRID_V8_REALLOC_TRIPKM_INFONCE,
    "g1_hybrid_v8_mhpkm_mid_opt_t30": G1_HYBRID_V8_MHPKM_MID_OPT_T30,
    "g1_hybrid_v8_dualpkm_mid_opt_t30": G1_HYBRID_V8_DUALPKM_MID_OPT_T30,
    "g1_lex_gumbel": replace(G1_LEX, gumbel_tau=0.5),
    "g1_lex_ent": replace(G1_LEX, entropy_prior=1.0),
    "g1_lex_ste": replace(G1_LEX, confidence="ste"),
    "g1_lex_nofilm": replace(G1_LEX, film_decoder=False),
    # Gate 2: FLOP- & param-matched 1-stage champions
    "g2_kda12_d640": G2_KDA12_D640,
    "g2_kda12_d640_word": G2_KDA12_D640_WORD,
    "g2_kda12_d640_hybrid": G2_KDA12_D640_HYBRID,
    "g2_kda12_d640_gumbel": replace(G2_KDA12_D640, gumbel_tau=0.5),
    "g2_kda12_d640_pure": replace(G2_KDA12_D640, engram_orders=(), trie_orders=()),
    "g2_kda8_d768": G2_KDA8_D768,
    "g2_kda8_d768_word": G2_KDA8_D768_WORD,
    # Gate 3: 2-stage recursive hierarchy
    "g3_2stage_d768": G3_2STAGE_D768,
}
