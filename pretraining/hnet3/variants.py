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

VARIANTS: dict[str, HNet3Config] = {
    # Gate 1: matched-trunk mechanism isolation (12.5M KDA8 trunk)
    "g1_pure": G1_PURE,
    "g1_lex": G1_LEX,
    "g1_word": G1_WORD,
    "g1_hybrid": G1_HYBRID,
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
