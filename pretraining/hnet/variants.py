"""The registered H-Net configurations.

Each entry records one reading of a source. IDs in the comments are the variant
dimensions of `docs/hnet_notes_20261104.md` section 4. The main network is the
512-wide KDA8. The byte stage is half that (upstream's 1024 / 1536 is 2 / 3, but
the 128-wide attention heads need a multiple of 128), and stage 0 runs on every
byte, so its width and depth, not the main network's, set the training cost.

``v1_*`` follow the paper and public code, including eq 11's per-stage learning
rates; ``v1_uniform`` removes those so `v2_*`, whose blog states no rates, have a
matched control (`v2_unary_eq11` is the converse). ``v2_*`` follow the blog's
targets and layouts with the router, alignment and first-chunk readings it leaves
open. Upper-case layout letters carry an MLP, as in upstream's ``T1``.
``*_local`` add this repository's own measured lessons from `pretraining.hbyte`:
hashed n-grams at the byte stage and an attention layer in the byte decoder (a
KDA-only decoder cost about 0.08 BPB there). Neither is in either source.
``*_bare`` remove the n-grams and ``*_own_router`` give the router a KDA stack on
bare bytes, to learn what the n-grams cost in context dependence (`hnet.context`).
``*_t34`` set the rate of the token control on this corpus (3.40 bytes per token)
rather than of the blog's BPE on its own; ``*_project`` and ``*_memory`` connect
the stages as `pretraining.hbyte` does.
"""

from __future__ import annotations

from dataclasses import replace

from pretraining.hnet.model import HNetConfig, StageConfig

NGRAMS = (3, 4, 5, 6, 7, 8)
TOKEN_RATE = 3.40  # bytes per GPT-2 token of the corpus's training split
MEMORY_BITS = 18  # the best of `pretraining.hbyte`'s measured table sizes

BYTE_STAGE = StageConfig(dim=256, encoder="k4", decoder="k4", target=6.0)
BYTE_STAGE_V2 = replace(BYTE_STAGE, target=4.57)  # matched to the BPE rate
# Paper 2-stage: inner stage T1m4 / m4T1, targets (3, 3), widths D0 = D1.
TWO_STAGE = (
    replace(BYTE_STAGE, target=3.0),
    StageConfig(dim=256, encoder="A1k4", decoder="k4A1", target=3.0),
)
# Blog 2-stage: "targeting 4x and 2x", with a sliding-window attention block
# and four more Mamba-2 layers on each side.
TWO_STAGE_V2 = (
    replace(BYTE_STAGE, target=4.0),
    StageConfig(dim=256, encoder="A1k4", decoder="k4A1", target=2.0),
)
LOCAL_DECODER = "k3a1"


def _local(config: HNetConfig) -> HNetConfig:
    first, *rest = config.stages
    return replace(config, stages=(replace(first, decoder=LOCAL_DECODER), *rest), ngram_orders=NGRAMS)


def _attn(config: HNetConfig) -> HNetConfig:
    first, *rest = config.stages
    return replace(config, stages=(replace(first, encoder="A1", decoder="A2"), *rest), ngram_orders=NGRAMS)


def _token_rate(config: HNetConfig) -> HNetConfig:
    first, *rest = config.stages
    return replace(config, stages=(replace(first, target=TOKEN_RATE), *rest))


def _bare(config: HNetConfig) -> HNetConfig:
    return replace(config, ngram_orders=())


def _own_router(config: HNetConfig) -> HNetConfig:
    first, *rest = config.stages
    return replace(config, stages=(replace(first, router_encoder="k2"), *rest))


def _project(config: HNetConfig) -> HNetConfig:
    return replace(config, coupling="project")


def _memory(config: HNetConfig) -> HNetConfig:
    return replace(config, coupling="project", memory_bits=MEMORY_BITS)


V1 = HNetConfig(stages=(BYTE_STAGE,), lr_mode="eq11")  # R0 S1 F1 E0 T0 A0 L0: the paper
V1_2S = HNetConfig(stages=TWO_STAGE, lr_mode="eq11")
# The "strong auxiliary loss" of the blog's rate-matched ladder; its coefficient
# is unstated, so 0.3 is a prior with `v2_*_a1` and `_a3` as the sweep.
V2_UNARY = HNetConfig(stages=(BYTE_STAGE_V2,), router="unary", ratio_weight=0.3)  # R1 S1 F1
V2_SELF = replace(V2_UNARY, router="self")  # R2 S1 F1
M1T1_STAGE = replace(BYTE_STAGE_V2, encoder="k1A1", decoder="A1k1")
M1T1 = replace(V2_UNARY, stages=(M1T1_STAGE,))
M1T1_MATCHED = replace(M1T1, stages=(replace(M1T1_STAGE, dim=384, target=3.0),))
M2T1_MATCHED = replace(M1T1, stages=(replace(M1T1_STAGE, dim=384, encoder="k2A1", decoder="A1k2", target=3.6),))
V1_ATTN = _attn(replace(V1, lr_mode="uniform"))
V2_UNARY_ATTN = _attn(V2_UNARY)

VARIANTS: dict[str, HNetConfig] = {
    "v1": V1,
    "v1_uniform": replace(V1, lr_mode="uniform"),  # L1: the control for v2_*
    "v1_2stage": V1_2S,
    "v1_local": _local(V1),
    "v1_2stage_local": _local(V1_2S),
    # Paper's own ablations, kept as checks that the mechanisms still matter.
    "v1_no_ema": replace(V1, dechunk="repeat"),  # E1
    "v1_no_confidence": replace(V1, confidence="none"),  # T2
    # S3, Hwang's "performs much worse": a negative control on the alignment.
    "v1_previous": replace(V1, alignment="previous"),
    "v1_mean_pool": replace(V1, pool="mean"),  # S4; paper E.1 found it on par
    "v2_unary": V2_UNARY,
    "v2_self": V2_SELF,
    "v2_unary_start": replace(V2_UNARY, first="start"),  # R1 S1 F2: byte 0 is usually unforced
    "v2_pair_start": replace(V2_UNARY, router="pair", first="start"),  # R3
    "v2_unary_direct": replace(V2_UNARY, confidence="direct"),  # R1 S1 F1 T1
    "v2_self_direct": replace(V2_SELF, confidence="direct"),  # R2 S1 F1 T1
    "v2_unary_delayed": replace(V2_UNARY, first="start", alignment="delayed"),  # R1 S2 F2
    "v2_unary_two_sided": replace(V2_UNARY, ratio_form="two_sided"),  # Af1
    "v2_unary_row": replace(V2_UNARY, ratio_scope="row"),  # As1
    "v2_unary_a1": replace(V2_UNARY, ratio_weight=0.1),
    "v2_unary_a3": replace(V2_UNARY, ratio_weight=1.0),
    "v2_unary_eq11": replace(V2_UNARY, lr_mode="eq11"),  # L0
    "v2_unary_2stage": replace(V2_UNARY, stages=TWO_STAGE_V2),
    "v2_self_2stage": replace(V2_SELF, stages=TWO_STAGE_V2),
    # Neither source's: the byte stage takes two thirds of a step here, so this
    # tests whether half its depth, with more steps on the same clock, wins.
    "v2_unary_k2": replace(V2_UNARY, stages=(replace(BYTE_STAGE_V2, encoder="k2", decoder="k2"),)),
    # Paper Fig 8's question without its budget: M2T1 and T2 lost to M4 at matched
    # parameters, on Mamba-2. These ask it of KDA, with one layer of each, the
    # attention nearest the chunk on both sides, against T2 at the same window.
    "v2_unary_k1a1": M1T1,
    "v2_unary_a2": replace(V2_UNARY, stages=(replace(BYTE_STAGE_V2, encoder="A2", decoder="A2"),)),
    # The base these ablate: no n-grams or memory, and M1T1 beat T2 by .09 BPB.
    # Compute-matched to the BPE control's 71M FLOPs per byte, which is what binds:
    # width costs FLOPs on every byte, so params stay near 18M of its 64M.
    "m1t1_matched": M1T1_MATCHED,
    "m1t1_matched_threshold": replace(M1T1_MATCHED, rate_control="threshold"),
    "m2t1_matched": M2T1_MATCHED,
    "m2t1_matched_threshold": replace(M2T1_MATCHED, rate_control="threshold"),
    # What placement is worth at that budget: fixed cuts with no router. The word
    # rule's rate is the text's, about 5.5 bytes a chunk, so it spends less.
    "m1t1_matched_stride": replace(M1T1_MATCHED, router="stride"),
    "m1t1_matched_word": replace(M1T1_MATCHED, router="word"),
    # The control's own atoms as cuts, an oracle: how much of the gap to it is
    # placement. Delayed alignment bounds what the cut's lookahead tells the decoder.
    "m1t1_matched_bpe": replace(M1T1_MATCHED, router="bpe"),
    "m1t1_matched_bpe_delayed": replace(M1T1_MATCHED, router="bpe", alignment="delayed", first="start"),
    # The word rule has no lookahead to remove, so against `m1t1_matched_word` this
    # prices the delay alone, which `m1t1_matched_bpe_delayed` pays with its own.
    # Cuts at a budget of realised surprise. 3.1 bytes a chunk ran at 75M FLOPs, not 71M.
    "m1t1_surprise": replace(M1T1_MATCHED, router="surprise", stages=(replace(M1T1_MATCHED.stages[0], target=3.1),)),
    # The whole network's own loss on each byte, read by a small head on the state.
    # 3.55 bytes a chunk is estimated from `m1t1_surprise`'s 75M at 3.1, for 71M.
    "m1t1_model_surprise": replace(M1T1_MATCHED, router="model_surprise", stages=(replace(M1T1_MATCHED.stages[0], target=3.55),)),
    "m1t1_matched_word_delayed": replace(M1T1_MATCHED, router="word", alignment="delayed", first="start"),
    # The blog's BLT-like baseline, online and on this encoder's own state.
    "m1t1_matched_entropy": replace(M1T1_MATCHED, router="entropy"),
    # The blog's Figure 9 falls to 1.3% cuts and regrows them on spaces; ours is
    # forced back to the target within 30 steps. These let the rate fall. Neither
    # holds compute at the budget, so read FLOPs with BPB.
    "m1t1_matched_ceiling": replace(M1T1_MATCHED, ratio_form="ceiling"),
    "m1t1_matched_weak": replace(M1T1_MATCHED, ratio_weight=0.003),
    # Diagnostic of the gap map's reading, that what is missing is lexical: a table
    # that fills the control's 64M parameters, at no FLOPs.
    "m1t1_matched_memory15": replace(_memory(M1T1_MATCHED), memory_bits=15),
    # The same two ways, at the budget: 3.77 bytes a chunk leaves the table's arm
    # near 71M FLOPs, and the arm without it, the rest of its path, at the same rate.
    "m1t1_budget_memory15": replace(
        _memory(M1T1_MATCHED), memory_bits=15, stages=(replace(M1T1_MATCHED.stages[0], target=3.77),)
    ),
    # The rows named by the byte state's nearest codes rather than a chunk's string.
    "m1t1_budget_learned15": replace(
        _memory(M1T1_MATCHED), memory_bits=15, memory_keys="learned", stages=(replace(M1T1_MATCHED.stages[0], target=3.77),)
    ),
    "m1t1_budget_project": replace(_project(M1T1_MATCHED), stages=(replace(M1T1_MATCHED.stages[0], target=3.77),)),
    "m1t1_attn_pool": replace(M1T1, pool="attn"),
    "m1t1_project": _project(M1T1),
    "m1t1_own_router": _own_router(M1T1),
    "m1t1_2stage": replace(M1T1, stages=(replace(M1T1_STAGE, target=4.0), TWO_STAGE_V2[1])),
    "m1t1_pair": replace(M1T1, router="pair"),
    "m1t1_direct": replace(M1T1, confidence="direct"),
    "m1t1_a1": replace(M1T1, ratio_weight=0.1),
    "m1t1_eq11": replace(M1T1, lr_mode="eq11"),
    "v2_unary_local": _local(V2_UNARY),
    "v2_self_local": _local(V2_SELF),
    "v2_unary_2stage_local": _local(replace(V2_UNARY, stages=TWO_STAGE_V2)),
    # Neither source's: `pretraining.hbyte`'s byte stage, window attention with
    # n-grams. It costs about the nominal FLOPs per byte of k4/k4, and hbyte's
    # stepped 2.6x faster than `v2_unary_local`. v1's has uniform rates, but these
    # two still differ in target and ratio weight as well as the router, so a gap
    # between them is not a router effect alone.
    "v1_attn": V1_ATTN,
    "v2_unary_attn": V2_UNARY_ATTN,
    "v1_attn_t34": _token_rate(V1_ATTN),
    "v2_unary_attn_t34": _token_rate(V2_UNARY_ATTN),
    "v1_attn_project": _project(V1_ATTN),
    "v2_unary_attn_project": _project(V2_UNARY_ATTN),
    "v1_attn_memory": _memory(V1_ATTN),
    "v2_unary_attn_memory": _memory(V2_UNARY_ATTN),
    "v2_unary_attn_project_bare": _bare(_project(V2_UNARY_ATTN)),
    "v2_unary_attn_memory_bare": _bare(_memory(V2_UNARY_ATTN)),
    "v2_unary_attn_project_own_router": _own_router(_project(V2_UNARY_ATTN)),
    "v2_unary_attn_memory_own_router": _own_router(_memory(V2_UNARY_ATTN)),
    "v2_unary_attn_memory14": replace(_memory(V2_UNARY_ATTN), memory_bits=14),
    "v2_unary_attn_memory16": replace(_memory(V2_UNARY_ATTN), memory_bits=16),
    # The router alone: the same target and ratio weight as v2_unary_attn_memory.
    "v2_pair_attn_memory": _memory(replace(V2_UNARY_ATTN, router="pair")),
    "v2_unary_attn_t34_memory": _memory(_token_rate(V2_UNARY_ATTN)),
    # The blog's largest claim. The byte stage is attention with memory; the inner
    # stage is the blog's sliding window attention and four KDA layers each side.
    "v2_unary_attn_2stage_memory": _memory(_attn(replace(V2_UNARY, stages=TWO_STAGE_V2))),
}
