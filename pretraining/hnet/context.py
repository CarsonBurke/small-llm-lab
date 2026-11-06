"""Do a router's decisions depend on context, or only on the last few bytes?

The blog calls its boundaries "context-based": the same word can split at first and
merge once it has been seen. Bits per byte cannot tell that from a fixed rule, which
can score well. These read the decisions themselves, on scored bytes only, since a
panel row's unscored tail is padding that fires at every byte.
"""

from __future__ import annotations

import re

import numpy as np
import torch
from torch import Tensor

FLIP_BANDS = ((1, 8), (9, 16), (17, 64), (65, 256), (257, 1024), (1025, 2000), (2001, 4000))
# Enough to run past the sliding window, and early enough to be scored in every row.
SPLICE_AT = 2048
STRING_ORDERS = (4, 8, 16)
MIN_STRING_COUNT = 5
WORD = re.compile(rb"[A-Za-z]{5,}")
ROWS_PER_MICROBATCH = 20


def flip_rates(base: Tensor, spliced: Tensor, valid: Tensor, at: int) -> dict[str, float]:
    """How often a decision changes ``d`` bytes after everything before ``at`` was
    replaced by other text. Past the longest n-gram, only context can change it."""
    out = {}
    for low, high in FLIP_BANDS:
        rows = slice(at + low - 1, at + high)
        scored = valid[:, rows]
        out[f"context_flip_{low}_{high}"] = ((base[:, rows] != spliced[:, rows]) & scored).sum().item() / max(scored.sum().item(), 1)
    return out


def string_disagreement(inputs: np.ndarray, ends: np.ndarray, valid: np.ndarray, order: int) -> float:
    """Among strings seen at least `MIN_STRING_COUNT` times, how often a position's
    decision is the minority one for the ``order`` bytes ending there."""
    windows = np.lib.stride_tricks.sliding_window_view(inputs.astype(np.uint64), order, axis=1)
    scored = valid[:, order - 1 :]
    powers = np.uint64(0x100000001B3) ** np.arange(order, dtype=np.uint64)
    keys = (windows[scored] * powers).sum(1)
    fired = ends[:, order - 1 :][scored]
    _, ids = np.unique(keys, return_inverse=True)
    count = np.bincount(ids)
    fires = np.bincount(ids, weights=fired)
    common = count >= MIN_STRING_COUNT
    return float(np.minimum(fires, count - fires)[common].sum() / max(count[common].sum(), 1))


def repeat_merging(inputs: np.ndarray, ends: np.ndarray, valid: np.ndarray) -> dict[str, float]:
    """Boundaries inside a word on its first use in a row against its later uses,
    among words used at least three times there. A fixed rule treats them alike."""
    first, later = [0, 0], [0, 0]
    for row, row_ends, row_valid in zip(inputs, ends, valid):
        text = row.clip(0, 255).astype(np.uint8).tobytes()
        inside = np.concatenate(([0], np.cumsum(row_ends & row_valid)))
        uses: dict[bytes, list[int]] = {}
        for match in WORD.finditer(text):
            if row_valid[match.start() : match.end()].all():
                # An end on the word's last byte closes the word, not a split of it.
                uses.setdefault(match.group(), []).append(int(inside[match.end() - 1] - inside[match.start()]))
        for counts in uses.values():
            if len(counts) >= 3:
                first[0] += counts[0]
                first[1] += 1
                later[0] += sum(counts[1:])
                later[1] += len(counts) - 1
    return {
        "repeat_words": first[1],
        "repeat_splits_first_use": first[0] / max(first[1], 1),
        "repeat_splits_later_uses": later[0] / max(later[1], 1),
    }


@torch.no_grad()
def byte_stage_ends(model, inputs: Tensor, microbatch: int) -> Tensor:
    parts = []
    for start in range(0, inputs.size(0), microbatch):
        rows = inputs[start : start + microbatch]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            parts.append(model.byte_stage_probability(rows) > 0.5)
    return torch.cat(parts)


def router_context(model, inputs: Tensor, targets: Tensor, microbatch: int) -> dict[str, float]:
    """All of the above on rows spread across a panel."""
    pick = torch.linspace(0, inputs.size(0) - 1, ROWS_PER_MICROBATCH * microbatch).long()
    x, valid = inputs[pick].cuda(), targets[pick].cuda() >= 0
    base = byte_stage_ends(model, x, microbatch)
    spliced = x.clone()
    spliced[:, :SPLICE_AT] = x.roll(1, 0)[:, :SPLICE_AT]
    out = flip_rates(base, byte_stage_ends(model, spliced, microbatch), valid, SPLICE_AT)
    x_np, base_np, valid_np = x.cpu().numpy(), base.cpu().numpy(), valid.cpu().numpy()
    for order in STRING_ORDERS:
        out[f"same_{order}_bytes_disagreement"] = string_disagreement(x_np, base_np, valid_np, order)
    return out | repeat_merging(x_np, base_np, valid_np)
