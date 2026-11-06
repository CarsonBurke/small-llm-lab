"""Do a router's decisions depend on context, or only on the last few bytes?

The blog calls its boundaries "context-based": the same word can split at first and
merge once it has been seen. Bits per byte cannot tell that from a fixed rule, which
can score well. These read the decisions themselves, on scored bytes only, since a
panel row's unscored tail is padding that fires at every byte.
"""

from __future__ import annotations

import re
from collections.abc import Iterable

import numpy as np
import torch
from torch import Tensor

from pretraining.hnet.probe_texts import PROBE_TEXTS

FLIP_BANDS = ((1, 8), (9, 16), (17, 64), (65, 256), (257, 1024), (1025, 2000), (2001, 4000))
# Enough to run past the sliding window, and early enough to be scored in every row.
SPLICE_AT = 2048
STRING_ORDERS = (4, 8, 16)
MIN_STRING_COUNT = 5
WORD = re.compile(rb"[A-Za-z]{5,}")
# A word at least two letters long, which a first letter can be cut from.
REPEATED_WORD = re.compile(rb"(?<![A-Za-z])[A-Za-z]{2,}")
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


def chunk_starts(text: bytes, ends: Iterable[int]) -> list[bytes]:
    cuts = sorted({0, *(end + 1 for end in ends if end + 1 < len(text))})
    return [text[a:b] for a, b in zip(cuts, [*cuts[1:], len(text)])]


def chunk_measures(text: bytes, ends: set[int]) -> dict[str, float]:
    """One text's chunks, in the terms the blog's own chunks can be measured in."""
    chunks = chunk_starts(text, ends)
    spaces = [t for t, byte in enumerate(text[:-1]) if byte == 0x20]
    first = {"capital": [0, 0], "lower": [0, 0]}
    occurrence = {"first": [0, 0], "later": [0, 0]}
    seen: set[bytes] = set()
    for word in REPEATED_WORD.finditer(text):
        at, name = word.start(), word.group()
        alone = at in ends
        case = "capital" if name[:1].isupper() else "lower"
        first[case][0] += alone
        first[case][1] += 1
        bucket = occurrence["later" if name in seen else "first"]
        bucket[0] += alone
        bucket[1] += 1
        seen.add(name)

    def share(pair: list[int]) -> float:
        return pair[0] / max(pair[1], 1)

    return {
        "bytes_per_chunk": len(text) / len(chunks),
        "multiword": sum(len(chunk.split()) > 1 for chunk in chunks) / len(chunks),
        "cut_after_space": sum(t in ends for t in spaces) / max(len(spaces), 1),
        "first_letter_capital": share(first["capital"]),
        "first_letter_lower": share(first["lower"]),
        "first_letter_first_occurrence": share(occurrence["first"]),
        "first_letter_later_occurrence": share(occurrence["later"]),
    }


def stage_ends(trace: list, row: int) -> list[set[int]]:
    """Each stage's ends in one row as byte positions; an inner stage's slots are the chunks outside it."""
    positions = trace[0].ends[row].nonzero().flatten()
    stages = [set(positions.tolist())]
    for stage in trace[1:]:
        slots = stage.ends[row].nonzero().flatten()
        positions = positions[slots[slots < positions.numel()]]
        stages.append(set(positions.tolist()))
    return stages


@torch.no_grad()
def chunk_probe(compiled, model, fill: Tensor, microbatch: int) -> dict[str, float | str]:
    """Chunk the probe texts as they stand at this point in training.

    Each text opens a row whose remainder is an ordinary panel row. Routing is
    causal, so what follows cannot change the text's chunks, and the row costs what
    a panel row costs: padding would fire at every byte and ask for a larger graph.
    """
    names = list(PROBE_TEXTS)
    texts = [PROBE_TEXTS[name].encode("utf8") for name in names]
    rows = fill[: max(len(texts), microbatch)].clone()
    for r, text in enumerate(texts):
        rows[r, : len(text)] = torch.tensor(list(text), dtype=rows.dtype)
    targets = torch.full_like(rows, -100)
    out: dict[str, float | str] = {}
    for start in range(0, len(texts), microbatch):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            compiled(rows[start : start + microbatch].cuda(), targets[start : start + microbatch].cuda())
        for r, text in enumerate(texts[start : start + microbatch]):
            for s, ends in enumerate(stage_ends(model.last_trace, r)):
                ends = {end for end in ends if end < len(text)}
                for key, value in chunk_measures(text, ends).items():
                    out[f"probe_{names[start + r]}_s{s}_{key}"] = value
                out[f"chunks_{names[start + r]}_s{s}"] = "|".join(c.decode("utf8", "replace") for c in chunk_starts(text, ends))
    return out
