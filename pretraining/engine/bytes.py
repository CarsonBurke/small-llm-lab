"""Byte-level diagnostics shared by the byte-model families."""

from __future__ import annotations

import torch
from torch import Tensor

from pretraining.engine.layers import BYTE_EOT

BYTE_CLASSES = ("space", "word_initial", "word_internal", "digit", "punct", "non_ascii", "eot")
CONTEXT_BINS = (0, 64, 512, 2048)


def byte_classes(inputs: Tensor, targets: Tensor) -> Tensor:
    y, prev = targets, inputs
    alpha = lambda t: ((t >= 65) & (t <= 90)) | ((t >= 97) & (t <= 122))
    digit = lambda t: (t >= 48) & (t <= 57)
    space = (y == 32) | (y == 9) | (y == 10) | (y == 13)
    cls = torch.full_like(y, 4)  # punctuation / other ASCII
    cls = torch.where(alpha(y) & ~(alpha(prev) | digit(prev)), 1, cls)
    cls = torch.where(alpha(y) & (alpha(prev) | digit(prev)), 2, cls)
    cls = torch.where(digit(y), 3, cls)
    cls = torch.where(space, 0, cls)
    cls = torch.where((y >= 128) & (y < 256), 5, cls)
    return torch.where(y == BYTE_EOT, 6, cls)


def render_patches(inputs: Tensor, ends: Tensor, valid: Tensor) -> str:
    """Scored bytes with ``|`` after every patch end."""
    chars = []
    for b, e in zip(inputs[valid].tolist(), ends[valid].tolist()):
        chars.append("⏎" if b == 10 else "␃" if b == BYTE_EOT else chr(b) if 32 <= b < 127 else "·")
        if e:
            chars.append("|")
    return "".join(chars)
