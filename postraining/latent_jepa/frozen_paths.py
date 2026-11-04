"""Where a sealed protocol's recorded paths live now.

Protocols are immutable and hash-bound, so they still record the checkout paths
they were sealed with. Those trees moved, byte for byte, from `.worktrees/` to
`archive/worktree_era/` when the repository dropped worktrees. Their content
digests are what identify them, and callers keep verifying those.
"""

from __future__ import annotations

from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
_RECORDED = "/.worktrees/"
_ARCHIVE = REPO / "archive" / "worktree_era"


def recorded_path(recorded: str) -> Path:
    """The current location of a path as a protocol recorded it."""
    _, separator, relative = recorded.partition(_RECORDED)
    return _ARCHIVE / relative if separator else Path(recorded)
