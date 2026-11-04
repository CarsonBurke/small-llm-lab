"""What a checkpoint says about the family that wrote it."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


class UnsupportedStage(RuntimeError):
    """A family was asked for a stage it does not implement. Fail closed:
    nothing downstream should guess how to adapt another family's checkpoint."""


@dataclass(frozen=True)
class CheckpointIdentity:
    family: str
    version: int | None  # None: predates the header
    variant: str | None
    architecture: str | None  # the legacy identifier, when there is one
    declared: bool  # False: resolved from a legacy architecture string


def payload_header(payload: Any) -> dict | None:
    """The explicit ``family`` header of a payload, or None for one that
    predates it. Every `pretraining.engine` run writes a header."""
    if isinstance(payload, dict) and isinstance(payload.get("family"), dict):
        header = payload["family"]
        missing = {"key", "version"} - set(header)
        if missing:
            raise ValueError(f"malformed family header, missing {sorted(missing)}")
        return header
    return None


def payload_architecture(payload: Any) -> str | None:
    """A legacy payload's architecture string, wherever its era kept it."""
    if not isinstance(payload, dict):
        return None
    metadata = payload.get("metadata")
    if isinstance(metadata, dict) and metadata.get("architecture"):
        return str(metadata["architecture"])
    return str(payload["architecture"]) if payload.get("architecture") else None
