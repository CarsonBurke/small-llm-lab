"""The model-family catalog, shared by pretraining and post-training.

`python -m families` lists it; `docs/families.md` explains how to add one.
"""

from families.catalog import (
    FAMILIES,
    Family,
    architecture_family,
    get_family,
    list_families,
    resolve_checkpoint,
)
from families.checkpoint import CheckpointIdentity, UnsupportedStage

__all__ = [
    "FAMILIES",
    "CheckpointIdentity",
    "Family",
    "UnsupportedStage",
    "architecture_family",
    "get_family",
    "list_families",
    "resolve_checkpoint",
]
