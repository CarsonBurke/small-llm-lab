"""One record per model family: where its stages live and how to recognize it.

The catalog imports nothing heavy. A family's code is imported only when one of
its stages is requested, so listing families or resolving a checkpoint needs no
torch and no fla.

A family key is a checkpoint invariant, so keys are never renamed in place;
add a new key instead. ``status``:

* ``active``: new work may start here.
* ``historical``: readable lineage. Its trainers stay runnable from their own
  files but are frozen, and new work should not extend them.
* ``retired``: its artifacts were deliberately removed or its results refuted.
  New runs refuse to start from it.
"""

from __future__ import annotations

from dataclasses import dataclass
from importlib import import_module
from typing import Any

from families.checkpoint import CheckpointIdentity, UnsupportedStage, payload_architecture, payload_header


def _load(path: str) -> Any:
    module, _, attribute = path.partition(":")
    return getattr(import_module(module), attribute)


@dataclass(frozen=True)
class Family:
    key: str
    status: str
    summary: str
    doc: str
    atom: str  # what one model position consumes: "byte", "gpt2", "custom"
    # "module:attribute" of a zero-argument factory for the stage's interface.
    pretrain_entry: str | None = None
    posttrain_entry: str | None = None
    # Frozen standalone trainers, for families predating the shared engine.
    trainers: tuple[str, ...] = ()
    # Legacy architecture strings, as `(prefix, substring)` pairs that must both
    # match; the first family in catalog order wins (see `architecture_family`).
    architecture_rules: tuple[tuple[str, str], ...] = ()
    base: str | None = None  # the family this one derives from

    def pretrain(self) -> Any:
        if self.pretrain_entry is None:
            hint = f"; its trainers: {', '.join(self.trainers)}" if self.trainers else ""
            raise UnsupportedStage(f"family {self.key!r} does not run on the shared pretraining engine{hint}")
        return _load(self.pretrain_entry)()

    def posttrain(self) -> Any:
        if self.posttrain_entry is None:
            raise UnsupportedStage(
                f"family {self.key!r} has no post-training adapter: post-training assumes a token action "
                "space, a trunk geometry and a rollout engine this family does not declare (see docs/families.md)"
            )
        return _load(self.posttrain_entry)()


FAMILIES: dict[str, Family] = {
    family.key: family
    for family in (
        # Catalog order decides architecture strings, and it mirrors the order
        # post-training has always tested them in: GDN-2, then KDA, then plain
        # nano. A substring alone is not enough: `bolmo_kda_nope_v1` contains
        # `_kda_` and is not a nanoGPT-mini.
        Family(
            key="gdn2",
            status="historical",
            summary="GDN-2 recurrent nanoGPT-mini mixers, which post-training has no backbone for",
            doc="pretraining/nanogpt_mini/FAMILY.md",
            atom="gpt2",
            architecture_rules=(("nanogpt_mini", "_gdn2_"),),
        ),
        Family(
            key="kda",
            status="active",
            summary="KDA8 GPT-2-vocab nanoGPT-mini: the canonical base and post-training lineage",
            doc="pretraining/nanogpt_mini/FAMILY.md",
            atom="gpt2",
            posttrain_entry="postraining.vapo.model.kda:KDAFamily",
            trainers=("pretraining/nanogpt_mini/nanogpt_mini_gpt2vocab_kda_3to1_pm_train.py",),
            architecture_rules=(("nanogpt_mini", "_kda_"),),
        ),
        Family(
            key="nano",
            status="historical",
            summary="Dense and tied-dot nanoGPT-mini backbones",
            doc="pretraining/nanogpt_mini/FAMILY.md",
            atom="gpt2",
            posttrain_entry="postraining.vapo.model.nano:NanoFamily",
            trainers=("pretraining/nanogpt_mini/nanogpt_mini_gpt2vocab_train.py",),
            architecture_rules=(("nanogpt_mini", ""),),
        ),
        Family(
            key="hbyte",
            status="active",
            summary="BLT-style hierarchical byte models (and their matched GPT-2 control) around KDA8",
            doc="pretraining/hbyte/FAMILY.md",
            atom="byte",
            pretrain_entry="pretraining.hbyte.family:HByteFamily",
            base="kda",
        ),
        Family(
            key="hnet",
            status="active",
            summary="H-Net dynamic chunking, v1 and the v2 readings, around KDA8",
            doc="pretraining/hnet/FAMILY.md",
            atom="byte",
            pretrain_entry="pretraining.hnet.family:HNetFamily",
            base="hbyte",
        ),
        Family(
            key="hnet3",
            status="active",
            summary="Causal HiT-HNet: rotary soft-chunk pooling, packed cu_seqlens trunk, and trie lexical readout",
            doc="pretraining/hnet3/FAMILY.md",
            atom="byte",
            pretrain_entry="pretraining.hnet3.family:HNet3Family",
            base="hnet",
        ),
        Family(
            key="minicpm5",
            status="active",
            summary="MiniCPM5 through Hugging Face, post-training only",
            doc="postraining/README.md",
            atom="custom",
            posttrain_entry="postraining.vapo.model.hf:MiniCPM5Family",
        ),
        Family(
            key="fresh_lejepa",
            status="historical",
            summary="Fresh LeJEPA token architectures and their energy-readout heads",
            doc="pretraining/fresh_lejepa/FAMILY.md",
            atom="custom",
            trainers=("pretraining/fresh_lejepa/fresh_lejepa_train.py",),
            architecture_rules=(("fresh_lejepa", ""), ("energy_readout_lejepa", "")),
        ),
        Family(
            key="byte_diffusion",
            status="historical",
            summary="Byte-native discrete diffusion and Byte-Duo experiments",
            doc="pretraining/byte_diffusion/FAMILY.md",
            atom="byte",
            trainers=("pretraining/byte_diffusion/training.py",),
        ),
    )
}


def get_family(key: str) -> Family:
    try:
        return FAMILIES[key]
    except KeyError:
        raise KeyError(f"unknown model family {key!r}; catalog: {', '.join(sorted(FAMILIES))}") from None


def list_families() -> tuple[str, ...]:
    return tuple(sorted(FAMILIES))


def architecture_family(architecture: str) -> Family:
    """The family of a legacy architecture string: the first in catalog order
    with a rule whose prefix and substring both match."""
    for family in FAMILIES.values():
        for prefix, substring in family.architecture_rules:
            if architecture.startswith(prefix) and substring in architecture:
                return family
    raise ValueError(f"no family claims architecture {architecture!r}")


def resolve_checkpoint(payload: Any) -> CheckpointIdentity:
    """The family of a checkpoint payload: its explicit header, or for one
    that predates headers, the catalog's reading of its architecture string."""
    architecture = payload_architecture(payload)
    header = payload_header(payload)
    if header is not None:
        family = get_family(header["key"])
        return CheckpointIdentity(family.key, int(header["version"]), header.get("variant"), architecture, True)
    if architecture is None:
        raise ValueError("checkpoint declares neither a family header nor an architecture")
    return CheckpointIdentity(architecture_family(architecture).key, None, None, architecture, False)
