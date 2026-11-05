"""What a pretraining family provides to the shared training loop.

A family owns its model, flags, evaluation and diagnostics; the loop owns the
protocol every family is compared under (matched data, optimizer recipe,
speedrun clock, run directory, metric stream, checkpoint header).
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

from torch import Tensor, nn


@dataclass
class DataPlan:
    """The stream a run trains on and what its bytes are worth."""

    stream: Any  # ``next_batch() -> (inputs, targets)`` on the GPU
    identity: dict  # hashes and paths, for the manifest
    validation: dict
    byte_lut: Tensor | None = None  # bytes per atom, for token families


@dataclass(frozen=True)
class Partition:
    """Parameters that a family, not the block types, classifies."""

    lookup: list[nn.Parameter]
    head: list[nn.Parameter]
    lr_scale: Any = None  # ``name -> multiplier`` or None


@runtime_checkable
class PretrainFamily(Protocol):
    key: str
    # A family's own schema version: bump it when a config field's meaning or
    # a state-dict name changes, and refuse older payloads in `load`.
    version: int

    def add_arguments(self, parser: argparse.ArgumentParser) -> None:
        """Family flags. Must include the protocol defaults it overrides."""

    def finalize_args(self, args: argparse.Namespace) -> None:
        """Fill atom-dependent protocol defaults (row length, batch shape)."""

    def config(self, args: argparse.Namespace) -> Any:
        """The frozen dataclass that fully determines the architecture."""

    def build(self, config: Any) -> nn.Module:
        """A model whose ``(inputs, targets)`` call returns per-position NLL
        in nats and an optional per-position auxiliary loss, and which has
        ``aux_scale`` and ``last_stats``. The engine sets ``collect_stats`` before
        each step, and a model may skip ``last_stats`` when it is false."""

    def initialize(self, model: nn.Module, seed: int) -> None: ...

    def partition(self, model: nn.Module, args: argparse.Namespace) -> Partition: ...

    def compile(self, model: nn.Module) -> Any:
        """The callable the loop trains through."""

    def arrange_step(self, model: nn.Module, inputs: Tensor, targets: Tensor, microbatch: int) -> tuple[Tensor, Tensor, list[dict]]:
        """A step's rows in the order the loop splits them into microbatches,
        and keyword arguments for each microbatch's call. Which row goes where
        must not change the step's gradient."""

    def data(self, args: argparse.Namespace) -> DataPlan: ...

    def prepare_eval(self, model: nn.Module, args: argparse.Namespace) -> Any:
        """Panels and everything `evaluate` needs, built once."""

    def evaluate(
        self, compiled: Any, model: nn.Module, panels: Any, args: argparse.Namespace, diagnostics: bool, final: bool
    ) -> dict:
        """At least ``bpb``, on the family's primary held-out panel."""

    def parameter_report(self, model: nn.Module) -> dict[str, int]: ...

    def flops_per_atom(self, model: nn.Module, config: Any) -> dict[str, float]: ...

    def component_timing(self, model: nn.Module, inputs: Tensor, targets: Tensor) -> dict: ...
