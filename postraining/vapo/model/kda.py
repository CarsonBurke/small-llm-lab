"""KDA family: nanoGPT-mini with Kimi Delta Attention mixers.

The canonical post-training lineage. It shares the nano post-training interface
and differs in what that interface reports: its decode caches are heterogeneous
per layer, so only the dense layers count as KV state, and its checkpoints are
refused by :class:`~postraining.vapo.model.nano.NanoFamily`.
"""

from __future__ import annotations

from postraining.vapo.model.nano import NanoFamily, NanoTrunk
from postraining.vapo.model.registry import register_family


class KDATrunk(NanoTrunk):
    """Adapter over a ``NanoKDABackbone``."""

    @property
    def family(self) -> str:
        return "kda"


class KDAFamily(NanoFamily):
    """Loads a pretrained KDA checkpoint and its matching tokenizer.

    The tokenizer, actor, and critic builders are inherited unchanged. The
    rollout engine is too, and it refuses a trunk with recurrent layers because
    the trunk does not claim the cache that engine needs.
    """

    key = "kda"
    trunk_type = KDATrunk


register_family(KDAFamily.key, KDAFamily)


__all__ = ["KDAFamily", "KDATrunk"]
