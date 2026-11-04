"""Construct and load post-training models from any family's checkpoint.

`load_model` reads the checkpoint's family through `families.resolve_checkpoint`
and dispatches on it. A family with no loader here fails closed, rather than
falling through to another family's constructor.
"""

from __future__ import annotations

from collections.abc import Callable
from contextlib import contextmanager, nullcontext
from importlib import import_module
from pathlib import Path

import torch
from torch import nn

from families import UnsupportedStage, get_family, resolve_checkpoint
from families.checkpoint import CheckpointIdentity, payload_architecture, payload_header
from postraining.vapo.model.protocols import BYTE_ACTIONS


@contextmanager
def _pope_construction():
    """Reproduce the pretraining monkeypatches PoPE construction depends on.

    The PoPE block is instantiated through ``baseline.CausalSelfAttention``,
    and ``delta_c`` must join the control-tensor patterns so the fp32 restore
    treats phase offsets exactly as pretraining did.
    """
    import train_gpt as baseline
    from pretraining.fresh_lejepa import fresh_lejepa_train_v1_probe_shared_rms_pope as pope

    if pope.PolarCausalSelfAttention.position_mode != "pope":
        raise ValueError(
            "loading a PoPE checkpoint requires FRESH_POSITION_MODE=pope "
            f"(got {pope.PolarCausalSelfAttention.position_mode!r})"
        )
    original_attention = baseline.CausalSelfAttention
    original_patterns = baseline.CONTROL_TENSOR_NAME_PATTERNS
    baseline.CausalSelfAttention = pope.PolarCausalSelfAttention
    baseline.CONTROL_TENSOR_NAME_PATTERNS = original_patterns + ("delta_c",)
    try:
        yield
    finally:
        baseline.CausalSelfAttention = original_attention
        baseline.CONTROL_TENSOR_NAME_PATTERNS = original_patterns


DEFAULT_MODEL_CONFIG = {
    "vocab_size": 1024,
    "num_layers": 9,
    "model_dim": 512,
    "num_heads": 8,
    "num_kv_heads": 4,
    "mlp_mult": 2,
    "tie_embeddings": True,
    "tied_embed_init_std": 0.005,
    "logit_softcap": 30.0,
    "rope_base": 10000.0,
    "qk_gain_init": 1.5,
}


def _checkpoint_train_context(payload) -> int:
    """Read pretraining context from current and legacy payload layouts."""
    if not isinstance(payload, dict):
        return 1024
    if "train_seq_len" in payload:
        return int(payload["train_seq_len"])
    metadata = payload.get("metadata", {})
    optimizer = metadata.get("optimizer", {}) if isinstance(metadata, dict) else {}
    return int(optimizer.get("train_seq_len", 1024))


def _refuse_gdn2(architecture: str | None, payload, device: torch.device):
    raise NotImplementedError(
        f"{architecture} requires a GDN-2 recurrent backbone; only the "
        "plain-KDA and dense nano architectures are implemented"
    )


def _load_kda_model(architecture: str | None, payload, device: torch.device):
    """Construct and strict-load a KDA-mixer nanogpt-mini backbone."""
    from postraining.kda_backbone import NanoKDABackbone

    # KDA checkpoints always carry their full model_config (mixer layout,
    # head count, gate rank); there is no sensible default to fall back
    # on, so a payload without one is refused rather than guessed at.
    if not (isinstance(payload, dict) and "model_config" in payload):
        raise ValueError(
            f"{architecture} checkpoint payload lacks model_config; "
            "cannot reconstruct the KDA mixer layout"
        )
    return _strict_load_nano(
        NanoKDABackbone, dict(payload["model_config"]), architecture, payload, device
    )


def _load_nano_model(architecture: str | None, payload, device: torch.device):
    """Construct and strict-load a dense or tied-dot nanogpt-mini backbone.

    The nano branch never merges the fresh DEFAULT_MODEL_CONFIG — the two
    architectures share no constructor signature.
    """
    from postraining.nano_backbone import (
        NANO_DEFAULT_MODEL_CONFIG,
        NanoGPTBackbone,
        NanoTiedDotBackbone,
    )

    config = dict(NANO_DEFAULT_MODEL_CONFIG)
    if isinstance(payload, dict) and "model_config" in payload:
        config.update(payload["model_config"])
    tied = architecture is not None and "tieddot" in architecture
    model_class = NanoTiedDotBackbone if tied else NanoGPTBackbone
    return _strict_load_nano(model_class, config, architecture, payload, device)


def _strict_load_nano(
    model_class: type[nn.Module],
    config: dict,
    architecture: str | None,
    payload,
    device: torch.device,
):
    """All parameters are frozen (the trainer re-enables what it trains); there
    are no probes to unfreeze."""
    if architecture is None:
        # Every downstream self-description reads this string.
        raise ValueError(f"{model_class.__name__} checkpoint declares no architecture")
    model = model_class(**config).to(device)
    model.model_config = config
    model.architecture = architecture
    # RoPE positions seen in pretraining bound the usable RL context: the
    # half-truncate rotary has no extrapolation. Old checkpoints predate the
    # field and were all trained on 1024-token windows.
    model.train_context_tokens = _checkpoint_train_context(payload)
    state = payload["model"] if isinstance(payload, dict) and "model" in payload else payload
    # The checkpoint stores a bf16 embedding; the backbone keeps fp32 masters
    # (bf16 -> fp32 is value-exact, and load_state_dict casts on copy).
    model.load_state_dict(state, strict=True)
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model


_FRESH_MODULE = "pretraining.fresh_lejepa."
_FRESH_DEFAULT_CLASS = (_FRESH_MODULE + "fresh_lejepa_train", "FreshLeJEPAGPT")
# (architecture suffix, module, class), first match wins.
_FRESH_CLASS_TABLE: tuple[tuple[str, str, str], ...] = tuple(
    (suffix, _FRESH_MODULE + module, name)
    for suffix, module, name in (
        ("additive_codebook_probes_v2", "fresh_lejepa_train_v2", "FreshLeJEPAGPTV2"),
        ("additive_codebook_dropout01_probes_v3", "fresh_lejepa_train_v3", "FreshLeJEPAGPTV3"),
        ("v2_sigreg_only_token_projector", "fresh_lejepa_train_v2_sigreg_projector", "FreshLeJEPAV2SIGRegProjector"),
        ("v2_shared_token_projector", "fresh_lejepa_train_v2_shared_projector", "FreshLeJEPAV2SharedProjector"),
        (
            "shared_bn_predproj_v1_large_probes",
            "fresh_lejepa_train_v1_probe_shared_projector",
            "FreshLeJEPASharedProjectorV1Probes",
        ),
        (
            "shared_rms_predproj_v1_large_probes",
            "fresh_lejepa_train_v1_probe_shared_rms_projector",
            "FreshLeJEPASharedRMSProjectorV1Probes",
        ),
        ("v4_shared_rms_fp32_sigreg_dwide_learned_probes", "fresh_lejepa_train_v4", "FreshLeJEPAV4"),
        ("v4_predicted_only_probe", "fresh_lejepa_train_v4_predicted_only", "FreshLeJEPAV4PredictedOnly"),
        ("v4_predictor_dropout01", "fresh_lejepa_train_v4_predictor_dropout", "FreshLeJEPAV4PredictorDropout"),
        ("v5_shared_rms_paired_b128_prenorm_swiglu_probes", "fresh_lejepa_train_v5_swiglu", "FreshLeJEPAV5SwiGLU"),
        ("v5_prenorm_swiglu_predictor_dropout01_only", "fresh_lejepa_train_v5_dropout_only", "FreshLeJEPAV5DropoutOnly"),
        ("v5_belief_only_no_dropout", "fresh_lejepa_train_v5_belief_only", "FreshLeJEPAV5BeliefOnly"),
        ("v5_rms_jedi_edm_token_target", "fresh_lejepa_train_v5_jedi_denoising", "FreshLeJEPAV5JEDIDenoising"),
        (
            "v9_action_conditioned_belief_transition_edm",
            "fresh_lejepa_train_v9_belief_transition_jedi",
            "FreshLeJEPAV9BeliefTransition",
        ),
        (
            "v6_belief_only_prenorm_swiglu_predictor_dropout01",
            "fresh_lejepa_train_v6_belief_dropout",
            "FreshLeJEPAV6BeliefDropout",
        ),
        ("v7_pre_predproj_belief_only_dropout01", "fresh_lejepa_train_v7_preproj_belief", "FreshLeJEPAV7PreProjBelief"),
        ("v8_shared_token_prenorm_swiglu_encoder", "fresh_lejepa_train_v8_token_swiglu", "FreshLeJEPAV8TokenSwiGLU"),
        ("v2_predicted_only_probe", "fresh_lejepa_train_v2_predicted_only", "FreshLeJEPAV2PredictedOnly"),
        (
            "rope_scratch_1k_control",
            "fresh_lejepa_train_v1_probe_shared_rms_projector",
            "FreshLeJEPASharedRMSProjectorV1Probes",
        ),
    )
)
# An architecture containing ``_pope_`` reads only this table: a suffix from the
# one above does not select its class.
_POPE_CLASS_TABLE: tuple[tuple[str, str, str], ...] = (
    (
        "distributional_kernel_mean_perdim_nosigreg_onepass_2k",
        "energy_readout.fresh_lejepa_train_distributional_kernel_jepa",
        "DistributionalKernelLeJEPA",
    ),
    (
        "pope_shared_point_energy_onepass_2k",
        "energy_readout.fresh_lejepa_train_shared_point_energy",
        "SharedPointEnergyLeJEPA",
    ),
    (
        "pope_unified_energy_barycenter_onepass_2k",
        "energy_readout.fresh_lejepa_train_unified_energy_barycenter",
        "UnifiedEnergyBarycenterLeJEPA",
    ),
    (
        "pope_jepa_owned_geometry_rbf_decoder_onepass_2k",
        "energy_readout.fresh_lejepa_train_jepa_rbf_decoder",
        "GeometryPreservingRBFLeJEPA",
    ),
    (
        "probes_pope_belief_attached_ce_onepass_2k",
        _FRESH_MODULE + "fresh_lejepa_train_v1_probe_shared_rms_pope_belief_attached",
        "FreshLeJEPASharedRMSV1PoPEBeliefAttachedCE",
    ),
    (
        "probes_pope_attached_ce_scratch_2k",
        _FRESH_MODULE + "fresh_lejepa_train_v1_probe_shared_rms_pope_attached",
        "FreshLeJEPASharedRMSV1PoPEAttachedCE",
    ),
)
_POPE_DEFAULT_CLASS = (
    _FRESH_MODULE + "fresh_lejepa_train_v1_probe_shared_rms_pope",
    "FreshLeJEPASharedRMSV1PoPE",
)


def fresh_model_class_path(architecture: str) -> tuple[str, str]:
    """``(module, class)`` of a Fresh-LeJEPA architecture, importing neither."""
    pope = "_pope_" in architecture
    table = _POPE_CLASS_TABLE if pope else _FRESH_CLASS_TABLE
    for suffix, module, name in table:
        if architecture.endswith(suffix):
            return module, name
    return _POPE_DEFAULT_CLASS if pope else _FRESH_DEFAULT_CLASS


def _load_fresh_model(_: str | None, payload, device: torch.device):
    from pretraining.fresh_lejepa.fresh_lejepa_train import EXPERIMENT_ARCHITECTURE

    config = dict(DEFAULT_MODEL_CONFIG)
    architecture = EXPERIMENT_ARCHITECTURE
    if isinstance(payload, dict) and "metadata" in payload:
        config.update(payload["metadata"]["model"])
        architecture = payload["metadata"].get("architecture", architecture)
    elif isinstance(payload, dict) and "model_config" in payload:
        config.update(payload["model_config"])
        architecture = payload.get("architecture", architecture)
    architecture = architecture or EXPERIMENT_ARCHITECTURE
    module, class_name = fresh_model_class_path(architecture)
    model_class = getattr(import_module(module), class_name)
    if class_name == "DistributionalKernelLeJEPA":
        state = (
            payload["model"]
            if isinstance(payload, dict) and "model" in payload
            else payload
        )
        frequency = None
        if isinstance(state, dict):
            frequency = next(
                (
                    value
                    for key, value in state.items()
                    if key.endswith(".kernel_frequencies_q16")
                ),
                None,
            )
        if torch.is_tensor(frequency):
            config["kernel_features"] = 2 * int(frequency.shape[0])
    construction = _pope_construction() if "_pope_" in architecture else nullcontext()
    with construction:
        # Pretraining trains fp32 master weights and lets autocast (or
        # CastedLinear) drop precision per-op; a whole-body bf16 cast is NOT
        # equivalent — measured +0.32 val BPB on the PoPE 2k checkpoint
        # (phase math and norms are precision-sensitive) — so the loaded
        # model keeps the checkpoint's fp32 masters.
        model = model_class(**config).to(device)
        model.model_config = config
        model.architecture = architecture
        model.train_context_tokens = _checkpoint_train_context(payload)
    state = payload["model"] if isinstance(payload, dict) and "model" in payload else payload
    model.load_state_dict(state, strict=True)
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    if hasattr(model, "policy_probe"):
        for parameter in model.policy_probe.parameters():
            parameter.requires_grad_(True)
    if hasattr(model, "critic_probe"):
        for parameter in model.critic_probe.parameters():
            parameter.requires_grad_(True)
    if hasattr(model.blocks[-1], "rbf_token_bias"):
        for name, parameter in model.blocks[-1].named_parameters():
            if name.startswith("rbf_"):
                parameter.requires_grad_(True)
    if hasattr(model.blocks[-1], "energy_bias"):
        for name, parameter in model.blocks[-1].named_parameters():
            if name.startswith("energy_"):
                parameter.requires_grad_(True)
    return model




# Every family `load_model` can construct. One without an entry here fails closed.
_FAMILY_LOADERS: dict[str, Callable[[str | None, object, torch.device], nn.Module]] = {
    "gdn2": _refuse_gdn2,
    "kda": _load_kda_model,
    "nano": _load_nano_model,
    "fresh_lejepa": _load_fresh_model,
}


def _checkpoint_identity(payload) -> CheckpointIdentity:
    """`families.resolve_checkpoint`, plus the one family older than any label.

    A payload naming neither a family nor an architecture is a Fresh-LeJEPA
    state dict from before payloads carried metadata, unless it holds the
    ``config`` a pre-header byte family saved beside its weights.
    """
    if payload_header(payload) is not None or payload_architecture(payload) is not None:
        return resolve_checkpoint(payload)
    if isinstance(payload, dict) and "model" in payload and "config" in payload:
        raise UnsupportedStage(
            "checkpoint holds a config but declares no family or architecture: it predates "
            "the family header and cannot be identified, so it cannot enter post-training"
        )
    return CheckpointIdentity("fresh_lejepa", None, None, None, False)


def load_model(
    checkpoint: str | Path, device: torch.device, payload: dict | None = None
) -> nn.Module:
    if payload is None:
        payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    identity = _checkpoint_identity(payload)
    family = get_family(identity.family)
    if family.atom == "byte":
        BYTE_ACTIONS.require_token_actions(family.key)
    loader = _FAMILY_LOADERS.get(family.key)
    if loader is None:
        raise UnsupportedStage(
            f"family {family.key!r} has no checkpoint loader in postraining.model_io; "
            f"its post-training entry is {family.posttrain_entry!r}"
        )
    return loader(identity.architecture, payload, device)


def fresh_trunk(
    reference,
    device: torch.device,
    *,
    model_config_overrides: dict | None = None,
    architecture_suffix: str = "",
    architecture_override: str | None = None,
):
    """A fresh, randomly initialized, fully trainable instance of a loaded
    model's architecture — same class and config, none of its weights.

    ``model_config_overrides`` supports deliberately simpler auxiliary trunks
    such as a dense critic behind a LatentMoE policy.  The effective config is
    retained on the object so manifests and checkpoints describe the critic
    that was actually constructed. ``architecture_override`` supplies the
    corresponding self-description when a suffix alone would be misleading.
    """
    construction = (
        _pope_construction() if "_pope_" in reference.architecture else nullcontext()
    )
    model_config = dict(reference.model_config)
    if model_config_overrides:
        model_config.update(model_config_overrides)
    with construction:
        model = type(reference)(**model_config).to(device)
    model.model_config = model_config
    model.architecture = (
        architecture_override
        if architecture_override is not None
        else reference.architecture + architecture_suffix
    )
    return model


def copy_trunk(reference, device: torch.device):
    """An independent, fully trainable copy of a loaded model's current weights.

    Same class, config and values as ``reference``, but every parameter and
    buffer owns its own storage (``load_state_dict`` copies into the fresh
    instance), so optimizer steps on the copy never reach the reference.
    """
    model = fresh_trunk(reference, device)
    model.load_state_dict(reference.state_dict(), strict=True)
    return model
