"""Post-training's family resolution, class table, hooks and action contract."""

from __future__ import annotations

from importlib import import_module

import pytest
import torch

import families
from families import UnsupportedStage
from postraining import core, model_io
from postraining.kda_backbone import NanoKDABackbone
from postraining.nano_backbone import NanoGPTBackbone, NanoTiedDotBackbone
from postraining.vapo.model import ActionContract, ActionUnit, Capability, get_family, list_families
from postraining.vapo.model.kda import KDAFamily, KDATrunk
from postraining.vapo.model.nano import NanoFamily, NanoTrunk
from postraining.vapo.model.protocols import BYTE_ACTIONS, ModelFamily, TrunkGeometry

CPU = torch.device("cpu")
BASE_ARCHITECTURE = "nanogpt_mini_gpt2vocab_kda_kkkdkkkd_mixers_v3"
KDA_CONFIG = dict(
    vocab_size=32,
    num_layers=4,
    model_dim=128,
    mlp_hidden=192,
    delta_num_heads=2,
    delta_layer_indices=[0, 2],
    delta_attention_type="kda",
    delta_full_rank_gate=False,
    delta_mlp_on_delta=False,
    dense_attention_type="mha",
)

F = "pretraining.fresh_lejepa."
BASE = (F + "fresh_lejepa_train", "FreshLeJEPAGPT")
POPE = (F + "fresh_lejepa_train_v1_probe_shared_rms_pope", "FreshLeJEPASharedRMSV1PoPE")
RMS_PROJECTOR = (F + "fresh_lejepa_train_v1_probe_shared_rms_projector", "FreshLeJEPASharedRMSProjectorV1Probes")

# The `endswith` chain `load_model` held before the table, transcribed from it
# by hand as literal data. Do not derive this from the table.
OLD_CHAIN = {
    "additive_codebook_probes_v2": (F + "fresh_lejepa_train_v2", "FreshLeJEPAGPTV2"),
    "additive_codebook_dropout01_probes_v3": (F + "fresh_lejepa_train_v3", "FreshLeJEPAGPTV3"),
    "v2_sigreg_only_token_projector": (F + "fresh_lejepa_train_v2_sigreg_projector", "FreshLeJEPAV2SIGRegProjector"),
    "v2_shared_token_projector": (F + "fresh_lejepa_train_v2_shared_projector", "FreshLeJEPAV2SharedProjector"),
    "shared_bn_predproj_v1_large_probes": (
        F + "fresh_lejepa_train_v1_probe_shared_projector",
        "FreshLeJEPASharedProjectorV1Probes",
    ),
    "shared_rms_predproj_v1_large_probes": RMS_PROJECTOR,
    "v4_shared_rms_fp32_sigreg_dwide_learned_probes": (F + "fresh_lejepa_train_v4", "FreshLeJEPAV4"),
    "v4_predicted_only_probe": (F + "fresh_lejepa_train_v4_predicted_only", "FreshLeJEPAV4PredictedOnly"),
    "v4_predictor_dropout01": (F + "fresh_lejepa_train_v4_predictor_dropout", "FreshLeJEPAV4PredictorDropout"),
    "v5_shared_rms_paired_b128_prenorm_swiglu_probes": (F + "fresh_lejepa_train_v5_swiglu", "FreshLeJEPAV5SwiGLU"),
    "v5_prenorm_swiglu_predictor_dropout01_only": (
        F + "fresh_lejepa_train_v5_dropout_only",
        "FreshLeJEPAV5DropoutOnly",
    ),
    "v5_belief_only_no_dropout": (F + "fresh_lejepa_train_v5_belief_only", "FreshLeJEPAV5BeliefOnly"),
    "v5_rms_jedi_edm_token_target": (F + "fresh_lejepa_train_v5_jedi_denoising", "FreshLeJEPAV5JEDIDenoising"),
    "v9_action_conditioned_belief_transition_edm": (
        F + "fresh_lejepa_train_v9_belief_transition_jedi",
        "FreshLeJEPAV9BeliefTransition",
    ),
    "v6_belief_only_prenorm_swiglu_predictor_dropout01": (
        F + "fresh_lejepa_train_v6_belief_dropout",
        "FreshLeJEPAV6BeliefDropout",
    ),
    "v7_pre_predproj_belief_only_dropout01": (F + "fresh_lejepa_train_v7_preproj_belief", "FreshLeJEPAV7PreProjBelief"),
    "v8_shared_token_prenorm_swiglu_encoder": (F + "fresh_lejepa_train_v8_token_swiglu", "FreshLeJEPAV8TokenSwiGLU"),
    "v2_predicted_only_probe": (F + "fresh_lejepa_train_v2_predicted_only", "FreshLeJEPAV2PredictedOnly"),
    "rope_scratch_1k_control": RMS_PROJECTOR,
}
OLD_POPE_CHAIN = {
    "x_pope_distributional_kernel_mean_perdim_nosigreg_onepass_2k": (
        "energy_readout.fresh_lejepa_train_distributional_kernel_jepa",
        "DistributionalKernelLeJEPA",
    ),
    "x_pope_shared_point_energy_onepass_2k": (
        "energy_readout.fresh_lejepa_train_shared_point_energy",
        "SharedPointEnergyLeJEPA",
    ),
    "x_pope_unified_energy_barycenter_onepass_2k": (
        "energy_readout.fresh_lejepa_train_unified_energy_barycenter",
        "UnifiedEnergyBarycenterLeJEPA",
    ),
    "x_pope_jepa_owned_geometry_rbf_decoder_onepass_2k": (
        "energy_readout.fresh_lejepa_train_jepa_rbf_decoder",
        "GeometryPreservingRBFLeJEPA",
    ),
    "x_probes_pope_belief_attached_ce_onepass_2k": (
        F + "fresh_lejepa_train_v1_probe_shared_rms_pope_belief_attached",
        "FreshLeJEPASharedRMSV1PoPEBeliefAttachedCE",
    ),
    "x_probes_pope_attached_ce_scratch_2k": (
        F + "fresh_lejepa_train_v1_probe_shared_rms_pope_attached",
        "FreshLeJEPASharedRMSV1PoPEAttachedCE",
    ),
    "fresh_lejepa_shared_rms_v1_probes_pope_zero_fa4_scratch_2k": POPE,
}


@pytest.mark.parametrize(("suffix", "expected"), OLD_CHAIN.items())
def test_table_selects_the_old_chain_class_for_every_suffix(suffix, expected):
    assert model_io.fresh_model_class_path("fresh_lejepa_" + suffix) == expected
    assert model_io.fresh_model_class_path(suffix) == expected


@pytest.mark.parametrize(("architecture", "expected"), OLD_POPE_CHAIN.items())
def test_table_selects_the_old_pope_branch(architecture, expected):
    assert model_io.fresh_model_class_path(architecture) == expected


@pytest.mark.parametrize("suffix", OLD_CHAIN)
def test_pope_overrides_every_suffix_of_the_first_chain(suffix):
    assert model_io.fresh_model_class_path(f"fresh_lejepa_pope_{suffix}") == POPE


def test_an_unmatched_fresh_architecture_keeps_the_base_class():
    assert model_io.fresh_model_class_path("fresh_lejepa_attached_target_detached_probes_v1") == BASE


def test_table_rows_are_exactly_the_old_mapping():
    # Nothing was added, and the first-match order of the old chain survives.
    assert [row[0] for row in model_io._FRESH_CLASS_TABLE] == list(OLD_CHAIN)
    assert {row[0]: row[1:] for row in model_io._FRESH_CLASS_TABLE} == OLD_CHAIN


def test_every_table_class_exists():
    for module, name in (*OLD_CHAIN.values(), *OLD_POPE_CHAIN.values(), BASE, POPE):
        path = module.replace(".", "/") + ".py"
        with open(path) as source:
            assert f"class {name}" in source.read(), (module, name)


def test_importing_model_io_does_not_import_the_fresh_or_baseline_trainers():
    import subprocess
    import sys

    code = (
        "import sys, postraining.model_io;"
        "print([m for m in ('train_gpt', 'pretraining.fresh_lejepa.fresh_lejepa_train') if m in sys.modules])"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip().splitlines()[-1] == "[]"


# -- dispatch --------------------------------------------------------------


def _kda_payload(**extra) -> dict:
    backbone = NanoKDABackbone(**KDA_CONFIG)
    return {
        "model": backbone.state_dict(),
        "model_config": dict(KDA_CONFIG),
        "architecture": BASE_ARCHITECTURE,
        "train_seq_len": 1024,
        **extra,
    }


def _dense_payload(architecture: str, model_class=NanoGPTBackbone) -> dict:
    config = dict(vocab_size=32, num_layers=2, model_dim=128, mlp_hidden=64)
    return {
        "model": model_class(**config).state_dict(),
        "model_config": config,
        "architecture": architecture,
    }


def test_load_model_dispatches_on_the_family():
    assert isinstance(model_io.load_model("unused", CPU, _kda_payload()), NanoKDABackbone)
    assert type(model_io.load_model("unused", CPU, _dense_payload("nanogpt_mini_v1"))) is NanoGPTBackbone
    tied = _dense_payload("nanogpt_mini_tieddot_v1", NanoTiedDotBackbone)
    assert type(model_io.load_model("unused", CPU, tied)) is NanoTiedDotBackbone


def test_a_family_header_outranks_the_architecture_string():
    payload = _kda_payload(family={"key": "kda", "version": 1})
    assert isinstance(model_io.load_model("unused", CPU, payload), NanoKDABackbone)
    with pytest.raises(ValueError, match="declares no architecture"):
        model_io.load_model(
            "unused", CPU, {"family": {"key": "nano", "version": 1}, "model": {}, "model_config": {}}
        )


@pytest.mark.parametrize("key", ["hbyte", "hnet"])
def test_byte_family_checkpoints_fail_closed(key):
    payload = {"family": {"key": key, "version": 1, "variant": None}, "model": {}, "config": {}}
    with pytest.raises(UnsupportedStage, match="token action space"):
        model_io.load_model("unused", CPU, payload)


def test_a_byte_header_outranks_a_kda_architecture_string():
    payload = _kda_payload(family={"key": "hbyte", "version": 1})
    with pytest.raises(UnsupportedStage, match="token action space"):
        model_io.load_model("unused", CPU, payload)


def test_a_headerless_config_payload_is_not_read_as_fresh_lejepa():
    # The pre-engine hbyte trainer saved exactly this layout.
    payload = {"model": {}, "config": {"atom": "byte"}, "step": 1, "manifest": {}}
    with pytest.raises(UnsupportedStage, match="predates the family header"):
        model_io.load_model("unused", CPU, payload)


def test_a_family_with_no_loader_is_refused():
    payload = {"family": {"key": "minicpm5", "version": 1}, "model": {}}
    with pytest.raises(UnsupportedStage, match="no checkpoint loader"):
        model_io.load_model("unused", CPU, payload)


@pytest.mark.parametrize("architecture", ["bolmo_kda_nope_v1", "celf_byte_v1", "cwm_v1"])
def test_an_unclaimed_architecture_no_longer_reaches_fresh_lejepa(architecture):
    payload = {"model": {}, "model_config": {}, "architecture": architecture}
    with pytest.raises(ValueError, match="no family claims"):
        model_io.load_model("unused", CPU, payload)


def test_gdn2_refusal_is_unchanged():
    payload = {"model": {}, "model_config": {}, "architecture": "nanogpt_mini_gpt2vocab_gdn2_3to1_pm_v1"}
    with pytest.raises(NotImplementedError, match="GDN-2"):
        model_io.load_model("unused", CPU, payload)


@pytest.mark.parametrize(
    ("architecture", "expected"),
    [
        (BASE_ARCHITECTURE, "kda"),
        ("nanogpt_mini_kda8_kkkdkkkd", "nano"),
        ("nanogpt_mini_gpt2vocab_v1", "nano"),
        ("nanogpt_mini_gpt2vocab_gdn2_kda_erase_v1", "gdn2"),
    ],
)
def test_the_catalog_names_a_loader_that_builds_what_the_rules_say(architecture, expected):
    key = families.architecture_family(architecture).key
    assert key == expected
    assert key in model_io._FAMILY_LOADERS


# -- families --------------------------------------------------------------


def test_registry_and_catalog_agree_on_every_family():
    posttrain = {key for key, family in families.FAMILIES.items() if family.posttrain_entry}
    assert set(list_families()) == posttrain
    for key, family in families.FAMILIES.items():
        if family.posttrain_entry:
            registered, cataloged = get_family(key), family.posttrain()
            assert type(registered) is type(cataloged) and registered.key == cataloged.key == key
        else:
            with pytest.raises(UnsupportedStage):
                family.posttrain()
            with pytest.raises(UnsupportedStage):
                get_family(key)


def test_every_shipped_family_declares_token_actions():
    for key in list_families():
        family = get_family(key)
        assert family.action_contract.unit is ActionUnit.TOKEN
        family.require_token_actions()


def test_kda_and_nano_declare_the_registered_control_symbols():
    for family in (NanoFamily(), KDAFamily()):
        symbols = family.action_contract.control_symbols
        assert {core.THINK_OPEN, core.THINK_CLOSE, core.ANSWER_OPEN, core.ANSWER_CLOSE} <= set(symbols)


def test_action_contract_gate():
    with pytest.raises(UnsupportedStage, match="acts in bytes"):
        BYTE_ACTIONS.require_token_actions("hnet")

    class ByteFamily(ModelFamily):
        key = "byte_fixture"
        action_contract = BYTE_ACTIONS

        def build_tokenizer(self, **options):
            raise AssertionError

        def build_actor_trunk(self, *, device, **options):
            raise AssertionError

        def build_critic_trunk(self, *, device, actor, **options):
            raise AssertionError

        def build_rollout_engine(self, **options):
            self.require_token_actions()
            raise AssertionError

    with pytest.raises(UnsupportedStage, match="acts in bytes"):
        ByteFamily().build_rollout_engine()

    class Undeclared(ModelFamily):
        key = "undeclared"

    with pytest.raises(TypeError):
        Undeclared()


def test_kda_family_builds_kda_trunks_and_refuses_nano_checkpoints():
    trunk = KDAFamily().build_actor_trunk(device=CPU, payload=_kda_payload())
    assert type(trunk) is KDATrunk and trunk.family == trunk.identity()["family"] == "kda"
    assert all(parameter.requires_grad for parameter in trunk.parameters())
    critic = KDAFamily().build_critic_trunk(device=CPU, actor=trunk)
    assert type(critic) is KDATrunk and critic.module is not trunk.module
    with pytest.raises(ValueError, match="given a nano checkpoint"):
        KDAFamily().build_actor_trunk(device=CPU, payload=_dense_payload("nanogpt_mini_v1"))
    with pytest.raises(ValueError, match="given a kda checkpoint"):
        NanoFamily().build_actor_trunk(device=CPU, payload=_kda_payload())
    nano_trunk = NanoFamily().build_actor_trunk(device=CPU, payload=_dense_payload("nanogpt_mini_v1"))
    with pytest.raises(TypeError, match="kda critic"):
        KDAFamily().build_critic_trunk(device=CPU, actor=nano_trunk)


# -- the geometry that used to read blocks[0] --------------------------------


def _kda_trunk(indices: list[int], layers: int) -> KDATrunk:
    config = dict(KDA_CONFIG, num_layers=layers, delta_layer_indices=indices)
    backbone = NanoKDABackbone(**config)
    backbone.model_config = config
    backbone.architecture = BASE_ARCHITECTURE
    return KDATrunk(backbone, pad_token_id=0)


@pytest.mark.parametrize(
    ("indices", "layers"),
    [([0, 1, 2], 4), ([1, 2, 3], 4), ([0, 2], 4), ([1, 3], 4), ([0, 1, 2, 4, 5, 6], 8)],
)
def test_kv_bytes_match_the_real_dense_layers_for_any_mixer_layout(indices, layers):
    trunk = _kda_trunk(indices, layers)
    geometry = trunk.geometry
    assert geometry.num_layers == layers and geometry.num_kv_layers == layers - len(indices)
    caches = trunk.module.make_generation_cache(2, 50, CPU, torch.bfloat16)
    kv_bytes = sum(t.numel() * t.element_size() for layer in caches if len(layer) == 2 for t in layer)
    assert geometry.kv_cache_bytes(batch_size=2, cache_length=50) == kv_bytes
    assert Capability.PAGED_KV_CACHE not in trunk.capabilities
    assert Capability.RECURRENT_DECODE_STATE in trunk.capabilities
    assert Capability.TOKEN_ACTIONS in trunk.capabilities


def test_a_fully_recurrent_trunk_reports_no_kv_state():
    trunk = _kda_trunk([0, 1], 2)
    geometry = trunk.geometry
    assert (geometry.num_kv_layers, geometry.num_key_value_heads, geometry.head_dim) == (0, 0, 0)
    with pytest.raises(ValueError, match="no attention KV cache"):
        geometry.kv_cache_bytes(batch_size=1, cache_length=1)


def test_the_kv_engine_refuses_a_recurrent_trunk_at_construction():
    with pytest.raises(RuntimeError, match="kda trunk lacks: paged_kv_cache"):
        KDAFamily().build_rollout_engine(trunk=_kda_trunk([0, 1, 2], 4), batch_size=1, cache_length=8, stop_ids=[1])


def test_geometry_keeps_kv_layers_and_heads_together():
    assert TrunkGeometry(8, 8, 2, 0, 0, 0).num_kv_layers == 0
    assert TrunkGeometry(8, 8, 2, 2, 4, 0).num_kv_layers == 2
    with pytest.raises(ValueError, match="travel together"):
        TrunkGeometry(8, 8, 2, 2, 4, 0, num_kv_layers=0)
    with pytest.raises(ValueError, match="within the trunk"):
        TrunkGeometry(8, 8, 2, 2, 4, 0, num_kv_layers=3)


# -- hooks -----------------------------------------------------------------


def test_kda_hooks_describe_exactly_the_old_string_checks():
    backbone = NanoKDABackbone(**KDA_CONFIG)
    assert backbone.replay_compiles_fullgraph is False
    expected_conv = [
        conv.weight
        for block in backbone.blocks
        if block.use_kda
        for conv in (block.attn.q_conv1d, block.attn.k_conv1d, block.attn.v_conv1d)
    ]
    expected_decay = [
        parameter for block in backbone.blocks if block.use_kda for parameter in (block.attn.A_log, block.attn.dt_bias)
    ]
    # Order is part of the contract: exact resume restores optimizer state by position.
    assert list(map(id, backbone.adamw_matrix_parameters())) == list(map(id, expected_conv))
    assert list(map(id, backbone.decay_parameters())) == list(map(id, expected_decay))
    assert backbone.readout_matrix is backbone.proj.weight


def test_dense_nano_hooks_are_inert():
    backbone = NanoGPTBackbone(vocab_size=32, num_layers=2, model_dim=128, mlp_hidden=64)
    assert backbone.replay_compiles_fullgraph is True
    assert backbone.adamw_matrix_parameters() == backbone.decay_parameters() == []
    assert backbone.freeze_moe_routing_() == 0 and backbone.dense_critic_spec() is None
    assert len(backbone.kv_blocks()) == len(backbone.blocks)
    tied = NanoTiedDotBackbone(vocab_size=32, num_layers=2, model_dim=128, mlp_hidden=64)
    assert getattr(tied, "readout_matrix", None) is None


def test_dense_critic_spec_reproduces_the_trainer_rule():
    backbone = NanoKDABackbone(**KDA_CONFIG)
    backbone.model_config = dict(KDA_CONFIG)
    backbone.architecture = BASE_ARCHITECTURE
    assert backbone.dense_critic_spec() is None
    backbone.model_config["moe_num_experts"] = 4
    backbone.architecture = BASE_ARCHITECTURE + "_stable_latentmoe_v1"
    assert backbone.dense_critic_spec() == (
        {"moe_num_experts": 0, "moe_layer_indices": []},
        BASE_ARCHITECTURE + "_dense_critic",
    )


@pytest.mark.parametrize(
    ("architecture", "provenance", "kind"),
    [
        (BASE_ARCHITECTURE, None, "gpt2"),
        (BASE_ARCHITECTURE, {"kind": "gpt2"}, "gpt2"),
        (BASE_ARCHITECTURE, {"kind": "toast_tst"}, "toast_tst"),
        ("nanogpt_mini_v1", None, "sentencepiece"),
        ("nanogpt_mini_v1", {"kind": "gpt2"}, "sentencepiece"),
    ],
)
def test_tokenizer_kind_preserves_the_old_rule(architecture, provenance, kind):
    assert core.checkpoint_tokenizer_kind(architecture, provenance) == kind


def test_tokenizer_kind_refuses_an_unknown_provenance():
    with pytest.raises(ValueError, match="unsupported checkpoint tokenizer kind"):
        core.checkpoint_tokenizer_kind(BASE_ARCHITECTURE, {"kind": "bytes"})


def test_contract_and_module_exports_stay_importable():
    assert isinstance(BYTE_ACTIONS, ActionContract)
    assert import_module("postraining.vapo.model.hf").MiniCPM5Family().key == "minicpm5"
    assert issubclass(KDATrunk, NanoTrunk) and issubclass(KDAFamily, NanoFamily)
