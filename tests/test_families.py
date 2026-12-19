"""The family catalog and the snapshot submitter (no GPU, no torch needed)."""

from __future__ import annotations

import json
import subprocess
import sys
from importlib import import_module
from pathlib import Path

import pytest

from families import (
    FAMILIES,
    UnsupportedStage,
    architecture_family,
    get_family,
    list_families,
    resolve_checkpoint,
)

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
import snapshot_submit  # noqa: E402

BASE_ARCHITECTURE = "nanogpt_mini_gpt2vocab_kda_kkkdkkkd_mixers_v3"


def test_importing_the_catalog_pulls_no_heavy_dependency():
    code = "import sys, families; print([m for m in ('torch', 'fla', 'transformers') if m in sys.modules])"
    out = subprocess.run([sys.executable, "-c", code], cwd=REPO, capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "[]"


@pytest.mark.parametrize("key", sorted(FAMILIES))
def test_every_catalog_entry_names_real_code_and_docs(key):
    family = FAMILIES[key]
    assert family.key == key and key == key.lower()
    assert family.status in {"active", "historical", "retired"}
    assert (REPO / family.doc).exists()
    for trainer in family.trainers:
        assert (REPO / trainer).exists(), trainer
    for entry in (family.pretrain_entry, family.posttrain_entry):
        if entry:
            module, _, attribute = entry.partition(":")
            assert (REPO / (module.replace(".", "/") + ".py")).exists(), entry
            source = (REPO / (module.replace(".", "/") + ".py")).read_text()
            assert f"class {attribute}" in source or f"{attribute} =" in source, entry
    if family.base:
        assert family.base in FAMILIES


@pytest.mark.parametrize(
    ("architecture", "key"),
    [
        (BASE_ARCHITECTURE, "kda"),
        ("nanogpt_mini_gpt2vocab_kda_3to1_pm_v1", "kda"),
        ("nanogpt_mini_gpt2vocab_kda_kkkdkkkd_nope_mixers_v3", "kda"),
        ("nanogpt_mini_gpt2vocab_kda_dblock6_kkkdkkkdkkkdkkkdkkkdkkkd_mixers_v1", "kda"),
        # The critic trunks the trainer derives keep their family.
        (BASE_ARCHITECTURE + "_stable_latentmoe_v1", "kda"),
        (BASE_ARCHITECTURE + "_dense_critic", "kda"),
        # model_io's test is the `_kda_` substring, so this has always loaded as dense.
        ("nanogpt_mini_kda8_kkkdkkkd", "nano"),
        ("nanogpt_mini_v1", "nano"),
        ("nanogpt_mini_gpt2vocab_v1", "nano"),
        ("nanogpt_mini_tieddot_v1", "nano"),
        # GDN-2 is tested first, so it wins over a KDA substring too.
        ("nanogpt_mini_gpt2vocab_gdn2_3to1_pm_v1", "gdn2"),
        ("nanogpt_mini_gpt2vocab_gdn2_kda_erase_v1", "gdn2"),
        ("fresh_lejepa_v4_predictor_dropout01", "fresh_lejepa"),
        ("energy_readout_lejepa_pope_shared_point_energy_onepass_2k", "fresh_lejepa"),
    ],
)
def test_architecture_rules_decide_the_family(architecture, key):
    assert architecture_family(architecture).key == key


@pytest.mark.parametrize("architecture", ["gpt5", "bolmo_kda_nope_v1", "celf_byte_v1", "kda_nanogpt_mini"])
def test_unclaimed_architectures_are_refused(architecture):
    # `bolmo_kda_nope_v1` is real, on disk, and contains `_kda_`; it is not a nanoGPT-mini.
    with pytest.raises(ValueError, match="no family"):
        architecture_family(architecture)


def test_checkpoints_resolve_by_header_then_by_legacy_string():
    declared = resolve_checkpoint({"family": {"key": "hnet", "version": 1, "variant": "v2_self"}})
    assert (declared.family, declared.version, declared.variant, declared.declared) == ("hnet", 1, "v2_self", True)
    legacy = resolve_checkpoint({"architecture": BASE_ARCHITECTURE, "model": {}})
    assert (legacy.family, legacy.version, legacy.declared) == ("kda", None, False)
    nested = resolve_checkpoint({"metadata": {"architecture": "fresh_lejepa_v2_predicted_only_probe"}})
    assert nested.family == "fresh_lejepa"
    with pytest.raises(ValueError, match="neither"):
        resolve_checkpoint({"model": {}})
    with pytest.raises(ValueError, match="malformed"):
        resolve_checkpoint({"family": {"variant": "x"}})
    with pytest.raises(KeyError, match="unknown model family"):
        resolve_checkpoint({"family": {"key": "gpt5", "version": 1}})


def test_the_real_base_checkpoint_resolves_to_kda():
    path = REPO / "logs/nanogpt_gpt2_kda8_kkkdkkkd_triton_mbs32_optimized_2k_final_model.pt"
    if not path.exists():
        pytest.skip("base checkpoint not present")
    torch = pytest.importorskip("torch")
    payload = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    assert resolve_checkpoint(payload).family == "kda"


def test_missing_stages_fail_closed():
    with pytest.raises(UnsupportedStage, match="no post-training adapter"):
        get_family("hnet").posttrain()
    with pytest.raises(UnsupportedStage, match="its trainers"):
        get_family("fresh_lejepa").pretrain()
    assert "hnet" in list_families()


def test_the_cli_lists_every_family():
    out = subprocess.run([sys.executable, "-m", "families"], cwd=REPO, capture_output=True, text=True, check=True).stdout
    for key in FAMILIES:
        assert key in out


# -- snapshots -------------------------------------------------------------


@pytest.fixture
def source_tree(tmp_path: Path) -> Path:
    root = tmp_path / "repo"
    root.mkdir()
    run = lambda *a: subprocess.run(["git", *a], cwd=root, check=True, capture_output=True)
    run("init", "-q")
    run("config", "user.email", "t@example.invalid")
    run("config", "user.name", "t")
    (root / ".gitignore").write_text("logs/\nignored.txt\n")
    (root / "module.py").write_text("VALUE = 1\n")
    (root / "tool.sh").write_text("#!/bin/sh\n")
    (root / "tool.sh").chmod(0o755)
    (root / "ignored.txt").write_text("nope\n")
    (root / "logs").mkdir()
    (root / "logs" / "run.txt").write_text("artifact\n")
    run("add", ".gitignore", "module.py", "tool.sh")
    run("commit", "-q", "-m", "init")
    (root / "untracked.py").write_text("NEW = 2\n")
    (root / ".claude").mkdir()
    (root / ".claude" / "state.json").write_text("{}\n")
    yield root
    # Read-only trees block pytest's temporary-directory cleanup.
    for path in tmp_path.rglob("*"):
        if not path.is_symlink():
            path.chmod(path.stat().st_mode | 0o700)


def test_snapshot_holds_source_only_read_only_and_links_artifacts(source_tree: Path, tmp_path: Path):
    snapshot = snapshot_submit.build_snapshot(source_tree, tmp_path / "store")
    assert (snapshot / "module.py").read_text() == "VALUE = 1\n"
    assert (snapshot / "untracked.py").exists()
    assert not (snapshot / "ignored.txt").exists() and not (snapshot / ".claude").exists()
    assert (snapshot / "logs").is_symlink() and (snapshot / "logs" / "run.txt").read_text() == "artifact\n"
    assert not (snapshot / "module.py").stat().st_mode & 0o200
    assert (snapshot / "tool.sh").stat().st_mode & 0o100
    meta = json.loads((snapshot / "SNAPSHOT.json").read_text())
    assert meta["digest"].startswith(snapshot.name) and meta["git_dirty"] is True
    snapshot_submit.verify_snapshot(snapshot)
    with pytest.raises(PermissionError):
        (snapshot / "module.py").write_text("VALUE = 2\n")


def test_snapshot_is_content_addressed(source_tree: Path, tmp_path: Path):
    store = tmp_path / "store"
    first = snapshot_submit.build_snapshot(source_tree, store)
    # A new artifact is not a code change.
    (source_tree / "logs" / "other.txt").write_text("more\n")
    assert snapshot_submit.build_snapshot(source_tree, store) == first
    # A code change is a new snapshot, and the old one still has the old code.
    (source_tree / "module.py").write_text("VALUE = 2\n")
    second = snapshot_submit.build_snapshot(source_tree, store)
    assert second != first
    assert (first / "module.py").read_text() == "VALUE = 1\n"
    assert (second / "module.py").read_text() == "VALUE = 2\n"


def test_tampering_is_detected(source_tree: Path, tmp_path: Path):
    snapshot = snapshot_submit.build_snapshot(source_tree, tmp_path / "store")
    target = snapshot / "module.py"
    target.chmod(0o644)
    target.write_text("VALUE = 3\n")
    with pytest.raises(RuntimeError, match="was modified"):
        snapshot_submit.verify_snapshot(snapshot)


def test_snapshot_runs_python_from_its_own_copy(source_tree: Path, tmp_path: Path):
    snapshot = snapshot_submit.build_snapshot(source_tree, tmp_path / "store")
    (source_tree / "module.py").write_text("VALUE = 99\n")
    out = subprocess.run(
        [sys.executable, "-B", "-c", "import module; print(module.VALUE)"],
        cwd=snapshot, capture_output=True, text=True, check=True,
    ).stdout
    assert out.strip() == "1"


def test_post_training_provenance_archives_a_snapshot_with_its_own_identity(source_tree: Path, tmp_path: Path):
    pytest.importorskip("torch")
    from postraining.provenance import capture_source_provenance

    # Snapshots live in an ignored directory of the checkout, where git lists nothing.
    (source_tree / ".gitignore").write_text("logs/\nignored.txt\n.snapshots/\n")
    subprocess.run(["git", "add", ".gitignore"], cwd=source_tree, check=True)
    snapshot = snapshot_submit.build_snapshot(source_tree, source_tree / ".snapshots")
    meta = json.loads((snapshot / "SNAPSHOT.json").read_text())
    subprocess.run(["git", "commit", "-qm", "later"], cwd=source_tree, check=True)
    metadata = capture_source_provenance(tmp_path / "run" / "provenance", snapshot)
    assert metadata["source_file_count"] == meta["files"] - 1  # .sh, .py, .py; no .gitignore
    assert metadata["git_head"] == meta["git_head"]
    assert metadata["git_status"] == meta["git_status"] and metadata["source_snapshot"] == meta["digest"]


def test_the_submit_command_is_one_at_a_time_from_the_snapshot():
    args, command = snapshot_submit.parse_args(["--name", "x", "--after-success", "7", "--", "python", "-m", "y"])
    built = snapshot_submit.mlq_command(Path("/snap"), args.name, args.passthrough, command)
    assert built == [
        "mlq", "submit", "--name", "x", "--cwd", "/snap", "--max-parallel-runs", "1",
        "--after-success", "7", "--", "python", "-m", "y",
    ]


def test_no_family_imports_at_catalog_load():
    # Entry modules import only when a stage is requested.
    module = import_module("families.catalog")
    assert not hasattr(module, "torch")


def test_sealed_protocols_find_their_snapshots_in_the_archive():
    from postraining.latent_jepa.frozen_paths import recorded_path

    assert recorded_path("/elsewhere/x") == Path("/elsewhere/x")
    assert recorded_path("/old/repo/.worktrees/a/b") == REPO / "archive/worktree_era/a/b"
    protocol = json.loads((REPO / "docs/latent_jepa/latent_jepa_saved_replay_protocol_v3_20261026.json").read_text())
    snapshot = recorded_path(protocol["source_snapshot"]["path"])
    if not snapshot.exists():
        pytest.skip("worktree-era archive not present")
    assert snapshot_submit.hashlib.sha256((snapshot / "snapshot.json").read_bytes()).hexdigest() == protocol["source_snapshot"]["manifest_sha256"]
