"""Metadata reconstruction tests; no neural model or GPU is executed."""
import importlib.util
import os
from pathlib import Path
import subprocess
import sys

import pytest
import torch


SPEC = importlib.util.spec_from_file_location("saved_replay", Path(__file__).parents[2]/"scripts/diagnose_latent_jepa_saved_replay.py")
replay = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(replay)


def fixture():
    bank = {"mean": torch.tensor([.2, -.5]), "z0": torch.tensor([.3, -.6]),
            "measurement": torch.arange(4*5*2, dtype=torch.float32).reshape(4,5,2)/100}
    prefix = {"t": 1, "wrong": "wrong", "directions": {}}
    for family in ("action", "mean"):
        prefix["directions"][family] = {
            "gold": {"vector": [3.,4.], "norm": 5.},
            "wrong": {"vector": [0.,2.], "norm": 2.},
            "random": {"vector": [.6,.7], "norm": 1.}}
    protocol = {"measurement_continuations": 4, "scale": .05,
                "max_batch_rows": 64, "radii": [.005,.01,.02,.2]}
    return bank, prefix, protocol


def test_raw_goal_gradients_and_saved_random_unit_have_distinct_contracts():
    _, prefix, _ = fixture()
    units = replay.saved_units(prefix, "mean", "cpu")
    torch.testing.assert_close(units["gold"], torch.tensor([.6,.8]))
    torch.testing.assert_close(units["random"], torch.tensor([.6,.7]))
    assert float(units["random"].norm()) != pytest.approx(1.)


def test_first_original_chunk_has_baseline_then_exact_direction_radius_sign_order():
    bank, prefix, protocol = fixture()
    actions, origin, _, descriptors = replay.reconstruct_chunk(bank, prefix, protocol, "cpu", "full_then_slice")
    assert actions.shape == (64,2) and len(descriptors) == 16
    assert descriptors[0] == {"direction":"baseline", "radius":0., "sign":0}
    assert descriptors[1] == {"direction":"gold", "radius":.005, "sign":-1}
    assert descriptors[8] == {"direction":"gold", "radius":.2, "sign":1}
    assert descriptors[15] == {"direction":"wrong", "radius":.2, "sign":-1}
    torch.testing.assert_close(actions[:4], origin)
    torch.testing.assert_close(actions[4:8], origin-.005*torch.tensor([.6,.8]))


def test_transfer_variants_have_equal_cpu_values_without_hiding_strides():
    bank, prefix, protocol = fixture()
    _, full_eps = replay.reconstruct_origin(bank, prefix, protocol["scale"], "cpu", "full_then_slice")
    assert full_eps.stride() == (10,1)
    full, _, _, _ = replay.reconstruct_chunk(bank,prefix,protocol,"cpu","full_then_slice")
    sliced, _, _, _ = replay.reconstruct_chunk(bank,prefix,protocol,"cpu","slice_then_transfer")
    assert torch.equal(full,sliced)
    assert replay.tensor_metadata(full_eps)["stride"] == [10,1]


def test_missing_wrong_event_changes_original_condition_order_explicitly():
    bank,prefix,protocol=fixture()
    prefix["wrong"]=None
    del prefix["directions"]["mean"]["wrong"]
    _,_,_,descriptors=replay.reconstruct_chunk(bank,prefix,protocol,"cpu","full_then_slice")
    assert descriptors[9]["direction"] == "random"
    assert not any(item["direction"]=="wrong" for item in descriptors)


def test_origin_identity_records_storage_layout_and_exact_values():
    bank,prefix,protocol=fixture()
    record=replay.assert_origin_identity(bank,prefix,protocol["scale"],"cpu")
    assert record["origin_equal"] and record["eps_equal"]
    assert record["full_eps"]["device"] == "cpu"
    assert record["full_eps"]["storage_offset"] == 2


def test_boundary_gold_vjp_preserves_full_population_and_grad_enabled_forward():
    class AlgebraicEngine:
        @staticmethod
        def critic_query(actions, caches, positions, mask, targets):
            assert actions.requires_grad and torch.is_grad_enabled()
            assert actions.shape == (8,2)
            q=actions[:,0].sigmoid()
            return torch.stack([q.log(),(1-q).log()],-1)
    actions=torch.arange(16,dtype=torch.float32).reshape(8,2)/10
    state={"prompt_length":1,"t":0,"valid":torch.ones(1,1,dtype=torch.bool),"critic_caches":[]}
    targets=torch.zeros(2,1,dtype=torch.long)
    forward,_,none=replay.query_boundary(AlgebraicEngine(),state,actions,targets,2,"forward")
    result,_,gradient=replay.query_boundary(AlgebraicEngine(),state,actions,targets,2,"gold_vjp")
    assert torch.equal(forward,result) and none is None
    expected=torch.zeros(2,2)
    q=actions[:2,0].sigmoid()
    expected[:,0]=q*(1-q)
    torch.testing.assert_close(gradient,expected)


def test_external_cache_import_bootstrap_leaves_run_directory_fresh(tmp_path):
    directory=tmp_path/"run"
    cache=tmp_path/"compiler_cache"
    environment={**os.environ,"TORCHINDUCTOR_CACHE_DIR":str(cache)}
    # Import the actual entry point, including its compiler-related imports;
    # never invoke main, instantiate a model or execute a compiled function.
    subprocess.run([sys.executable,"-c",
                    "import runpy,sys; runpy.run_path(sys.argv[1],run_name='import_probe')",
                    str(Path(replay.__file__).resolve())],env=environment,check=True,
                   capture_output=True,text=True)
    assert not directory.exists()


def test_compiler_cache_is_external_and_archived_sources_are_portable(tmp_path,monkeypatch):
    directory=tmp_path/"run"
    cache=tmp_path/"compiler_cache"
    monkeypatch.setenv("TORCHINDUCTOR_CACHE_DIR",str(cache))
    assert replay.compiler_cache_root(directory)==cache
    (cache/"nested").mkdir(parents=True)
    (cache/"nested/kernel.py").write_text("# generated source\n")
    (cache/"binary.so").write_bytes(b"compiler binary")
    directory.mkdir()
    sources=replay.copy_compiled_sources(directory,cache)
    assert list(sources)==["compiled_sources/nested/kernel.py"]
    assert (directory/"compiled_sources/nested/kernel.py").read_text()=="# generated source\n"
    assert not (directory/"compiled_sources/binary.so").exists()
    monkeypatch.setenv("TORCHINDUCTOR_CACHE_DIR",str(directory/"compile_cache"))
    with pytest.raises(ValueError,match="outside"):
        replay.compiler_cache_root(directory)
    monkeypatch.setenv("TORCHINDUCTOR_CACHE_DIR",str(tmp_path))
    with pytest.raises(ValueError,match="disjoint"):
        replay.compiler_cache_root(directory)
