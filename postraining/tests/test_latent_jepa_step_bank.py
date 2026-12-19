import numpy as np
import pytest
import torch
import pandas as pd

from postraining.latent_jepa.build_step_bank import build, is_table_holdout, steps_of
from postraining.latent_jepa.chain_ceiling import parse
from postraining.latent_jepa.text import Episodes, Ragged


def test_steps_follow_the_reduction_with_gold_earlier_results():
    assert steps_of(parse("-5 + (7 + 3 - (8 + -5))")) == [("7 + 3", "10", "+"), ("8 + -5", "3", "+"), ("10 - 3", "7", "-"), ("-5 + 7", "2", "+")]


def test_bank_drops_heldout_identities_and_the_table_holdout():
    frame = pd.DataFrame({"module": ["arithmetic__add_sub_multiple"] * 2, "split": ["train", "dev"],
                          "question": ["1 + 2 + 30 + 400", "1 + 2"], "answer": ["433", "3"]})
    bank, counts = build(frame)
    assert "1 + 2" not in set(bank["question"])
    assert counts["dropped_heldout"] == 1
    assert not any(is_table_holdout(q) for q in bank["question"])
    assert set(bank["module"]) == {"step__+"}


def test_concat_keeps_rows_addressable():
    a = Ragged.from_lists([[1, 2], [3]])
    b = Ragged.from_lists([[4], [5, 6, 7]])
    both = Ragged.concat(a, b)
    assert both.take([0, 3]).flat.tolist() == [1, 2, 5, 6, 7]
    assert len(both) == 4
    assert np.array_equal(both.lengths, [2, 1, 1, 3])


def _direct_ridge(x, y, fit, folds):
    """The per-target, per-ridge, per-fold numpy solves ridge_reads replaced; its parity reference."""
    from postraining.latent_jepa.primitive_readout import RIDGES

    z = (x - x[fit].mean(0)) / (x[fit].std(0) + 1e-6)

    def solve(i, target, lam):
        a = z[i]
        return a.T @ np.linalg.solve(a @ a.T + lam * len(i) * np.eye(len(i)), target - target.mean()), target.mean()

    idx = np.flatnonzero(fit)
    scores = []
    for lam in RIDGES:
        err = 0.0
        for k in range(5):
            w, c = solve(idx[folds != k], y[idx[folds != k]], lam)
            err += np.square(z[idx[folds == k]] @ w + c - y[idx[folds == k]]).sum()
        scores.append(err)
    lam = RIDGES[int(np.argmin(scores))]
    w, c = solve(idx, y[idx], lam)
    pred, truth = z[~fit] @ w + c, y[~fit]
    return {"r2": 1 - np.square(pred - truth).sum() / np.square(truth - truth.mean()).sum(), "rounded": (np.round(pred) == truth).mean(), "ridge": lam}


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=[pytest.mark.gpu, pytest.mark.skipif(not torch.cuda.is_available(), reason="queue through mlq")])])
@pytest.mark.parametrize("shape", ["numeric", "low_rank", "noise"])
def test_ridge_reads_match_the_direct_solves(device, shape):
    from postraining.latent_jepa.primitive_readout import ridge_reads

    rng = np.random.default_rng(0)
    a, b = (v.ravel() for v in np.meshgrid(np.arange(-9, 10.0), np.arange(-9, 10.0)))
    if shape == "noise":
        x = rng.normal(size=(361, 128))
    else:
        x = np.maximum(np.stack([a, b], 1) @ rng.normal(size=(2, 128)) + rng.normal(size=128) * 3, 0)
        if shape == "numeric":
            x = x + .3 * rng.normal(size=x.shape)
    y = np.stack([a, b, a + b, a * b, rng.permutation(a * b)], 1)
    fit = rng.random(361) > .2
    reads = ridge_reads(torch.as_tensor(x, device=device), torch.as_tensor(y, device=device), torch.as_tensor(fit, device=device), np.random.default_rng(7))
    folds = np.random.default_rng(7).permutation(fit.sum()) % 5
    for t, read in enumerate(reads):
        direct = _direct_ridge(x, y[:, t], fit, folds)
        assert read["ridge"] == direct["ridge"]
        assert read["rounded"] == pytest.approx(direct["rounded"], abs=1e-12)
        assert read["r2"] == pytest.approx(direct["r2"], abs=1e-8)


def test_ridge_reads_find_a_planted_linear_code_and_not_a_product_of_it():
    from postraining.latent_jepa.primitive_readout import ridge_reads

    rng = np.random.default_rng(0)
    a, b = (v.ravel() for v in np.meshgrid(np.arange(-9, 10.0), np.arange(-9, 10.0)))
    x = torch.as_tensor(np.stack([a, b], 1) @ rng.normal(size=(2, 64)) + .01 * rng.normal(size=(361, 64)))
    fit = torch.as_tensor(rng.random(361) > .2)
    linear, product = ridge_reads(x, torch.as_tensor(np.stack([a + b, a * b], 1)), fit, rng)
    assert linear["rounded"] > .9
    assert product["r2"] < .2


def test_the_package_caps_host_threads_before_numpy_loads():
    import subprocess
    import sys

    code = ("import os\nfor k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'): os.environ.pop(k, None)\n"
            "import postraining\nimport numpy, torch\n"
            "from postraining.latent_jepa.telemetry import thread_count\n"
            "print(torch.get_num_threads(), thread_count())")
    intra, threads = map(int, subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout.split())
    assert intra == 2
    assert threads <= 4


def test_host_stage_records_its_block():
    from postraining.latent_jepa.telemetry import host_stage

    record = {}
    with host_stage(record, "x"):
        sum(range(100000))
    assert record["x"]["wall_s"] > 0 and record["x"]["cpu_s"] > 0 and record["x"]["peak_threads"] >= 1
