"""``q_credit_probe`` on CUDA against a run of the default recipe (a tiny
prototype-anchor model; a contract test, not evidence): the replayed
rollout reproduces the free run, the action derivatives d = dG/d eps match
central finite differences of the return through the whole causal
rollout, and the probe runs end to end."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
import torch

from postraining.latent_jepa.marginal import expected_exact_match
from postraining.latent_jepa.action_derivatives import REPLAY_TOLERANCE, action_derivatives, replay
from postraining.latent_jepa.q_credit_probe import load_probe, main, probe_batch
from postraining.latent_jepa.rl import latent_policy
from postraining.tests.test_latent_jepa_unfreeze_cuda import parent  # noqa: F401 (the fixture)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="the probe runs on CUDA")
PLAN = 24  # the fixture corpus holds 27 eligible train questions


@pytest.fixture(scope="module")
def run(parent, tmp_path_factory):  # noqa: F811
    """Two iterations of the default recipe; its latest.pt (iteration 2)
    leaves the plan's later batches unseen."""
    from postraining.latent_jepa.rl import main as rl_main

    path, _ = parent
    run_dir = tmp_path_factory.mktemp("run") / "run"
    rl_main(["--run-dir", str(run_dir), "--pretrain", str(path), "--arm", "latent", "--estimator", "score",
             "--prompts", "4", "--group", "4", "--plan-size", str(PLAN), "--iters", "2", "--bench-every", "2",
             "--bench-samples", "4", "--outcome-per-module", "2", "--rollout-sample-every", "2", "--cull-drop", "1.0"])
    return path, run_dir / "latest.pt"


def test_action_derivatives_match_finite_differences(run):
    pretrain, checkpoint = run
    torch.backends.cuda.matmul.allow_tf32 = False
    args = SimpleNamespace(checkpoint=checkpoint, pretrain=pretrain, plan_size=PLAN, plan_prefix=None, offset=0,
                           batches=4)
    pr = load_probe(args, torch.device("cuda"))
    ro, g, lattice = probe_batch(pr, pr.start, 0)
    d, check = action_derivatives(pr.actor, pr.std_head, pr.decoder, ro, lattice)
    assert all(check[key] <= tol for key, tol in REPLAY_TOLERANCE.items()), check
    actions, _, eps, valid = ro.actions()
    assert d.abs().sum() > 0 and d[~valid].eq(0).all()

    def returns(noise):
        """G of the free run drawn with ``noise``: the causal fixed point
        z = mu(z_<t) + sigma(z_<t) noise, exact after the sequence length."""
        z = actions.clone()
        for _ in range(z.shape[1] + 1):
            mu, std = latent_policy(pr.actor, pr.std_head, replay(ro, z))
            z = mu + std * noise
        return expected_exact_match(pr.decoder(replay(ro, z).latents).float().log_softmax(-1), ro.valid, lattice)

    with torch.no_grad():
        torch.testing.assert_close(returns(eps.float()), g, rtol=0, atol=1e-5)
    think = torch.zeros_like(valid)
    think[:, :ro.think] = True
    # Each region on its own: the answer slots' derivatives must not hide the thoughts'.
    for seed, (region, mask) in enumerate((("all", valid), ("think", valid & think), ("answer", valid & ~think))):
        with torch.no_grad():
            delta = torch.randn(eps.shape, device=eps.device, generator=torch.Generator(eps.device).manual_seed(seed))
            delta = delta * mask[..., None]
            step = 3e-3
            fd = (returns(eps + step * delta) - returns(eps - step * delta)) / (2 * step)
        exact = (d * delta).sum((1, 2)).double()
        assert exact.abs().max() > 0, region
        torch.testing.assert_close(fd, exact, rtol=3e-2, atol=1e-2 * float(exact.abs().max()), msg=region)
    # Every thought and answer slot moves the return somewhere in the batch.
    assert (d.abs().sum((0, 2)) > 0).all()


def test_probe_runs_end_to_end(run, tmp_path):
    pretrain, checkpoint = run
    out = tmp_path / "probe"
    main(["--checkpoint", str(checkpoint), "--pretrain", str(pretrain), "--plan-size", str(PLAN), "--out", str(out),
          "--batches", "3", "--blocks", "3", "--capacity-batches", "2"])
    result = json.loads((out / "probe.json").read_text())
    assert result["schema"] == "q_credit_probe/v2" and result["blocks"] == 3
    assert result["plan_batches"] == [2, 5]
    assert result["replay"]["adjoint_change"] == 0 and result["replay"]["replay_residual_eps"] < 1e-2
    entry = result["gradient_actor"]["return"]
    assert entry["snr_batch"] == entry["snr"]  # one batch per block
    assert not (out / "probe.json.tmp").exists()
    signal = result["signal"]
    assert signal["first_thought"]["prompts"] == 8 and signal["poincare"]["derivative_energy"] > 0
    assert signal["stein_check"]["columns"] > 0
    for key in ("action_r2_q1_x", "action_r2_q2_x", "action_r2_qmlp_x", "action_r2_q1_x_within", "d_r2_u_x",
                "action_r2_u_x_over_v_x"):
        assert key in result["capacity"] and f"{key}_se" in result["capacity"], key
    with pytest.raises(FileExistsError):  # a new directory each time
        main(["--checkpoint", str(checkpoint), "--pretrain", str(pretrain), "--plan-size", str(PLAN), "--out",
              str(out), "--batches", "3", "--blocks", "3", "--capacity-batches", "2"])
    assert len((out / "batches.jsonl").read_text().splitlines()) == 3
