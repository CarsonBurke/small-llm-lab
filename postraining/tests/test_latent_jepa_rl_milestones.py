"""``rl.main``'s ``--milestone-iters`` end to end on the CPU (a random
prototype-anchor parent on the fake corpus, the default recipe at a tiny
scale; a contract test, not evidence): milestones are written at exactly
the named iterations with the iteration's weights, load through the RL
checkpoint loaders, are never overwritten, survive resumes from every point
an attempt can stop at, and change nothing else a run writes.

Under the default ``--reward marginal`` the reward E[R | z] is never
constant within a group, so even a random parent moves at every pool."""

from __future__ import annotations

import json
from dataclasses import asdict
from operator import itemgetter
from types import SimpleNamespace

import pytest
import torch

from postraining.latent_jepa import rl as R
from postraining.latent_jepa import q_credit_probe, sigma_probe, think_necessity
from postraining.latent_jepa.env import load_pretrained
from postraining.latent_jepa.model import LatentConfig, LatentModel
from postraining.latent_jepa.runs import Run, load_parent, publish_once, sha256_file
from postraining.tests.test_latent_jepa_text import SMALL, corpus, fake_corpus
from postraining.tests.test_latent_jepa_q_warmup_cuda import FakeTime
from postraining.tests.test_latent_jepa_unfreeze_cuda import Interrupted

ITERS = 4
POLICY = ("actor", "thought_std", "decoder", "value")


@pytest.fixture(autouse=True)
def cpu(monkeypatch):
    monkeypatch.setattr(R, "DEVICE", "cpu")
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a, **k: None)


@pytest.fixture(scope="module")
def parent(tmp_path_factory):
    """A pretraining-format checkpoint of a random latent model and its sidecar."""
    root = tmp_path_factory.mktemp("parent")
    data = corpus(fake_corpus(root / "c", modulus=3), slots=0)
    torch.manual_seed(0)
    cfg = LatentConfig(**{**SMALL, "max_len": 64})
    path = root / "final.pt"
    torch.save({"model": LatentModel(cfg).state_dict(),
                "contract": {"stage": "pretrain", "arm": "latent", "data": data.contract(), "config": asdict(cfg)}},
               path)
    path.with_name("final.pt.sha256").write_text(sha256_file(path) + "\n")
    return path


def rl(parent_path, run_dir, *flags, iters: int | None = ITERS):
    """The default recipe (q critic, NorMuon, encoder and decoder trained)
    on a fixed 4-batch plan; one dev bench at the end (and at 0), so the
    milestones before it are not bench iterations."""
    R.main(["--run-dir", str(run_dir), "--pretrain", str(parent_path), "--arm", "latent", "--estimator", "score",
            "--think-slots", "2", *(("--iters", str(iters)) if iters else ()), "--prompts", "3", "--group", "4", "--plan-size", "12",
            "--bench-every", "4", "--bench-samples", "4", "--outcome-per-module", "2", "--rollout-sample-every", "2",
            "--cull-drop", "1.0", *flags])


def load(path):
    return torch.load(path, map_location="cpu", weights_only=False)


def milestones(run_dir) -> list[str]:
    return sorted(p.name for p in run_dir.glob("milestone_iter*"))


def assert_policy_equal(a: dict, b: dict):
    for key in POLICY:
        assert a[key].keys() == b[key].keys()
        for name, value in a[key].items():
            assert torch.equal(value, b[key][name]), (key, name)


def as_final(final: dict) -> dict:
    """final.pt's policy under latest.pt's (and a milestone's) keys."""
    return {"actor": final["model"], **{k: final[k] for k in POLICY if k != "actor"}}


def train_rows(run_dir) -> list[dict]:
    """metrics.jsonl without its wall-clock tags."""
    rows = [json.loads(line) for line in (run_dir / "metrics.jsonl").read_text().splitlines()]
    return [{k: v for k, v in r.items() if not k.startswith("perf/")} for r in rows]


@pytest.fixture(scope="module")
def whole(parent, tmp_path_factory):
    """An uninterrupted run with milestones at 1 and 3 (no bench) and 4 (the
    last iteration's bench), under the CPU patches of ``cpu``."""
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(R, "DEVICE", "cpu")
        mp.setattr(torch.cuda, "synchronize", lambda *a, **k: None)
        run_dir = tmp_path_factory.mktemp("whole") / "run"
        rl(parent, run_dir, "--milestone-iters", "1,3,4")
    return run_dir


def test_milestones_hold_the_iterations_weights_and_load_as_rl_checkpoints(parent, whole, tmp_path):
    assert milestones(whole) == [f"milestone_iter{n}.pt{s}" for n in (1, 3, 4) for s in ("", ".sha256")]
    manifest = json.loads((whole / "manifest.json").read_text())
    final = load(whole / "final.pt")
    for n in (1, 3, 4):
        state, digest = load_parent(whole / f"milestone_iter{n}.pt")  # the sidecar matches
        assert state["schema"] == R.MILESTONE_SCHEMA and state["iter"] == state["step"] == n
        assert state["contract"] == manifest["contract"] and state["contract"]["sources"]
        assert not {"actor_opt", "matrix_opt", "value_opt", "value_matrix_opt", "replay", "rng"} & state.keys()
        assert state["culled"] is None and state["warmup"]["done"] and state["warmup"]["updates"] == 0
        # The default recipe trains the decoder, so its prototypes travel too.
        assert state["decoder"] is not None and state["thought_std"] is not None and state["value"] is not None
    # metrics.jsonl numbers iteration n's train row step n.
    assert [r["step"] for r in train_rows(whole) if r["kind"] == "train"] == [1, 2, 3, 4]
    # The last milestone is the run's final policy; the third is a 3-iteration run's.
    assert_policy_equal(load(whole / "milestone_iter4.pt"), as_final(final))
    rl(parent, tmp_path / "short", iters=3)
    assert_policy_equal(load(whole / "milestone_iter3.pt"), as_final(load(tmp_path / "short" / "final.pt")))
    # The RL checkpoint loaders read a milestone as they read latest.pt.
    pre = load_pretrained(parent, torch.device("cpu"), arm="latent")
    args = SimpleNamespace(checkpoint=str(whole / "milestone_iter3.pt"), pretrain=parent, plan_seed=0,
                           initial_std=None, think_slots=None)
    for actor, std, decoder, slots, iteration in (
            itemgetter(1, 2, 3, 4, 6)(sigma_probe.load(args, torch.device("cpu"))),
            itemgetter(0, 1, 2, 3, 5)(think_necessity.policy_at(pre, "m3", args.checkpoint, args, torch.device("cpu")))):
        assert slots == 2 and iteration == 3
        assert_policy_equal({"actor": actor.state_dict(), "thought_std": std.state_dict(),
                             "decoder": decoder.state_dict(), "value": {}},
                            load(whole / "milestone_iter3.pt") | {"value": {}})
    probe = q_credit_probe.load_probe(SimpleNamespace(checkpoint=whole / "milestone_iter3.pt", pretrain=parent,
                                                      plan_size=12, plan_prefix=None, offset=0, batches=1),
                                      torch.device("cpu"))
    assert probe.start == 3 and probe.warmup_batches == 0  # plan batch 3 is the first the run never saw
    assert_policy_equal({"actor": probe.actor.state_dict(), "thought_std": probe.std_head.state_dict(),
                         "decoder": probe.decoder.state_dict(), "value": probe.critic.state_dict()},
                        load(whole / "milestone_iter3.pt"))
    # A run that moved: the comparisons are not of the parent's weights.
    one, three = load(whole / "milestone_iter1.pt"), load(whole / "milestone_iter3.pt")
    assert not torch.equal(one["actor"]["mu_proj.out.weight"], three["actor"]["mu_proj.out.weight"])


def test_a_run_without_milestones_writes_the_same_outputs(parent, whole, tmp_path):
    rl(parent, tmp_path / "plain")
    plain = tmp_path / "plain"
    assert milestones(plain) == []
    assert_policy_equal(as_final(load(plain / "final.pt")), as_final(load(whole / "final.pt")))
    assert train_rows(plain) == train_rows(whole)
    for name in ("outcomes_dev_iter0.jsonl", "outcomes_dev_iter4.jsonl", "outcomes_sealed.jsonl", "samples.jsonl"):
        assert (plain / name).read_bytes() == (whole / name).read_bytes()
    # Output only: the flag is outside the contract.
    assert json.loads((plain / "manifest.json").read_text())["contract"] == \
        json.loads((whole / "manifest.json").read_text())["contract"]


def test_publish_never_overwrites(tmp_path):
    path = tmp_path / "f"
    publish_once(path, lambda f: f.write(b"first"))
    with pytest.raises(FileExistsError):
        publish_once(path, lambda f: f.write(b"second"))
    assert path.read_bytes() == b"first" and sorted(p.name for p in tmp_path.iterdir()) == ["f"]
    # The link is the publication: a file that appears while the temporary is written still wins.
    raced = tmp_path / "g"
    with pytest.raises(FileExistsError):
        publish_once(raced, lambda f: raced.write_bytes(b"other"))
    assert raced.read_bytes() == b"other" and not (tmp_path / ".g.tmp").exists()


def interrupt(monkeypatch, method: str, n: int, before: bool):
    """Stop the run in ``Run.<method>`` of milestone ``n``'s file, before or after it acts."""
    original = getattr(Run, method)

    def stop(self, *args):
        name = args[-1]
        if name.startswith(f"milestone_iter{n}.pt") and not before:
            original(self, *args)
        if name.startswith(f"milestone_iter{n}.pt"):
            raise Interrupted
        return original(self, *args)

    monkeypatch.setattr(Run, method, stop)
    return original


# Where an attempt can stop at milestone 3, and what the resume finds there.
STOPS = {"before_publish": ("publish", True), "after_publish": ("publish", False),
         "before_seal": ("seal", True)}


@pytest.mark.parametrize("stop", STOPS)
def test_a_resume_completes_its_milestones_and_ends_exactly(parent, whole, tmp_path, monkeypatch, stop):
    method, before = STOPS[stop]
    run_dir = tmp_path / "run"
    original = interrupt(monkeypatch, method, 3, before)
    with pytest.raises(Interrupted):
        rl(parent, run_dir, "--milestone-iters", "1,3,4")
    monkeypatch.setattr(Run, method, original)
    assert load(run_dir / "latest.pt")["iter"] == 3  # saved before the milestone
    assert (run_dir / "milestone_iter3.pt").exists() == (stop != "before_publish")
    assert (run_dir / "milestone_iter3.pt.sha256").exists() == (stop == "after_publish")
    rl(parent, run_dir, "--milestone-iters", "1,3,4")
    assert milestones(run_dir) == milestones(whole)
    for n in (1, 3, 4):
        load_parent(run_dir / f"milestone_iter{n}.pt")
        assert_policy_equal(load(run_dir / f"milestone_iter{n}.pt"), load(whole / f"milestone_iter{n}.pt"))
    assert_policy_equal(as_final(load(run_dir / "final.pt")), as_final(load(whole / "final.pt")))
    assert train_rows(run_dir) == train_rows(whole)


def test_a_resume_fails_on_a_milestone_it_did_not_write_or_cannot_write(parent, tmp_path, monkeypatch):
    run_dir = tmp_path / "run"
    original = interrupt(monkeypatch, "publish", 3, False)
    with pytest.raises(Interrupted):
        rl(parent, run_dir, "--milestone-iters", "1,3,4")
    monkeypatch.setattr(Run, "publish", original)
    # Resumed at 3: milestone 2 was never written and cannot be reconstructed.
    with pytest.raises(SystemExit, match="milestone 2 precedes the resume point 3"):
        rl(parent, run_dir, "--milestone-iters", "1,2,3,4")
    # A file past the resume point is not this run's: refused, and left as it was.
    foreign = run_dir / "milestone_iter4.pt"
    foreign.write_bytes(b"foreign")
    with pytest.raises(SystemExit, match="past the resume point 3 exists"):
        rl(parent, run_dir, "--milestone-iters", "1,3,4")
    assert foreign.read_bytes() == b"foreign"
    # A milestone at or before the resume point is checked before it is kept or sealed.
    one, sidecar = run_dir / "milestone_iter1.pt", run_dir / "milestone_iter1.pt.sha256"
    kept = one.read_bytes(), sidecar.read_bytes()
    foreign.unlink()
    three = (run_dir / "milestone_iter3.pt").read_bytes()
    for content, digest, match in ((b"foreign", None, "not a readable checkpoint"),
                                   (three, None, "not this run's milestone at iteration 1"),
                                   (kept[0], "0" * 64 + "\n", "does not match its recorded digest")):
        one.write_bytes(content)
        sidecar.unlink()
        if digest is not None:
            sidecar.write_text(digest)
        with pytest.raises(SystemExit, match=match):
            rl(parent, run_dir, "--milestone-iters", "1,3")
        one.write_bytes(kept[0])
        sidecar.write_bytes(kept[1])
    foreign.write_bytes(b"foreign")
    # Without milestone 4 in the list the run finishes; the list may change on resume.
    rl(parent, run_dir, "--milestone-iters", "1,3")
    assert foreign.read_bytes() == b"foreign" and load(run_dir / "final.pt")["iter"] == ITERS


@pytest.mark.parametrize("value", ["0", "3,2", "2,2", "-1,2", "a", "", "1,,2", "1.5"])
def test_milestone_lists_must_be_positive_strictly_increasing_integers(value, capsys):
    with pytest.raises(SystemExit):
        R.parse_args(["--run-dir", "r", "--pretrain", "p", "--arm", "latent", "--estimator", "score",
                      "--milestone-iters", value])
    assert "--milestone-iters" in capsys.readouterr().err


def test_milestones_lie_within_the_run(parent, tmp_path):
    base = ["--run-dir", "r", "--pretrain", "p", "--arm", "latent", "--estimator", "score"]
    assert R.parse_args(base + ["--milestone-iters", "1,5,250"]).milestone_iters == (1, 5, 250)
    assert R.parse_args(base).milestone_iters == ()
    with pytest.raises(SystemExit):
        R.parse_args(base + ["--iters", "4", "--milestone-iters", "5"])
    # Without --iters the plan's batch count bounds them, before the run directory exists.
    with pytest.raises(SystemExit, match="exceeds the run's 4 iterations"):
        R.main(["--run-dir", str(tmp_path / "run"), "--pretrain", str(parent), "--arm", "latent",
                "--estimator", "score", "--think-slots", "2", "--prompts", "3", "--group", "4", "--plan-size", "12",
                "--milestone-iters", "5"])
    assert not (tmp_path / "run").exists()


def test_a_cull_writes_its_milestone_once_even_across_a_crash(parent, tmp_path, monkeypatch):
    """A std-band cull (a band of 1: any move of the std stops the run) at
    a bench iteration: the milestone at the cull holds the culled weights,
    final.pt's, without that bench; one whose publication a crash cut short
    is written by the refused resume."""
    monkeypatch.setattr(R, "STD_BAND", 1.0)
    flags = ("--milestone-iters", "1,2,3,4", "--bench-every", "1")
    rl(parent, tmp_path / "whole", *flags)
    final = load(tmp_path / "whole" / "final.pt")
    culled = final["culled"]
    assert culled is not None and culled < ITERS
    assert milestones(tmp_path / "whole") == [f"milestone_iter{n}.pt{s}" for n in range(1, culled + 1)
                                              for s in ("", ".sha256")]
    at_cull = load(tmp_path / "whole" / f"milestone_iter{culled}.pt")
    assert at_cull["culled"] == at_cull["iter"] == culled
    assert_policy_equal(at_cull, as_final(final))
    assert not (tmp_path / "whole" / f"outcomes_dev_iter{culled}.jsonl").exists()

    original = interrupt(monkeypatch, "publish", culled, True)
    with pytest.raises(Interrupted):
        rl(parent, tmp_path / "split", *flags)
    monkeypatch.setattr(Run, "publish", original)
    assert not (tmp_path / "split" / f"milestone_iter{culled}.pt").exists()
    with pytest.raises(SystemExit, match=f"culled at iteration {culled}"):
        rl(parent, tmp_path / "split", *flags)
    load_parent(tmp_path / "split" / f"milestone_iter{culled}.pt")
    assert_policy_equal(load(tmp_path / "split" / f"milestone_iter{culled}.pt"), at_cull)


def test_milestones_after_a_critic_warmup_count_joint_iterations(parent, tmp_path, monkeypatch):
    """Under --q-warmup-seconds (a fake clock: 4 warmup updates) milestone N
    is joint iteration N, its warmup record places it on the plan; without
    --iters the warmup could leave a single joint iteration, so a later
    milestone is refused before the warmup runs."""
    monkeypatch.setattr(R, "time", FakeTime())
    warmup = ("--q-warmup-seconds", "7", "--plan-size", "24")
    with pytest.raises(SystemExit, match="the warmup may leave only 1 joint iterations"):
        rl(parent, tmp_path / "open", *warmup, "--milestone-iters", "2", iters=None)
    assert not [r for r in train_rows(tmp_path / "open") if r["kind"] == "q_warmup"]
    rl(parent, tmp_path / "run", *warmup, "--milestone-iters", "2,4")
    two = load_parent(tmp_path / "run" / "milestone_iter2.pt")[0]
    assert two["iter"] == two["step"] == 2 and two["warmup"]["done"] and two["warmup"]["updates"] == 4
    assert q_credit_probe.warmup_batches(two, 3) == 4
    assert_policy_equal(load(tmp_path / "run" / "milestone_iter4.pt"), as_final(load(tmp_path / "run" / "final.pt")))
