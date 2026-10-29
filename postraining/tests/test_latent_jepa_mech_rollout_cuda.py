"""``mech_rollout.think_rollout`` on the real parent model (CUDA; submit with
mlq). The intervention rollout with no intervention, or with an intervention
that changes nothing, must be ``env.rollout``'s deterministic run exactly; a
layer-0 residual patch must be the same as feeding the shifted thought."""

from __future__ import annotations

import os
from argparse import Namespace
from pathlib import Path

import numpy as np
import pytest
import torch

from postraining.latent_jepa.env import TextEnv, load_pretrained
from postraining.latent_jepa.mech_rollout import THOUGHT, PathPlan, think_rollout
from postraining.latent_jepa.runs import main_checkout
from postraining.latent_jepa.think_necessity import policy_at

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA; submit with mlq")
PRETRAIN = Path("postraining/runs/ljepa_bpe_latent_w3_v11recipe_90k_v1_20261026/final.pt")
SLOTS = 8


@pytest.fixture(scope="module")
def setup():
    # A frozen snapshot is not a git checkout: the job names the checkpoint.
    path = Path(os.environ["LJEPA_PRETRAIN"]) if "LJEPA_PRETRAIN" in os.environ else main_checkout() / PRETRAIN
    if not path.exists():
        pytest.skip(f"{path} is not present")
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    pre = load_pretrained(path, device, arm="latent")
    actor, _, decoder, _, _, _, _ = policy_at(pre, "parent", "parent", Namespace(think_slots=SLOTS, initial_std=0.1),
                                              device)
    corpus = pre.env.corpus
    env = TextEnv(corpus, pre.env.max_answer, think=SLOTS)
    panel = corpus.splits["dev"].fitting_as_bytes(corpus.seq_len, SLOTS).panel(12, 0)
    return actor, decoder, env, panel


def run(setup, **kw):
    actor, decoder, env, panel = setup
    return think_rollout(actor, decoder, panel, slots=SLOTS, max_answer=env.max_answer, **kw)


def test_no_intervention_is_the_deterministic_run(setup):
    actor, decoder, env, panel = setup
    det = env.rollout(actor, decoder, panel)
    out = run(setup, record=True)
    assert out["answers"] == det.answers
    assert torch.equal(out["tokens"], det.tokens) and torch.equal(out["thought_means"], det.think_means)
    hor = torch.full((len(panel),), 3, device=out["tokens"].device)
    assert torch.equal(run(setup, horizon=hor)["valid"].sum(1), hor)


def test_null_interventions_change_nothing(setup):
    base = run(setup, record=True)
    for layer in range(6):
        out = run(setup, patches=[(layer, 4, lambda v: v + 0.0)])
        assert torch.equal(out["tokens"], base["tokens"])
    for mode in ("kv_all", "recurrence"):  # one key per slot, as in the plain run: exact
        for slot in (2, 5):
            out = run(setup, plan=PathPlan(mode, (slot,), base["thoughts"].clone()))
            assert torch.equal(out["tokens"], base["tokens"]), (mode, slot)
            assert torch.equal(out["thought_means"], base["thought_means"]), (mode, slot)
    for mode in ("kv_readout", "kv_slots"):
        # Two identical key copies, one masked per audience: equal up to the
        # attention kernel's reduction order over the longer key row, compounded
        # over the later slots. The bound is the scale of two exactly equivalent
        # paths elsewhere (mech_capture's teacher-forced against incremental think
        # means: 2e-5 to 3.8e-4 on these checkpoints); C3 measures its effects
        # against this donor = clean run, not against the plain run.
        for slot in (2, 5):
            out = run(setup, plan=PathPlan(mode, (slot,), base["thoughts"].clone()))
            assert (out["thought_means"] - base["thought_means"]).abs().max() < 1e-3, (mode, slot)
            agree = np.mean([a == b for a, b in zip(out["answers"], base["answers"])])
            assert agree >= 0.98, (mode, slot, agree)


def test_layer0_patch_is_the_shifted_thought(setup):
    actor = setup[0]
    base = run(setup, record=True)
    g = torch.Generator(device="cuda").manual_seed(0)
    shift = torch.randn(base["thoughts"][:, 3].shape, device="cuda", generator=g)
    forced = base["thoughts"].clone()
    forced[:, 3] += shift
    fed = run(setup, think_forced=forced, think_override=torch.arange(SLOTS, device="cuda") == 3)
    w = actor.predictor_in.weight
    patched = run(setup, patches=[(0, 3, lambda v: v + shift @ w.T)])
    # predictor_in(z + shift) against predictor_in(z) + W shift: equal up to float rounding, carried downstream
    assert (fed["thought_means"] - patched["thought_means"]).abs().max() < 1e-3
    assert np.mean([a == b for a, b in zip(fed["answers"], patched["answers"])]) > 0.95
    assert not torch.equal(fed["thought_means"][:, 4:], base["thought_means"][:, 4:])  # the shift does act


def test_patches_and_knockouts_act_downstream_only(setup):
    base = run(setup, record=True)
    g = torch.Generator(device="cuda").manual_seed(1)
    for layer in (2, 5):
        noise = torch.randn(base["recorded"][:, 3, layer].shape, device="cuda", generator=g) * 5
        out = run(setup, patches=[(layer, 3, lambda v, n=noise: v + n)], record=True)
        # slots up to 3 read nothing patched; the patched layer at slot 3 is the clean state plus the noise
        assert torch.equal(out["thought_means"][:, :4], base["thought_means"][:, :4])
        assert torch.allclose(out["recorded"][:, 3, layer], base["recorded"][:, 3, layer] + noise, atol=1e-4)
        assert torch.equal(out["recorded"][:, 3, :layer], base["recorded"][:, 3, :layer])
        assert not torch.equal(out["thought_means"][:, 4:], base["thought_means"][:, 4:])
    for mode in ("knockout_all", "knockout_slots"):
        out = run(setup, plan=PathPlan(mode, (3,)))
        assert torch.equal(out["thought_means"][:, :4], base["thought_means"][:, :4])
        assert not torch.equal(out["thought_means"][:, 4:], base["thought_means"][:, 4:])
    out = run(setup, plan=PathPlan("knockout_readout", (3,)))
    assert torch.equal(out["thought_means"], base["thought_means"])  # slots still see it
    out = run(setup, plan=PathPlan("latest_only"))
    assert torch.equal(out["thought_means"][:, :2], base["thought_means"][:, :2])  # slot 0, 1 see one slot or none


def test_many_slot_nulls_and_online_thought_patches(setup):
    base = run(setup, record=True)
    every = tuple(range(SLOTS))
    # identity patches at the thought and at a residual layer of every slot: exact
    ident = [(THOUGHT, s, lambda z: z + 0.0) for s in every] + [(3, s, lambda v: v + 0.0) for s in every]
    out = run(setup, patches=ident)
    assert torch.equal(out["tokens"], base["tokens"]) and torch.equal(out["thought_means"], base["thought_means"])
    # every slot fed its own thought ("full", donor = clean): exact
    out = run(setup, plan=PathPlan("full", every, base["thoughts"].clone()))
    assert torch.equal(out["tokens"], base["tokens"])
    # an online thought patch that writes a fixed value equals forcing it
    g = torch.Generator(device="cuda").manual_seed(2)
    forced = base["thoughts"] + torch.randn(base["thoughts"].shape, device="cuda", generator=g)
    mask = torch.zeros(SLOTS, dtype=torch.bool, device="cuda")
    mask[[1, 3]] = True
    fed = run(setup, think_forced=forced, think_override=mask)
    patched = run(setup, patches=[(THOUGHT, s, lambda z, s=s: forced[:, s]) for s in (1, 3)])
    assert torch.equal(fed["tokens"], patched["tokens"]) and torch.equal(fed["thought_means"], patched["thought_means"])
    # the dual modes at every slot with donor = clean: the chain within the copies' kernel noise
    for mode in ("kv_all", "kv_readout", "kv_slots", "recurrence"):
        out = run(setup, plan=PathPlan(mode, every, base["thoughts"].clone()))
        assert (out["thought_means"] - base["thought_means"]).abs().max() < 1e-3, mode
        assert np.mean([a == b for a, b in zip(out["answers"], base["answers"])]) >= 0.9, mode
    # the readout without any slot key: the slots are untouched
    out = run(setup, plan=PathPlan("knockout_readout", every))
    assert torch.equal(out["thought_means"], base["thought_means"])


def test_kv_only_at_every_slot_is_the_full_swap(setup):
    """K/V-only at every slot writes the donor thought's K/V in the context of
    the donor K/V before it: the readout's cache is the full swap's, so the
    answer is too (``mech_paths`` runs ``full_all`` and not ``kv_all_all``).
    The same holds at the last slot alone, where no later slot reads the
    recurrence."""
    base = run(setup)
    donor = base["thoughts"].roll(1, 0).clone()  # another row's thoughts
    for at in (tuple(range(SLOTS)), (SLOTS - 1,)):
        full = run(setup, plan=PathPlan("full", at, donor))
        kv = run(setup, plan=PathPlan("kv_all", at, donor))
        assert torch.equal(full["tokens"], kv["tokens"]), at
        assert torch.equal(full["answer_means"], kv["answer_means"]), at
    assert not torch.equal(run(setup, plan=PathPlan("full", tuple(range(SLOTS)), donor))["answer_means"],
                           base["answer_means"])
