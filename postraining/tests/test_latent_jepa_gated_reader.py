"""The gated reader starts as the K=0 policy, its gates reach the thoughts, and the writer does not train."""

from __future__ import annotations

import torch

from postraining.latent_jepa.env import TextEnv
from postraining.latent_jepa.gated_reader import GatedEnv, add_gates
from postraining.latent_jepa.rl import latent_policy, parse_args
from postraining.tests.test_latent_jepa_rl import PROMPTS, fixed_std, gen, latent_model
from postraining.tests.test_latent_jepa_text import corpus, fake_corpus

K = 6


def build(tmp_path):
    model, decoder = latent_model()
    model.eval()
    std = fixed_std(model)
    c = corpus(fake_corpus(tmp_path / "c"), slots=0)
    plain = TextEnv(c, max_answer=6)
    writer, wdec, wstd = latent_model(seed=1)[0].eval().requires_grad_(False), latent_model(seed=1)[1], fixed_std(model)
    env = GatedEnv(c, 6, K, (writer, wdec, wstd))
    return model, decoder, std, plain, env


def test_zero_gates_are_the_k0_policy_on_k0_positions(tmp_path):
    model, decoder, std, plain, env = build(tmp_path)
    with torch.inference_mode():
        k0 = plain.rollout(model, decoder, PROMPTS)
        add_gates(model)
        gated = env.rollout(model, decoder, PROMPTS)
    assert torch.allclose(gated.means, k0.means, atol=1e-4)
    assert gated.answers == k0.answers


def test_replay_matches_the_free_run_and_the_gates_get_the_gradient(tmp_path):
    model, decoder, std, _, env = build(tmp_path)
    add_gates(model)
    model.requires_grad_(False)
    with torch.no_grad():
        for block in model.predictor.blocks:
            block.gate_b.fill_(0.3)
    ro = env.rollout(model, decoder, PROMPTS, std=std, generator=gen(3), group=2)
    with torch.no_grad():
        mu, _ = latent_policy(model, std, ro)
    assert torch.allclose(mu[:, K:][ro.valid], ro.means[ro.valid], atol=1e-3)
    blocks = model.predictor.blocks
    for block in blocks:
        block.gate_b.requires_grad_(True)
        block.gate_b.data.zero_()
        block.gate_w.requires_grad_(True)
    mu, _ = latent_policy(model, std, ro)
    mu[:, K:][ro.valid].sum().backward()
    assert all(b.gate_b.grad.abs().sum() > 0 and b.gate_w.grad.abs().sum() > 0 for b in blocks)


def test_opening_a_gate_changes_answers_and_leaves_the_writers_thoughts(tmp_path):
    model, decoder, std, _, env = build(tmp_path)
    add_gates(model)
    with torch.inference_mode():
        closed = env.rollout(model, decoder, PROMPTS)
        for block in model.predictor.blocks:
            block.gate_b.fill_(0.5)
        opened = env.rollout(model, decoder, PROMPTS)
    assert torch.equal(closed.prompt_latents[:, -2 - K:-2], opened.prompt_latents[:, -2 - K:-2])
    assert not torch.allclose(closed.means, opened.means, atol=1e-3)


def test_writer_flags_need_their_contract():
    base = "--run-dir r --pretrain p --arm latent --estimator score --no-kl-control --actor-lr 1e-5 --initial-std 0.1".split()
    args = parse_args(base + "--thought-writer w --think-slots 100 --think-positions 0 --credit-region answer".split())
    assert args.think_positions == 0
    import pytest
    for bad in ("--thought-writer w --think-slots 100 --think-positions 8 --credit-region answer",
                "--thought-writer w --think-slots 100 --think-positions 0", "--think-slots 100 --think-positions 0"):
        with pytest.raises(SystemExit):
            parse_args(base + bad.split())


def test_foreign_scan_reads_a_donors_thoughts_and_gates_set(tmp_path):
    from postraining.latent_jepa.think_gate_scan import ForeignEnv, set_gates

    model, decoder, _, _, env = build(tmp_path)
    add_gates(model)
    foreign = ForeignEnv(env.corpus, 6, K, env.writer)
    with torch.inference_mode():
        set_gates(model, 0.5, (0,))
        assert float(model.predictor.blocks[0].gate_b[0]) == 0.5 and float(model.predictor.blocks[-1].gate_b[0]) == 0.0
        a = env.rollout(model, decoder, PROMPTS)
        b = foreign.rollout(model, decoder, PROMPTS)
    assert a.prompt_latents.shape == b.prompt_latents.shape
