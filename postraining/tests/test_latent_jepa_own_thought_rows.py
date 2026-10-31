"""Each free thought at its own predictor position row (``--own-thought-rows``): the text's positions
stay those of the shared layout, every path reads the same layout, and the rows are trained."""

from __future__ import annotations

import pytest
import torch

from postraining.latent_jepa.env import TextEnv
from postraining.latent_jepa.model import compress_thought_positions, padded_layout
from postraining.latent_jepa.rl import latent_policy
from postraining.latent_jepa.text import episode_rollout, think_columns
from postraining.tests.test_latent_jepa_rl import PROMPTS, fixed_std, gen, latent_model
from postraining.tests.test_latent_jepa_text import corpus, fake_corpus

K = 3


def build(tmp_path, positions, **kw):
    c = corpus(fake_corpus(tmp_path / "c"), slots=0)
    model, decoder = latent_model()
    model.eval()
    own = TextEnv(c, max_answer=6, think=K, think_positions=positions, own_thought_rows=True, **kw)
    return model, decoder, fixed_std(model), own, c


def test_rows_copy_spaced_text_rows_and_leave_the_text_table():
    from postraining.latent_jepa.model import Transformer
    t = Transformer(4, 2, 1, 128)
    text = t.pos.data.clone()
    t.add_thought_rows(100)
    assert t.pos.shape == (228, 4) and t.pos.requires_grad
    assert torch.equal(t.pos.data[:128], text)
    rows = t.pos.data[128:]
    assert torch.equal(rows[0], text[1]) and torch.equal(rows[-1], text[126])
    assert torch.unique(rows, dim=0).shape[0] == 100
    with pytest.raises(ValueError):
        Transformer(4, 2, 1, 8).add_thought_rows(7)


def test_near_rows_start_at_the_shared_layouts_rows_and_differ():
    from postraining.latent_jepa.model import Transformer
    t = Transformer(4, 2, 1, 128)
    text = t.pos.data.clone()
    t.add_thought_rows(100, (20, 8))
    rows = t.pos.data[128:]
    picks = 20 + torch.arange(100) * 8 // 100
    assert (rows - text[picks]).abs().max() < .1 and torch.unique(rows, dim=0).shape[0] == 100
    assert torch.equal(t.pos.data[:128], text)
    with pytest.raises(ValueError):
        Transformer(4, 2, 1, 128).add_thought_rows(100, (125, 8))


def test_layout_gives_each_thought_its_row_and_the_tail_the_shared_layouts_positions(tmp_path):
    model, decoder, std, own, c = build(tmp_path, 2)
    model.predictor.add_thought_rows(K)
    ro = own.rollout(model, decoder, PROMPTS, std=std, generator=gen(1), group=2)
    key_valid = torch.cat([ro.prompt_valid, ro.valid[:, :-1]], 1)
    positions, _ = ro.layout(key_valid, model.cfg.max_len)
    cols = think_columns(ro.prompt_latents.shape[1], K)
    max_len = model.cfg.max_len
    assert (positions[:, cols] == max_len + torch.arange(K)).all()
    plain, _ = padded_layout(key_valid, key_valid.shape[1] + 1)
    shared = compress_thought_positions(plain, cols, 2).clamp(min=0, max=max_len - 1)
    assert torch.equal(positions[:, :cols.start], shared[:, :cols.start])
    assert torch.equal(positions[:, cols.stop:], shared[:, cols.stop:])


@pytest.mark.parametrize("noise", [True, False])
def test_replay_matches_the_free_run_and_trains_the_rows(tmp_path, noise):
    model, decoder, std, own, _ = build(tmp_path, 2, thought_noise=noise)
    model.predictor.add_thought_rows(K)
    model.requires_grad_(False)
    ro = own.rollout(model, decoder, PROMPTS, std=std, generator=gen(3), group=2)
    with torch.no_grad():
        mu, _ = latent_policy(model, std, ro)
    assert torch.allclose(mu[:, K:][ro.valid], ro.means[ro.valid], atol=1e-3)
    assert torch.allclose(mu[:, :K], ro.think_means, atol=1e-3)
    model.predictor.pos.requires_grad_(True)
    mu, _ = latent_policy(model, std, ro)
    mu[:, K:][ro.valid].sum().backward()
    grad = model.predictor.pos.grad[model.cfg.max_len:]
    assert (grad.abs().sum(-1) > 0).all()


def test_hidden_thoughts_on_zero_slot_positions_are_the_zero_slot_run(tmp_path):
    model, decoder, std, own, c = build(tmp_path, 0)
    with torch.inference_mode():
        plain = episode_rollout(model, decoder, PROMPTS, slots=0, max_answer=6)
        model.predictor.add_thought_rows(K)
        hidden = episode_rollout(model, decoder, PROMPTS, slots=K, max_answer=6, think=True, think_positions=0,
                                 own_thought_rows=True, hide_thoughts=torch.ones(K, dtype=torch.bool))
    assert torch.allclose(hidden.means, plain.means, atol=1e-4)
    assert hidden.answers == plain.answers


def test_rows_change_what_the_answer_reads_only_through_the_thoughts(tmp_path):
    model, decoder, std, own, c = build(tmp_path, 2)
    with torch.inference_mode():
        shared = TextEnv(c, max_answer=6, think=K, think_positions=2).rollout(model, decoder, PROMPTS)
        hide = torch.ones(K, dtype=torch.bool)
        kw = dict(slots=K, max_answer=6, think=True, think_positions=2, hide_thoughts=hide)
        hidden_shared = episode_rollout(model, decoder, PROMPTS, **kw)
        model.predictor.add_thought_rows(K)
        hidden_own = episode_rollout(model, decoder, PROMPTS, own_thought_rows=True, **kw)
        free_own = own.rollout(model, decoder, PROMPTS)
    assert torch.allclose(hidden_own.means, hidden_shared.means, atol=1e-4)
    assert not torch.allclose(free_own.means, shared.means, atol=1e-4)


def test_contract_records_the_rows_and_the_gate_refuses_other_layouts(tmp_path):
    model, decoder, std, own, c = build(tmp_path, 0)
    assert own.contract()["think"]["thought_rows"] == "own"
    with pytest.raises(ValueError):
        TextEnv(c, max_answer=6, think=K, think_positions=0)
    with pytest.raises(ValueError):
        TextEnv(c, max_answer=6, own_thought_rows=True)


def test_slot_attention_is_the_masked_attention_of_the_last_prompt_column(tmp_path):
    from postraining.latent_jepa.think_attention_probe import slot_attention, summarize
    model, decoder, std, own, _ = build(tmp_path, 2)
    model.predictor.add_thought_rows(K)
    with torch.inference_mode():
        ro = own.rollout(model, decoder, PROMPTS)
        mass = slot_attention(model, ro)
    blocks = len(model.predictor.blocks)
    assert mass.shape == (blocks, ro.prompt_latents.shape[0], model.predictor.blocks[0].heads, K)
    assert (mass >= 0).all() and (mass.sum(-1) <= 1 + 1e-5).all() and (mass.sum(-1) > 0).all()
    read = summarize(mass)
    assert len(read) == blocks and 1 <= read[0]["row_effective_slots"] <= K and 0 <= read[0]["row_panel_tv"] <= 1


def test_replay_gap_probe_is_small_on_a_correct_replay_and_large_on_a_wrong_layout(tmp_path):
    import copy

    from postraining.latent_jepa.replay_gap_probe import gaps, replay64
    model, decoder, std, own, _ = build(tmp_path, 2, thought_noise=False)
    model.predictor.add_thought_rows(K)
    model64 = copy.deepcopy(model).double()
    with torch.no_grad():
        ro = own.rollout(model, decoder, PROMPTS, std=std, generator=gen(3), group=2)
        mu, sigma = latent_policy(model, std, ro)
        read = gaps(ro, mu, sigma, replay64(model64, ro))
        assert max(v["max"] for v in read.values()) < .05
        ro.own_thought_rows = False
        wrong = gaps(ro, mu, sigma, replay64(model64, ro))
    assert wrong["replay32_vs_replay64"]["max"] > read["replay32_vs_replay64"]["max"] * 10


def test_self_gated_thoughts_start_as_k0_and_the_gates_read_the_actors_own_thoughts(tmp_path):
    from postraining.latent_jepa.gated_reader import add_gates
    model, decoder, std, own, c = build(tmp_path, 0, thought_noise=False)
    with torch.inference_mode():
        plain = TextEnv(c, max_answer=6).rollout(model, decoder, PROMPTS)
    model.predictor.add_thought_rows(K)
    add_gates(model)
    model.requires_grad_(False)
    with torch.inference_mode():
        closed = own.rollout(model, decoder, PROMPTS)
    assert closed.answers == plain.answers and torch.allclose(closed.means, plain.means, atol=1e-4)
    assert closed.prompt_latents[:, -2 - K:-2].abs().sum() > 0
    ro = own.rollout(model, decoder, PROMPTS, std=std, generator=gen(3), group=2)
    with torch.no_grad():
        mu, _ = latent_policy(model, std, ro)
    assert torch.allclose(mu[:, K:][ro.valid], ro.means[ro.valid], atol=1e-3)
    assert torch.allclose(mu[:, :K], ro.think_means, atol=1e-3)
    blocks = model.predictor.blocks
    for block in blocks:
        block.gate_b.requires_grad_(True)
        block.gate_w.requires_grad_(True)
    mu, _ = latent_policy(model, std, ro)
    mu[:, K:][ro.valid].sum().backward()
    assert all(b.gate_b.grad.abs().sum() > 0 and b.gate_w.grad.abs().sum() > 0 for b in blocks)
    with torch.inference_mode():
        for block in blocks:
            block.gate_b.fill_(.5)
        opened = own.rollout(model, decoder, PROMPTS)
    assert not torch.allclose(opened.means, plain.means, atol=1e-3)
    assert torch.equal(opened.prompt_latents[:, -2 - K:-2], closed.prompt_latents[:, -2 - K:-2])


def test_opened_gates_read_only_the_thoughts_a_mask_leaves_visible(tmp_path):
    from postraining.latent_jepa.gated_reader import add_gates
    model, decoder, std, own, c = build(tmp_path, 0, thought_noise=False)
    with torch.inference_mode():
        plain = episode_rollout(model, decoder, PROMPTS, slots=0, max_answer=6)
        model.predictor.add_thought_rows(K)
        add_gates(model)
        for block in model.predictor.blocks:
            block.gate_b.fill_(.5)
        hidden = episode_rollout(model, decoder, PROMPTS, slots=K, max_answer=6, think=True, think_positions=0,
                                 own_thought_rows=True, hide_thoughts=torch.ones(K, dtype=torch.bool))
    assert torch.allclose(hidden.means, plain.means, atol=1e-4) and not hidden.means.isnan().any()


def test_gates_take_their_own_adam_rate(tmp_path):
    from postraining.latent_jepa.gated_reader import add_gates
    from postraining.latent_jepa.rl import actor_optimizers
    model, *_ = build(tmp_path, 0)
    model.predictor.add_thought_rows(K)
    add_gates(model)
    gates = tuple(p for block in model.predictor.blocks for p in (block.gate_w, block.gate_b))
    adam, matrix = actor_optimizers(model, list(model.predictor.parameters()), [], optimizer="normuon", actor_lr=1e-5,
                                    std_lr=1e-3, matrix_lr=1e-4, fused=False, gate_params=gates, gate_lr=1e-4)
    assert [g["lr"] for g in adam.param_groups] == [1e-5, 1e-4]
    assert {id(p) for p in adam.param_groups[1]["params"]} == {id(p) for p in gates}
    assert id(model.predictor.pos) in {id(p) for p in adam.param_groups[0]["params"]}


@pytest.mark.parametrize("name", ["iso", "sparse", "rand", "proto", "proto_sparse"])
def test_thought_credit_families_noise_only_their_part_and_replay(tmp_path, name):
    from postraining.latent_jepa.thought_credit_probe import family_law, family_noise, thought_log_prob
    c = corpus(fake_corpus(tmp_path / "c"), slots=0)
    model, decoder = latent_model()
    model.eval().requires_grad_(False)
    std = fixed_std(model)
    slots = 6
    env = TextEnv(c, max_answer=6, think=slots, think_positions=2)
    basis, active = family_law(name, slots, model.cfg.latent_dim, decoder.prototypes.detach().float())
    if basis is not None:
        assert torch.allclose(basis.T @ basis, torch.eye(basis.shape[1]), atol=1e-4)
    with torch.no_grad():
        ro = env.rollout(model, decoder, PROMPTS, std=std, generator=gen(3), group=2, answer_noise=False,
                         noise_map=family_noise(basis, active))
        mu, sigma = latent_policy(model, std, ro)
    delta = ro.actions()[0][:, :slots] - mu[:, :slots]
    assert (~active).sum() == 0 or delta[:, ~active].abs().max() < 1e-3
    assert delta[:, active].abs().max() > 1e-2
    if basis is not None:
        assert ((delta - (delta @ basis) @ basis.T).abs().max()) < 1e-3
    assert torch.allclose(mu[:, slots:][ro.valid], ro.latents[ro.valid], atol=1e-3)
    live = mu[:, :slots].clone().requires_grad_(True)
    thought_log_prob(ro.actions()[0][:, :slots], live, sigma[:, :slots], basis, active).sum().backward()
    assert live.grad[:, active].abs().sum() > 0 and live.grad[:, ~active].abs().sum() == 0
