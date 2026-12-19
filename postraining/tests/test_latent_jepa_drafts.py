"""Verified drafts: the layout, and each block's direct term."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from postraining.latent_jepa.drafts import DraftLayout, OracleDraftEnv, draft_answers, draft_q, last_step, residual_shares, step_leaks
from postraining.latent_jepa.env import TextEnv
from postraining.latent_jepa.gated_reader import add_gates
from postraining.latent_jepa.marginal import expected_exact_match
from postraining.latent_jepa.rl import latent_policy
from postraining.latent_jepa.text import think_columns
from postraining.tests.test_latent_jepa_rl import PROMPTS, fixed_std, gen, latent_model
from postraining.tests.test_latent_jepa_text import corpus, fake_corpus

LAYOUT = DraftLayout(2, 3)


def rollout(tmp_path, noisy=True):
    model, decoder = latent_model()
    model.eval()
    env = TextEnv(corpus(fake_corpus(tmp_path / "c"), slots=0), max_answer=6, think=LAYOUT.slots, think_positions=0,
                  own_thought_rows=True, draft_period=LAYOUT.period)
    model.predictor.add_draft_rows(1, LAYOUT.row_offsets(), LAYOUT.period)
    std, lattice = fixed_std(model), env.answer_lattice(PROMPTS, 1, "cpu")
    with torch.no_grad():
        ro = env.rollout(model, decoder, PROMPTS, std=std if noisy else None, horizon=lattice.horizon, generator=gen(0),
                         answer_noise=not noisy)
    return model, std, decoder, env, ro, lattice


def test_layout_counts_closers_and_latents():
    assert LAYOUT.slots == 10
    assert LAYOUT.latents(0) == slice(2, 5) and LAYOUT.latents(1) == slice(7, 10)
    assert LAYOUT.row_offsets().tolist() == [0, 1, 2, 3, 4, 0, 1, 2, 3, 4]


def test_each_blocks_closers_are_the_answers_closers(tmp_path):
    _, _, _, _, ro, _ = rollout(tmp_path)
    width = ro.prompt_latents.shape[1]
    closers = ro.prompt_latents[:, width - 2:]
    thoughts = ro.prompt_latents[:, think_columns(width, ro.think)]
    for start in (0, LAYOUT.period):
        assert torch.equal(thoughts[:, start:start + 2], closers)
    assert not torch.equal(thoughts[:, 2], thoughts[:, 3])


def test_noise_free_answers_feed_their_means_while_thoughts_keep_noise(tmp_path):
    _, _, _, _, ro, _ = rollout(tmp_path)
    assert torch.equal(ro.latents * ro.valid[..., None], ro.means * ro.valid[..., None])
    assert ro.think_noise[:, LAYOUT.latents(0)].abs().sum() > 0


def test_a_blocks_term_reaches_only_its_own_means(tmp_path):
    model, std, decoder, _, ro, lattice = rollout(tmp_path)
    mu, sigma = latent_policy(model, std, ro)
    leaf = mu.detach().requires_grad_(True)
    q = draft_q(leaf, sigma.detach(), ro, decoder, lattice, LAYOUT, 1)
    q.sum().backward()
    per_slot = leaf.grad.abs().sum((0, 2))
    assert per_slot[LAYOUT.latents(0)].sum() == 0 and per_slot[ro.think:].sum() == 0
    assert per_slot[:LAYOUT.period + 2].sum() == 0
    thoughts = ro.prompt_latents[:, think_columns(ro.prompt_latents.shape[1], ro.think)][:, LAYOUT.latents(1)]
    valid = torch.arange(LAYOUT.width)[None] < lattice.horizon[:, None]
    assert torch.allclose(q.detach(), expected_exact_match(decoder(thoughts).log_softmax(-1), valid, lattice), atol=1e-4)


def test_a_replay_that_is_not_the_rollout_fails_closed(tmp_path):
    model, std, decoder, _, ro, lattice = rollout(tmp_path)
    mu, sigma = latent_policy(model, std, ro)
    try:
        draft_q(mu.detach() + 1, sigma.detach(), ro, decoder, lattice, LAYOUT, 0)
    except ValueError:
        return
    raise AssertionError("a moved replay passed")


def test_draft_answers_hold_one_answer_per_row_and_block(tmp_path):
    _, _, decoder, env, ro, _ = rollout(tmp_path, noisy=False)
    drafted = draft_answers(ro, decoder, env.vocab, LAYOUT)
    assert len(drafted) == ro.valid.shape[0] and all(len(row) == LAYOUT.blocks for row in drafted)


def test_draft_rows_copy_the_text_rows_and_only_later_blocks_differ():
    model, _ = latent_model()
    before = model.predictor.pos.data.clone()
    model.predictor.add_draft_rows(1, LAYOUT.row_offsets(), LAYOUT.period)
    added = model.predictor.pos.data[before.shape[0]:]
    assert torch.equal(added[:LAYOUT.period], before[1:1 + LAYOUT.period])
    assert not torch.equal(added[LAYOUT.period:], before[1:1 + LAYOUT.period])


def gated_rollout(tmp_path, gain=0.0):
    model, decoder = latent_model()
    model.eval()
    add_gates(model, LAYOUT.period)
    env = TextEnv(corpus(fake_corpus(tmp_path / "c"), slots=0), max_answer=6, think=LAYOUT.slots, think_positions=0,
                  own_thought_rows=True, draft_period=LAYOUT.period, static_kv=False)
    model.predictor.add_draft_rows(1, LAYOUT.row_offsets(), LAYOUT.period)
    for block in model.predictor.blocks:
        block.gate_b.data.fill_(gain)
    std, lattice = fixed_std(model), env.answer_lattice(PROMPTS, 1, "cpu")
    with torch.no_grad():
        ro = env.rollout(model, decoder, PROMPTS, std=None, horizon=lattice.horizon, answer_noise=True)
    return model, std, decoder, env, ro, lattice


def test_closed_block_gates_make_the_answer_the_k0_policy(tmp_path):
    _, _, _, _, ro, lattice = gated_rollout(tmp_path)
    model, decoder = latent_model()
    model.eval()
    plain = TextEnv(corpus(fake_corpus(tmp_path / "plain"), slots=0), max_answer=6)
    with torch.no_grad():
        k0 = plain.rollout(model, decoder, PROMPTS, horizon=lattice.horizon)
    assert ro.answers == k0.answers
    assert torch.allclose(ro.means, k0.means, atol=1e-4)


def test_a_closed_gate_hides_earlier_blocks_and_an_open_one_shows_them(tmp_path):
    closed = gated_rollout(tmp_path)
    (tmp_path / "open").mkdir()
    opened = gated_rollout(tmp_path / "open", gain=.5)
    width = closed[4].prompt_latents.shape[1]
    cols = think_columns(width, closed[4].think)
    thoughts = closed[4].prompt_latents[:, cols], opened[4].prompt_latents[:, cols]
    # Nothing precedes the first block, so the gate can't move it; the second reads it through the gate.
    assert torch.allclose(thoughts[0][:, LAYOUT.latents(0)], thoughts[1][:, LAYOUT.latents(0)], atol=1e-4)
    assert not torch.allclose(thoughts[0][:, LAYOUT.latents(1)], thoughts[1][:, LAYOUT.latents(1)], atol=1e-3)
    assert not torch.allclose(closed[4].means, opened[4].means, atol=1e-3)


def test_block_gates_replay_the_rollout_and_take_a_later_blocks_gradient(tmp_path):
    model, std, decoder, _, ro, lattice = gated_rollout(tmp_path)
    model.requires_grad_(True)
    mu, sigma = latent_policy(model, std, ro)
    # draft_q raises on a replay that isn't the rollout.
    draft_q(mu, sigma.detach(), ro, decoder, lattice, LAYOUT, 1).sum().backward()
    assert sum(float(b.gate_b.grad.abs().sum()) for b in model.predictor.blocks) > 0
    for block in model.predictor.blocks:
        block.gate_b.grad = None
    mu, sigma = latent_policy(model, std, ro)
    draft_q(mu, sigma.detach(), ro, decoder, lattice, LAYOUT, 0).sum().backward()
    assert all(b.gate_b.grad is None or float(b.gate_b.grad.abs().sum()) == 0 for b in model.predictor.blocks)


def test_the_oracle_block_holds_the_gold_answers_encoding_and_a_replay_accepts_it(tmp_path):
    model, decoder = latent_model()
    model.eval()
    add_gates(model, LAYOUT.period)
    env = OracleDraftEnv(corpus(fake_corpus(tmp_path / "c"), slots=0), max_answer=6, think=LAYOUT.slots, think_positions=0,
                         own_thought_rows=True, layout=LAYOUT, static_kv=False)
    model.predictor.add_draft_rows(1, LAYOUT.row_offsets(), LAYOUT.period)
    std, lattice = fixed_std(model), env.answer_lattice(PROMPTS, 1, "cpu")
    with torch.no_grad():
        ro = env.rollout(model, decoder, PROMPTS, std=None, horizon=lattice.horizon, answer_noise=True)
    cols = think_columns(ro.prompt_latents.shape[1], ro.think)
    first = ro.prompt_latents[:, cols][:, LAYOUT.latents(0)]
    gold = torch.tensor([*map(int, PROMPTS.answer_ids[0]), PROMPTS.vocab.end_answer])[:LAYOUT.width]
    assert torch.allclose(first[0, :len(gold)], model.encode(gold[None], torch.ones(1, len(gold), dtype=torch.bool))[0], atol=1e-4)
    assert first[0, len(gold):].abs().sum() == 0
    model.requires_grad_(True)
    mu, sigma = latent_policy(model, std, ro)
    draft_q(mu, sigma.detach(), ro, decoder, lattice, LAYOUT, 1).sum().backward()


def test_the_oracle_block_is_shared_across_a_group(tmp_path):
    model, decoder = latent_model()
    model.eval()
    add_gates(model, LAYOUT.period)
    env = OracleDraftEnv(corpus(fake_corpus(tmp_path / "c"), slots=0), max_answer=6, think=LAYOUT.slots, think_positions=0,
                         own_thought_rows=True, layout=LAYOUT, static_kv=False, thought_noise=False)
    model.predictor.add_draft_rows(1, LAYOUT.row_offsets(), LAYOUT.period)
    std = fixed_std(model)
    with torch.no_grad():
        ro = env.rollout(model, decoder, PROMPTS, std=std, group=2, generator=gen(0))
    cols = think_columns(ro.prompt_latents.shape[1], ro.think)
    first = ro.prompt_latents[:, cols][:, LAYOUT.latents(0)]
    assert torch.equal(first[0], first[1])
    assert first.shape[0] == 2 * len(PROMPTS)


def test_closed_gates_zero_every_gate_and_restore_it():
    from postraining.latent_jepa.draft_gate_read import closed_gates, gated_blocks

    class Block(torch.nn.Module):
        reads_after = slice(0, 1)

        def __init__(self):
            super().__init__()
            self.gate_w = torch.nn.Parameter(torch.ones(2, 3))
            self.gate_b = torch.nn.Parameter(torch.ones(2))

    actor = torch.nn.Sequential(Block(), Block())
    assert len(gated_blocks(actor)) == 2
    with torch.inference_mode(), closed_gates(actor):
        assert all(not b.gate_w.any() and not b.gate_b.any() for b in gated_blocks(actor))
    assert all(b.gate_w.eq(1).all() and b.gate_b.eq(1).all() for b in gated_blocks(actor))


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=[pytest.mark.gpu, pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA")])])
def test_a_static_gated_rollout_matches_the_eager_one_across_prompt_lengths_and_k0(tmp_path, device):
    model, decoder = latent_model()
    model, decoder = model.eval().to(device), decoder.to(device)
    add_gates(model, LAYOUT.period)
    root = corpus(fake_corpus(tmp_path / "c"), slots=0)
    kwargs = dict(max_answer=6, think=LAYOUT.slots, think_positions=0, own_thought_rows=True, draft_period=LAYOUT.period)
    eager, static = TextEnv(root, static_kv=False, **kwargs), TextEnv(root, static_kv=True, **kwargs)
    model.predictor.add_draft_rows(1, LAYOUT.row_offsets(device), LAYOUT.period)
    for block in model.predictor.blocks:
        block.gate_b.data.fill_(.5)
    plain_eager, plain_static = TextEnv(root, max_answer=6, static_kv=False), TextEnv(root, max_answer=6, static_kv=True)
    panels = [PROMPTS, PROMPTS.select(np.arange(1)), PROMPTS]
    assert len({len(q) for q in PROMPTS.questions}) > 1
    with torch.no_grad():
        for panel in panels:
            a, b = (env.rollout(model, decoder, panel, std=None) for env in (eager, static))
            assert a.answers == b.answers
            assert torch.allclose(a.means, b.means, atol=1e-4) and torch.allclose(a.prompt_latents, b.prompt_latents, atol=1e-4)
            a, b = (env.rollout(model, decoder, panel) for env in (plain_eager, plain_static))
            assert a.answers == b.answers and torch.allclose(a.means, b.means, atol=1e-4)


def test_a_block_is_paid_for_what_earlier_blocks_missed():
    shares = residual_shares([torch.tensor([.5, 1.]), torch.tensor([.5, 0.]), torch.tensor([1., 1.])])
    assert torch.allclose(torch.stack(shares), torch.tensor([[1., 1.], [.5, 0.], [.25, 0.]]))


def test_a_crossing_makes_the_runner_up_win_by_the_margin():
    from postraining.latent_jepa.draft_branch_gate import crossing

    weights = torch.tensor([[1., 0.], [0., 1.], [-1., -1.]])
    z = torch.tensor([[2., 1.], [.2, 3.]])
    logits = z @ weights.T
    moved = crossing(z, weights, logits, logits.topk(2, -1).indices[:, 1], margin=.1)
    after = moved @ weights.T
    assert after.argmax(-1).tolist() == [1, 0]
    assert torch.allclose(after.topk(2, -1).values[:, 0] - after.topk(2, -1).values[:, 1], torch.tensor([.1, .1]), atol=1e-5)


def test_an_unreliable_oracle_holds_a_wrong_answer_of_the_module_and_is_fixed_by_the_question(tmp_path):
    root = corpus(fake_corpus(tmp_path / "c"), slots=0)
    kwargs = dict(max_answer=6, think=LAYOUT.slots, think_positions=0, own_thought_rows=True, layout=LAYOUT, static_kv=False)
    prompts = OracleDraftEnv(root, **kwargs).train
    prompts = prompts.select(np.arange(min(len(prompts), 32)))
    always, never = OracleDraftEnv(root, reliability=1., **kwargs), OracleDraftEnv(root, reliability=0., **kwargs)
    gold = [[*map(int, prompts.answer_ids[i])] for i in range(len(prompts))]
    assert [always.candidate(prompts, i) for i in range(len(prompts))] == gold
    wrong = [never.candidate(prompts, i) for i in range(len(prompts))]
    assert all(w != g for w, g in zip(wrong, gold))
    assert wrong == [never.candidate(prompts, i) for i in range(len(prompts))]


def test_a_near_miss_changes_one_digit_and_keeps_the_shape():
    from postraining.latent_jepa.drafts import near_miss

    for drawn in range(200):
        for answer in ("-120", "7", "3/14", "0.5"):
            changed = near_miss(answer, drawn)
            assert len(changed) == len(answer) and sum(a != b for a, b in zip(answer, changed)) == 1
    assert near_miss("True", 3) is None


def test_an_own_foil_block_holds_the_policys_wrong_answer(tmp_path):
    root = corpus(fake_corpus(tmp_path / "c"), slots=0)
    env = OracleDraftEnv(root, max_answer=6, think=LAYOUT.slots, think_positions=0, own_thought_rows=True, layout=LAYOUT, static_kv=False,
                         reliability=0., own_foil=True, thought_noise=False)
    assert env.candidate(PROMPTS, 0, ["9" + PROMPTS.answers[0]] * len(PROMPTS)) == PROMPTS.vocab.encode_batch(["9" + PROMPTS.answers[0]])[0]
    assert env.candidate(PROMPTS, 0, [PROMPTS.answers[0]] * len(PROMPTS)) != [*map(int, PROMPTS.answer_ids[0])]
    model, decoder = latent_model()
    model.eval()
    add_gates(model, LAYOUT.period)
    model.predictor.add_draft_rows(1, LAYOUT.row_offsets(), LAYOUT.period)
    with torch.no_grad():
        first = env.rollout(model, decoder, PROMPTS, std=None, answer_noise=True)
        second = env.rollout(model, decoder, PROMPTS, std=None, answer_noise=True)
    assert torch.equal(first.prompt_latents, second.prompt_latents)


def test_prompt_views_preserve_numbers_and_operations():
    from postraining.latent_jepa.prompt_view_gate import plurality, views

    got = views("Calculate 3 + 4*5.")
    assert got[0] == "Calculate 3 + 4*5." and len(got) == len(set(got)) > 3
    assert all("3" in v and "4" in v and "5" in v and "+" in v and "*" in v for v in got)
    assert "What is 3 + 4*5?" in got and "Calculate 3 + 4 * 5." in got and "Calculate 3+4*5." in got
    assert views("Solve 0 = 59*u for u.")[0] == "Solve 0 = 59*u for u."
    assert plurality(["1", "2", "2"]) == "2" and plurality(["1", "2"]) == "1" and plurality([None, "2"]) == "2" and plurality([None]) is None


def test_drawn_views_keep_answers_and_the_length_limit():
    from postraining.latent_jepa.prompt_view_gate import drawn_views

    drawn = drawn_views(PROMPTS, 3, max(map(len, PROMPTS.questions)))
    assert drawn.answers == PROMPTS.answers and drawn.modules == PROMPTS.modules
    assert all(len(q) <= max(map(len, PROMPTS.questions)) for q in drawn.questions)
    assert drawn.questions == drawn_views(PROMPTS, 3, max(map(len, PROMPTS.questions))).questions


def test_a_deployed_block_never_reads_gold(tmp_path):
    root = corpus(fake_corpus(tmp_path / "c"), slots=0)
    env = OracleDraftEnv(root, max_answer=6, think=LAYOUT.slots, think_positions=0, own_thought_rows=True, layout=LAYOUT, static_kv=False,
                         reliability=1., deployed=True, own_std=0., thought_noise=False)
    gold = [*map(int, PROMPTS.answer_ids[0])]
    assert list(env.candidate(PROMPTS, 0, ["77"] * len(PROMPTS))) == list(PROMPTS.vocab.encode_batch(["77"])[0]) != gold
    assert not len(env.candidate(PROMPTS, 0, [None] * len(PROMPTS)))


def test_specialist_shares_pay_one_block_per_module():
    from postraining.latent_jepa.drafts import specialist_shares

    shares = specialist_shares(["a", "b", "a"], 3, "cpu")
    assert torch.equal(sum(shares), torch.ones(3))
    assert torch.equal(shares[0] * shares[0], shares[0])
    assert all(s[0] == s[2] for s in shares)


def test_a_reversed_layout_records_its_target():
    assert DraftLayout(5, 18, True).contract()["reversed"]
    assert not DraftLayout(5, 18).contract()["reversed"]


def test_last_step_holds_the_final_reduction_and_never_its_result():
    module = "arithmetic__mixed"
    assert last_step(module, "What is (3 + 4) * 5 - 2?", "33") == "35 - 2"
    assert last_step("arithmetic__mixed", "What is 3 + 4?", "8") is None  # a wrong corpus answer does not verify
    assert last_step("comparison__sort", "What is 3 + 4?", "7") is None
    assert not step_leaks("35 - 2", "33")
    assert step_leaks("7 + 0", "7")
    assert not step_leaks("28/4", "7")
    assert step_leaks("0 - 7", "-7")
    assert step_leaks("5/3", "5/3")
    assert step_leaks("-7 + 14", "7")


def test_a_last_step_block_is_the_step_and_empty_off_the_expressions(tmp_path):
    env = OracleDraftEnv.__new__(OracleDraftEnv)
    env.content, env.deployed = "last_step", False
    vocab = PROMPTS.vocab
    prompts = type("P", (), {"vocab": vocab, "modules": ["arithmetic__mixed", "comparison__sort"], "questions": ["What is (3 + 4) * 5 - 2?", "Sort 2, 1."], "answers": ["33", "1, 2"]})
    assert env.candidate(prompts, 0) == vocab.encode_batch(["35 - 2"])[0]
    assert env.candidate(prompts, 1) == []


def test_a_foreign_last_step_is_another_prompts_and_fixed_by_the_question():
    env = OracleDraftEnv.__new__(OracleDraftEnv)
    env.content, env.deployed = "last_step_foreign", False
    env.train = type("T", (), {"questions": ["What is 3 + 4 - 2?", "What is 9 - 1 - 3?"], "answers": ["5", "5"]})
    env.by_module = {"arithmetic__mixed": np.array([0, 1])}
    assert env.foreign_step("arithmetic__mixed", "What is 3 + 4 - 2?", "7 - 2") == "8 - 3"
    assert env.foreign_step("arithmetic__mixed", "anything", "8 - 3") == "7 - 2"
