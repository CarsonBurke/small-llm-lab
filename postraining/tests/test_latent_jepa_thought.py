"""Continuous thought on the token LM (``TokenLM(thought="carry")``): the
zero-initialized carry is the pause-slot model, the full-sequence passes
resolve the slot chain exactly, the cached free run reproduces them, the
chain is trained end to end (and, detached, is not), and the ablations test
what it carries."""

from __future__ import annotations

import pytest
import torch

from postraining.latent_jepa import vocab as V
from postraining.latent_jepa.model import TokenLM
from postraining.latent_jepa import text
from postraining.latent_jepa.text import SLOT_REGION, TextCorpus, token_episode_rollout
from postraining.latent_jepa.thought_eval import chain_tags
from postraining.tests.test_latent_jepa_text import _episodes, fake_corpus

K = 3
# A fixed readout of a final-normed state (its plain sum is ~constant).
PROBE = torch.randn(32, generator=torch.Generator().manual_seed(7))


def models(seed=0, thought="carry"):
    """A pause-slot model and a carry model with its weights (live it with ``live``)."""
    torch.manual_seed(seed)
    pause = TokenLM(V.VOCAB, 32, 2, 2, 128, slot_id=V.SLOT).eval()
    carry = TokenLM(V.VOCAB, 32, 2, 2, 128, thought=thought, slot_id=V.SLOT).eval()
    missing, unexpected = carry.load_state_dict(pause.state_dict(), strict=False)
    assert missing == ["carry.weight"] and not unexpected
    return pause, carry


def live(carry, scale=0.5, seed=1):
    with torch.no_grad():
        carry.carry.weight.copy_(torch.randn(carry.carry.weight.shape, generator=torch.Generator().manual_seed(seed))
                                 * scale / carry.carry.weight.shape[0] ** 0.5)
    return carry


def sequences(lm):
    run = token_episode_rollout(lm, _episodes(), slots=K, max_answer=5)
    return run, [torch.tensor([p + run.tokens[i, :int(run.valid[i].sum())].tolist()])
                 for i, p in enumerate(run.prompts)]


@pytest.mark.parametrize("thought", ["carry", "carry_detached"])
def test_a_fresh_carry_is_the_pause_model_and_neither_emits_a_slot(thought):
    pause, carry = models(thought=thought)
    _, seqs = sequences(pause)
    for seq in seqs:
        a, b = pause(seq[:, :-1]), carry(seq[:, :-1], passes=K)
        torch.testing.assert_close(b, a)
        p = a.float().log_softmax(-1)
        assert (p[..., V.SLOT].exp() == 0).all()
        # Zero probability without -inf: entropies and KLs stay finite.
        assert torch.isfinite(p).all() and torch.isfinite((p.exp() * p).sum(-1)).all()
    assert torch.equal(sequences(pause)[0].tokens, sequences(carry)[0].tokens)
    # Without slots the slot logit is a model's like any other.
    assert torch.isfinite(TokenLM(V.VOCAB, 32, 2, 2, 128)(seqs[0][:, :-1])).all()


def test_k_passes_resolve_a_k_slot_chain_and_the_free_run_reproduces_them():
    _, carry = models()
    live(carry)
    run, seqs = sequences(carry)
    for i, seq in enumerate(seqs):
        x = seq[:, :-1]
        exact = carry(x, passes=K)
        torch.testing.assert_close(carry(x, passes=K + 2), exact)  # converged after K
        assert not torch.allclose(carry(x, passes=K - 1), exact)  # the last slot needs the K-th pass
        n = int(run.valid[i].sum())
        plen = len(run.prompts[i])
        assert torch.equal(exact.argmax(-1)[0, plen - 1:], run.tokens[i, :n])  # greedy on the full forward


def test_the_chain_trains_end_to_end_and_slot_targets_stay_finite():
    _, carry = models()
    live(carry)
    carry.train()
    _, seqs = sequences(carry.eval())
    carry.train()
    seq = seqs[3]
    valid = torch.ones_like(seq, dtype=torch.bool)
    scored = valid & (seq != V.SLOT)
    out = carry.loss(seq, valid, scored=scored, passes=K)
    assert torch.isfinite(out["loss"])
    out["loss"].backward()
    assert carry.carry.weight.grad.abs().sum() > 0
    # The first slot's carry reaches the answer only through the later slots' carries.
    first = (seq[0] == V.SLOT).nonzero()[0, 0]
    x = carry.embed(seq[:, :-1]).detach().requires_grad_(True)
    h = carry.body(x)
    for _ in range(K):
        prev = torch.nn.functional.pad(h[:, :-1], (0, 0, 1, 0))
        h = carry.body(x + torch.where((seq[:, :-1] == V.SLOT)[..., None], carry.carry(prev), 0.0))
    answer = h[0, -1] @ PROBE
    (g,) = torch.autograd.grad(answer, x)
    assert g[0, first - 1].abs().sum() > 0


def test_the_detached_chain_computes_the_same_but_trains_no_writer():
    _, carry = models()
    _, detached = models(thought="carry_detached")
    detached.load_state_dict(live(carry).state_dict())
    _, seqs = sequences(carry)
    seq = seqs[3]
    torch.testing.assert_close(detached(seq[:, :-1], passes=K), carry(seq[:, :-1], passes=K))
    assert torch.equal(token_episode_rollout(detached, _episodes(), slots=K, max_answer=5).tokens,
                       token_episode_rollout(carry, _episodes(), slots=K, max_answer=5).tokens)
    # The first slot reads the state at <think>; only through the chain does
    # the answer reach back to what <think> wrote for it.
    think = int((seq[0] == V.SLOT).nonzero()[0, 0]) - 1
    answer = int((seq[0] == V.ANSWER).nonzero()[0, 0])
    reach = {}
    for name, lm in (("carry", carry), ("detached", detached)):
        h = lm.train().hidden(seq[:, :-1], passes=K)
        (g,) = torch.autograd.grad(h[0, answer] @ PROBE, lm.carry.weight)
        assert g.abs().sum() > 0  # the reader trains in both
        reach[name] = chain_reach(lm, seq[:, :-1], think, answer)
    assert reach["carry"] > 0 and reach["detached"] == 0


def chain_reach(lm, x, think, answer):
    """|d answer / d (hidden state at <think> in the first pass)|."""
    slot = (x == V.SLOT)[..., None]
    e = lm.embed(x)
    h0 = lm.body(e).detach().requires_grad_(True)
    h = h0
    for _ in range(K):
        previous = torch.nn.functional.pad(h[:, :-1], (0, 0, 1, 0))
        if lm.thought == "carry_detached":
            previous = previous.detach()
        h = lm.body(e + torch.where(slot, lm.carry(previous), 0.0))
    (g,) = torch.autograd.grad(h[0, answer] @ PROBE, h0, allow_unused=True)
    return 0.0 if g is None else float(g[0, think].abs().sum())


@pytest.mark.parametrize("ablation", ["zero", "mean", "foreign"])
def test_ablations_change_only_what_the_slots_read(ablation):
    pause, carry = models()
    live(carry, scale=3.0)
    eps = _episodes()
    normal = token_episode_rollout(carry, eps, slots=K, max_answer=5)
    ablated = token_episode_rollout(carry, eps, slots=K, max_answer=5, carry_ablation=ablation)
    if ablation == "zero":
        # No state read: the pause model's free run (its slot output is never chosen anyway).
        assert torch.equal(ablated.tokens, token_episode_rollout(pause, eps, slots=K, max_answer=5).tokens)
    assert not torch.equal(ablated.tokens, normal.tokens)
    torch.testing.assert_close(ablated.thoughts, normal.thoughts)  # the clean chain is recorded
    with pytest.raises(ValueError):
        token_episode_rollout(pause, eps, slots=K, carry_ablation=ablation)
    # One prompt repeated: the mean and another row's chain are its own chain.
    same = eps.select([1] * 4)
    if ablation != "zero":
        assert torch.equal(token_episode_rollout(carry, same, slots=K, max_answer=5, carry_ablation=ablation).tokens,
                           token_episode_rollout(carry, same, slots=K, max_answer=5).tokens)


def test_foreign_feeds_the_other_prompts_clean_chain():
    """Row 1 reads row 0's chain; row 0 reads row 2's. If row 0's chain had
    itself been fed (compounding), row 1's answer would depend on row 2."""
    _, carry = models()
    live(carry, scale=3.0)
    eps = _episodes()
    a, b = (token_episode_rollout(carry, eps.select([0, 1, j]), slots=K, max_answer=5, carry_ablation="foreign")
            for j in (2, 3))
    assert eps.questions[2] != eps.questions[3]
    torch.testing.assert_close(a.thoughts[:2], b.thoughts[:2])
    fed = token_episode_rollout(carry, eps.select([0, 1]), slots=K, max_answer=5, carry_ablation="foreign")
    # Two rows: row 1 reads row 0's clean chain there too.
    assert torch.equal(a.tokens[1, :fed.tokens.shape[1]], fed.tokens[1, :a.tokens.shape[1]])


def test_chain_tags_summarize_each_slot():
    _, carry = models()
    run = token_episode_rollout(live(carry), _episodes(), slots=K, max_answer=5)
    tags = chain_tags(carry, run.thoughts)
    assert len(tags) == 2 * K - 1 and all(v == v for v in tags.values())


def test_carry_rollouts_need_the_slot_layout():
    _, carry = models()
    with pytest.raises(ValueError):
        TokenLM(V.VOCAB, 32, 2, 2, 128, thought="carry")
    # At zero slots the carry model is the plain model's free run.
    plain = token_episode_rollout(carry, _episodes(), slots=0, max_answer=5)
    assert plain.tokens.shape[0] == len(_episodes())


def test_mixed_slot_sampling_draws_every_count_and_keeps_the_fixed_contract(tmp_path):
    root = fake_corpus(tmp_path / "c")
    fixed = TextCorpus(root, seq_len=64, dm_fraction=0.5, gradable_weight=2.0, slots=K, seed=0)
    mixed = TextCorpus(root, seq_len=64, dm_fraction=0.5, gradable_weight=2.0, slots=K, seed=0,
                       slot_sampling="mixed")
    assert "slot_sampling" not in fixed.contract()  # contracts from before slot sampling stay valid
    assert mixed.contract() == fixed.contract() | {"slot_sampling": "mixed"}
    counts, full = set(), {}
    for name, c in (("fixed", fixed), ("mixed", mixed)):
        b = c.batches(8, 4, "cpu")
        drawn = []
        for row in b["tokens"][:, :4].reshape(-1, 64).tolist():
            # Each episode's slots sit between its <think> and </think>.
            for start in (i for i, t in enumerate(row) if t == V.THINK):
                end = row.index(V.END_THINK, start)
                assert all(t == V.SLOT for t in row[start + 1:end])
                drawn.append(end - start - 1)
        counts.add(frozenset(drawn))
        full[name] = drawn.count(K) / len(drawn)
    assert counts == {frozenset({K}), frozenset(range(K + 1))}
    assert full["fixed"] == 1 and 0.35 < full["mixed"] < 0.75  # about half hold the full chain
    with pytest.raises(ValueError):
        TextCorpus(root, seq_len=64, dm_fraction=0.5, gradable_weight=2.0, slots=0, seed=0, slot_sampling="mixed")
    # Held out, every episode holds the corpus's count.
    v = mixed.validation(6, "cpu")["tokens"][:3]
    assert int((v == V.SLOT).sum()) == K * int((v == V.THINK).sum())


def test_the_paired_panel_scores_the_same_text_under_every_slot_count(tmp_path, monkeypatch):
    # A row so short that the dev episodes fitting it depend on the slot
    # count (the fake corpus's episodes are 20-24 bytes before slots).
    monkeypatch.setattr(text, "PANEL_SLOTS", 2)
    root = fake_corpus(tmp_path / "c")
    texts = []
    for slots in (0, 1, 2):
        c = TextCorpus(root, seq_len=25, dm_fraction=0.5, gradable_weight=2.0, slots=slots, seed=0)
        dev = c.splits["dev"]
        assert 4 <= len(dev.fitting_as_bytes(25, 2)) < len(dev.fitting_as_bytes(25, 0))
        p = c.paired_validation(8, "cpu")
        scored = p["paired"] & (p["regions"] != SLOT_REGION)
        texts.append([p["tokens"][r][scored[r]].tolist() for r in range(8)])
    assert texts[0] == texts[1] == texts[2]


def test_a_mixed_slot_checkpoint_reloads_with_its_corpus(tmp_path):
    from postraining.latent_jepa.env import load_pretrained
    from postraining.latent_jepa.runs import Run

    root = fake_corpus(tmp_path / "c")
    c = TextCorpus(root, seq_len=64, dm_fraction=0.5, gradable_weight=2.0, slots=K, seed=2, slot_sampling="mixed")
    token = {"vocab": V.VOCAB, "dim": 32, "heads": 2, "layers": 2, "max_len": 64, "slot_id": V.SLOT,
             "thought": "carry"}
    run = Run(tmp_path / "run", {"stage": "pretrain", "arm": "token", "data": c.contract(), "token": token})
    run.save({"model": TokenLM(**token).state_dict()}, "final.pt")
    run.close()
    loaded = load_pretrained(tmp_path / "run" / "final.pt", "cpu", arm="token")
    assert loaded.env.corpus.slot_sampling == "mixed" and loaded.model.carries


def test_rl_token_logits_score_a_carry_models_free_run():
    from postraining.latent_jepa.rl import token_logits

    _, carry = models()
    run = token_episode_rollout(live(carry), _episodes(), slots=K, max_answer=5)
    logits = token_logits(carry, run, 1.0)
    greedy = logits.argmax(-1)
    assert torch.equal(torch.where(run.valid, greedy, run.tokens), run.tokens)
    assert torch.isfinite(logits.log_softmax(-1)).all()
