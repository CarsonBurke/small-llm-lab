"""``marginal.py``: E[R | z] of the sampled prototype decoder equals the
exact-match reward averaged over every token sequence, every segmentation
of the gold bytes counting, within each row's slots; and ``--reward marginal``
rollouts run each row to its horizon whatever is decoded."""

from __future__ import annotations

import itertools

import pytest
import torch

from postraining.latent_jepa.marginal import LatticeBuilder, expected_exact_match
from postraining.latent_jepa.model import PrototypeDecoder
from postraining.tests.test_latent_jepa_rl import PROMPTS, env, fixed_std, gen, latent_model  # noqa: F401


class TinyVocab:
    """Text tokens a, b, ab, ba, aba, then ``</answer>`` and another special."""

    pieces = (b"a", b"b", b"ab", b"ba", b"aba")
    text_ids, end_answer, size = 5, 5, 7

    def token_bytes(self, i: int) -> bytes:
        return self.pieces[i]


def brute_force(p: torch.Tensor, valid: torch.Tensor, gold: bytes, vocab: TinyVocab) -> torch.Tensor:
    """sum over every token sequence of its probability times its exact-match reward."""
    out = []
    for r in range(p.shape[0]):
        slots = int(valid[r].sum())
        total = 0.0
        for seq in itertools.product(range(vocab.size), repeat=slots):
            if vocab.end_answer not in seq:
                continue
            span = seq[:seq.index(vocab.end_answer)]
            if all(t < vocab.text_ids for t in span) and b"".join(map(vocab.token_bytes, span)) == gold:
                total += float(torch.prod(p[r, torch.arange(slots), torch.tensor(seq)]))
        out.append(total)
    return torch.tensor(out, dtype=torch.float64)


@pytest.mark.parametrize("gold", ["aba", "ab", "b", ""])
def test_expected_exact_match_is_the_enumerated_expectation(gold):
    vocab = TinyVocab()
    rows, slots = 4, 5
    logp = torch.randn(rows, slots, vocab.size, generator=gen(1), dtype=torch.float64).log_softmax(-1)
    # Rows with fewer slots than the answer needs, exactly enough, and more.
    lengths = torch.tensor([5, 4, 2, 1])
    valid = torch.arange(slots)[None] < lengths[:, None]
    lattice = LatticeBuilder(vocab)([gold] * rows, "cpu")
    expected = expected_exact_match(logp, valid, lattice)
    torch.testing.assert_close(expected, brute_force(logp.exp(), valid, gold.encode(), vocab),
                               rtol=1e-9, atol=1e-15)
    assert lattice.horizon.tolist() == [len(gold) + 1] * rows


def test_expected_exact_match_differentiates_through_the_decoder():
    vocab = TinyVocab()
    logits = torch.randn(3, 4, vocab.size, generator=gen(2), dtype=torch.float64, requires_grad=True)
    lattice = LatticeBuilder(vocab)(["aba", "ba", "a"], "cpu")
    valid = torch.ones(3, 4, dtype=torch.bool)
    torch.autograd.gradcheck(lambda x: expected_exact_match(x.log_softmax(-1), valid, lattice),
                             (logits,), eps=1e-6, atol=1e-4)


def test_lattice_counts_every_segmentation_of_the_real_vocabulary(env):  # noqa: F811
    """With the byte-level text vocabulary of the tests, each answer has one
    segmentation; a peaked decoder spelling it has E[R | z] near 1, and the
    same decoder shifted by one slot near 0."""
    builder = LatticeBuilder(env.vocab)
    gold = "12"
    ids = [env.vocab.token_bytes(i) for i in range(env.vocab.text_ids)]
    spell = [ids.index(b"1"), ids.index(b"2"), env.vocab.end_answer]
    logits = torch.full((2, 4, env.vocab.size), -30.0)
    for j, t in enumerate(spell):
        logits[0, j, t] = 30.0
        logits[1, j + 1, t] = 30.0
    logits[1, 0, ids.index(b"9")] = 30.0
    r = expected_exact_match(logits.log_softmax(-1), torch.ones(2, 4, dtype=torch.bool), builder([gold, gold], "cpu"))
    assert float(r[0]) == pytest.approx(1.0, abs=1e-6) and float(r[1]) < 1e-6


def test_horizon_rollout_runs_every_row_to_its_horizon_with_the_argmax_runs_draws(env):  # noqa: F811
    model, decoder = latent_model()
    std = fixed_std(model)
    lattice = env.answer_lattice(PROMPTS, 2)
    plain = env.rollout(model, decoder, PROMPTS, std=std, generator=gen(5), group=2)
    ro = env.rollout(model, decoder, PROMPTS, std=std, generator=gen(5), group=2, horizon=lattice.horizon)
    room = torch.tensor([env.corpus.seq_len - len(PROMPTS.prompt(i, env.slots)) - 1 for i in range(len(PROMPTS))
                         for _ in range(2)]).clamp(max=env.max_answer)
    assert ro.valid.sum(1).tolist() == torch.minimum(lattice.horizon, room).tolist()
    # The latents never depend on a decoded token: the slots both runs have are draw for draw the same.
    w = min(plain.valid.shape[1], ro.valid.shape[1])
    both = plain.valid[:, :w] & ro.valid[:, :w]
    assert bool(both.any())
    torch.testing.assert_close(ro.latents[:, :w][both], plain.latents[:, :w][both])
    # The recorded tokens are each latent's argmax, a projection that ends nothing.
    assert torch.equal(decoder(ro.latents).argmax(-1)[ro.valid], ro.tokens[ro.valid])
    with pytest.raises(ValueError, match="horizon run decodes no tokens"):
        env.rollout(model, decoder, PROMPTS, std=std, generator=gen(5), group=2, horizon=lattice.horizon,
                    decode_generator=gen(6))


def test_expected_reward_is_the_graders_mean_over_token_draws(env):  # noqa: F811
    """Monte Carlo over token draws, graded as rollouts grade them
    (``parse_answer``, ``grade``), converges to E[R | z]: with rows whose
    decoders favour the gold spelling, a misspelling, or nothing."""
    from postraining.latent_jepa.text import grade, parse_answer

    gold = [a for a in PROMPTS.answers for _ in range(2)]
    lattice = env.answer_lattice(PROMPTS, 2)
    slots = int(lattice.horizon.max()) + 1
    logits = torch.randn(len(gold), slots, env.vocab.size, generator=gen(3))
    ids = [env.vocab.token_bytes(i) for i in range(env.vocab.text_ids)]
    for r, answer in enumerate(gold):
        spelled = [ids.index(bytes([b])) for b in answer.encode()] + [env.vocab.end_answer]
        if r % 2:  # a misspelt last byte
            spelled[-2] = ids.index(b"0") if answer[-1] != "0" else ids.index(b"1")
        for j, t in enumerate(spelled):
            logits[r, j, t] += 9.0
    logp = logits.log_softmax(-1)
    valid = torch.arange(slots)[None] < lattice.horizon[:, None]
    expected = expected_exact_match(logp, valid, lattice)
    draws = 4000
    tokens = torch.multinomial(logp.exp().flatten(0, 1), draws, replacement=True, generator=gen(9))
    tokens = tokens.view(*valid.shape, draws).permute(2, 0, 1).masked_fill(~valid, env.vocab.pad)
    mc = torch.stack([grade([parse_answer(env.vocab, row) for row in t.tolist()], gold) for t in tokens]).mean(0)
    assert float(expected[0::2].min()) > 0.05 and float(expected[1::2].max()) < 0.05
    torch.testing.assert_close(mc.double(), expected, atol=4 * 0.5 / draws ** 0.5, rtol=0)


def test_projection_grades_the_argmax_runs_reward_on_the_same_draws(env):  # noqa: F811
    """The pool tags of a horizon run read each row's argmax up to its first
    ``</answer>``: the argmax run's reward on the same Gaussian draws, while
    ended and length count only the horizon's slots."""
    import dataclasses

    from postraining.latent_jepa.rl import projection

    model, decoder = latent_model()
    std = fixed_std(model)
    lattice = env.answer_lattice(PROMPTS, 2)
    plain = env.rollout(model, decoder, PROMPTS, std=std, generator=gen(5), group=2)
    ro = env.rollout(model, decoder, PROMPTS, std=std, generator=gen(5), group=2, horizon=lattice.horizon)
    end, pad = env.vocab.end_answer, env.vocab.pad
    torch.testing.assert_close(projection(ro, end, pad).rewards, plain.rewards)
    # Slots after a projected </answer>: the first one ends the row, later ones and the pad drop.
    tokens = ro.tokens.clone()
    a, b, c = ro.valid.sum(1).argsort(descending=True)[:3].tolist()
    assert int(ro.valid[c].sum()) >= 3
    tokens[a, 0] = end
    tokens[b, 1] = end
    tokens[b, 2] = end
    tokens[c] = tokens[c].masked_fill(tokens[c] == end, 0)
    shown = projection(dataclasses.replace(ro, tokens=tokens), end, pad)
    assert shown.valid[a].sum() == 1 and shown.valid[b].sum() == 2
    assert torch.equal(shown.valid[c], ro.valid[c])
    assert bool((shown.tokens[~shown.valid] == pad).all())
    assert torch.equal(shown.tokens[shown.valid], tokens[shown.valid])
    assert ((shown.tokens == end) & shown.valid).sum(1).le(1).all()
