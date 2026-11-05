"""Metadata and scalar-tensor correctness only: no neural model executes here."""
from itertools import product
from types import SimpleNamespace

import pytest
import torch

from postraining.latent_jepa.critic import AnswerCodec, BYTES, IGNORE, answer_grammar, event_support_reason
from postraining.latent_jepa.env import SumEnv, TextEnv
from postraining.latent_jepa.gate import directional, select_wrong
from postraining.latent_jepa.task import ANSWER, END_ANSWER, EOS, SumTask
from postraining.latent_jepa.text import parse_answer
from postraining.latent_jepa.vocab import Bytes, Vocabulary


def text_env(vocab=None):
    env = object.__new__(TextEnv)
    env.vocab = vocab or Bytes()
    env.max_answer = 32
    env.corpus = SimpleNamespace(seq_len=128, slots=0)
    env.think, env.slots, env.think_positions = 0, 0, 0
    return env


class AlternatePieces(Vocabulary):
    """Both [a,b] and [ab] spell the same string; UTF8 may span pieces."""
    pieces = [b"a", b"b", b"ab", b"\xc3", b"\xa9"]
    text_ids = len(pieces)
    end_answer = text_ids

    def token_bytes(self, token):
        return self.pieces[token]


@pytest.mark.parametrize("length", [0, 1, 2])
def test_codec_grammar_normalizes_including_empty_and_null(length):
    codec = AnswerCodec("tiny", 3, length)
    answers = [None] + [list(xs) for n in range(length + 1) for xs in product(range(3), repeat=n)]
    encoded = codec.encode(answers)
    logits = torch.zeros(codec.slots, codec.symbols, dtype=torch.float64, requires_grad=True)
    slot_logp = (logits + answer_grammar(codec)).log_softmax(-1)
    live = encoded != IGNORE
    selected = slot_logp.expand(len(answers), -1, -1).gather(-1, encoded.clamp(min=0)[..., None])[..., 0]
    logp = torch.where(live, selected, 0).sum(-1)
    assert torch.isfinite(logp).all()
    torch.testing.assert_close(logp.exp().sum(), torch.tensor(1.0, dtype=torch.float64))
    empty = answers.index([])
    assert encoded[empty, 0] == codec.end
    assert encoded[0, 0] == codec.null
    (-logp[empty]).backward()
    assert torch.isfinite(logits.grad).all() and logits.grad.abs().sum() > 0


def test_immediate_end_is_an_empty_named_answer_not_null():
    vocab = Bytes()
    assert parse_answer(vocab, [vocab.end_answer]) == ""
    encoded = BYTES.encode([[], None])
    assert encoded[0, 0] == BYTES.end and encoded[1, 0] == BYTES.null
    assert torch.isfinite(answer_grammar(BYTES)[0, encoded[0, 0]])
    assert text_env(vocab).target_reason("", [], 1) is None


def test_loaded_historical_grammar_rejects_empty_control_without_mutation():
    old_allowed = torch.isfinite(answer_grammar(BYTES))
    old_allowed[0, BYTES.end] = False  # the historical checkpoint's saved buffer
    allowed = old_allowed.tolist()
    empty = BYTES.encode([[]])[0].tolist()
    assert event_support_reason(empty, allowed) == "critic_grammar_unsupported"
    assert event_support_reason(BYTES.encode([list(b"7")])[0].tolist(), allowed) is None
    assert not old_allowed[0, BYTES.end]  # checking eligibility never changes saved grammar
    env = text_env()

    def reason(answer):
        why = env.target_reason(answer, [], 32)
        return why or event_support_reason(env.encode([answer], "cpu")[0].tolist(), allowed)

    choice = select_wrong([""] * 8 + ["7"], "3", "9", reason)
    assert choice["answer"] == "7"
    assert choice["excluded_own_samples"] == {"critic_grammar_unsupported": 8}


def test_gold_grammar_mismatch_fails_before_any_rollout_or_neural_call():
    grammar = answer_grammar(BYTES)
    grammar[0, BYTES.end] = float("-inf")
    # Metadata-only stubs have no forward/rollout methods at all.
    model = SimpleNamespace(parameters=lambda: iter([torch.empty(0)]), cfg=SimpleNamespace(latent_dim=2))
    critic = SimpleNamespace(grammar=grammar)
    env = SimpleNamespace(targets=lambda prompts, per, device: BYTES.encode([[]]))
    args = SimpleNamespace(continuations=32, seed=0)
    with pytest.raises(ValueError, match="gold target 0.*grammar"):
        directional(env, model, None, critic, None, 0.05, args)


def test_wrong_selection_filters_overflow_instead_of_querying_null_event():
    env = text_env()
    overflow = "é" * 17  # 17 text characters, 34 codec bytes
    assert env.encode([overflow], "cpu")[0, 0] == BYTES.null
    choice = select_wrong([overflow] * 8 + ["7"], "3", "9",
                          lambda answer: env.target_reason(answer, [], 32))
    assert choice["answer"] == "7" and choice["source"] == "own"
    assert choice["excluded_own_samples"] == {"codec_overflow": 8}
    assert env.encode([choice["answer"]], "cpu")[0, 0] != BYTES.null


def test_wrong_selection_ties_are_first_seen_and_gold_is_not_wrong():
    env = text_env()
    reason = lambda answer: env.target_reason(answer, [], 32)
    choice = select_wrong(["3", "2", "1", "1", "2"], "3", "8", reason)
    assert choice["answer"] == "2" and choice["eligible_own_samples"] == 4
    fallback = select_wrong([None, "3"], "3", "8", reason)
    assert fallback["answer"] == "8" and fallback["source"] == "fallback"


def test_incompatible_fixed_prefix_fallback_abstains_with_reason():
    env = text_env()
    choice = select_wrong(["ab", None], "ab", "z",
                          lambda answer: env.target_reason(answer, [ord("a")], 8))
    assert choice["answer"] is None and choice["source"] == "abstain"
    assert choice["fallback_rejection"] == "incompatible_answer_prefix"
    assert choice["excluded_own_samples"] == {"not_parseable_text": 1}


def test_byte_support_accepts_alternate_bpe_and_partial_utf8_prefixes():
    env = text_env(AlternatePieces())
    assert env.recoverable([0], [2, env.vocab.end_answer])  # a + b instead of canonical ab
    assert env.target_reason("ab", [0], 2) is None
    assert env.target_reason("ab", [1], 8) == "incompatible_answer_prefix"
    assert env.target_reason("é", [3], 2) is None  # prefix byte c3 is not yet decodable alone
    assert env.recoverable([3], [3, 4, env.vocab.end_answer])


def test_shortest_segmentation_includes_terminator_and_actual_horizon():
    env = text_env(AlternatePieces())
    assert env.minimum_tokens(b"ab") == 1
    assert env.minimum_tokens(b"aba") == 2
    assert env.minimum_tokens(b"x") is None
    assert env.target_reason("ab", [], 2) is None
    assert env.target_reason("ab", [], 1) == "answer_horizon"
    assert env.target_reason("x", [], 32) == "unspellable_answer_suffix"
    assert env.target_reason("ab", [env.vocab.end_answer], 32) == "special_in_fixed_prefix"
    prompts = SimpleNamespace(prompt=lambda row, slots: list(range(125)))
    assert env.remaining_steps(prompts, 0, [0]) == 2
    assert env.remaining_steps(prompts, 0, [0], max_len=127) == 1


def test_sum_named_targets_respect_codec_prefix_and_terminating_tokens():
    env = SumEnv(SumTask(), None)
    assert env.target_reason(-1, [], 10) == "not_nonnegative_integer"
    assert env.target_reason(10000, [], 10) == "codec_overflow"
    assert env.target_reason(7, [], 4) is None  # ANSWER,7,END_ANSWER,EOS
    assert env.target_reason(7, [], 3) == "answer_horizon"
    assert env.target_reason(7, [ANSWER, 0], 3) is None  # leading zeroes grade as the same integer
    assert env.target_reason(7, [ANSWER, 1], 3) == "incompatible_answer_prefix"
    assert env.target_reason(7, [ANSWER, 7, END_ANSWER], 1) is None
    assert env.target_reason(8, [ANSWER, 7, END_ANSWER], 1) == "wrong_answer_already_committed"
    assert env.target_reason(7, [EOS], 10) == "terminated_or_malformed_prefix"


def test_probability_gradient_and_negative_objective_have_expected_signs():
    action = torch.tensor(0.3, dtype=torch.float64, requires_grad=True)
    correct = torch.stack([action, -action]).softmax(0)[0]
    ascent = torch.autograd.grad(correct, action, retain_graph=True)[0]
    minimized_objective = torch.autograd.grad(-correct, action)[0]
    assert ascent > 0 and minimized_objective < 0
    torch.testing.assert_close(ascent, -minimized_objective)
