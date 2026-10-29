"""CUDA correctness of the one-pass objective; no efficacy conclusions.

Run only through MLQ. These tests execute real compiled neural forwards and
backwards, including the dynamic cached rollout used by the trainer's dev eval.
"""
from __future__ import annotations

import gc

import numpy as np
import pytest
import torch

from postraining.latent_jepa import vocab as V
from postraining.latent_jepa.model import LatentConfig, LatentModel, TokenLM
from postraining.latent_jepa.sft_onepass import (
    CompiledRolloutActor, Exposure, GoldPolicy, batch_ranges, ce_loss,
    configure_trainable, gold_batch, group_parameters, output_kl,
)
from postraining.latent_jepa.text import Episodes, Ragged, episode_rollout, token_episode_rollout


pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA; submit with MLQ")


@pytest.fixture(autouse=True)
def isolated_compilation_cache():
    # Every production arm is a separate process. Parameterized test instances
    # otherwise share code-object guards and consume one combined graph limit.
    torch._dynamo.reset()
    yield
    torch._dynamo.reset()
    gc.collect()


def episodes():
    vocab = V.Bytes()
    questions, answers = ["1+1?", "Sort 8,2.", "7?"], ["2", "2, 8", "7"]
    return Episodes(vocab, questions, answers, ["arithmetic", "sort", "arithmetic"],
                    np.ones(3, dtype=bool), Ragged.from_lists(vocab.encode_batch(questions)),
                    Ragged.from_lists(vocab.encode_batch(answers)))


def model(arm):
    torch.manual_seed(20261026)
    with torch.device("cuda"):
        if arm == "latent":
            return LatentModel(LatentConfig(
                vocab=V.VOCAB, pad_id=V.PAD, max_len=32, dim=32, heads=2,
                encoder_layers=1, predictor_layers=1, latent_dim=16,
                projector_hidden=64, inverse_hidden=64, anchor="prototype",
                span_weight=0, self_feed_passes=0,
            )).eval()
        return TokenLM(V.VOCAB, 32, 2, 1, 32).eval()


@pytest.mark.parametrize("arm", ["latent", "token"])
@pytest.mark.parametrize("interface", ["frozen", "unfrozen"])
def test_compiled_objective_has_true_module_gradients_and_one_step_changes(arm, interface):
    actor = model(arm)
    names, parameters = configure_trainable(actor, arm, interface)
    assert len(parameters) == len({id(p) for p in parameters})
    before = {name: value.detach().clone() for name, value in actor.named_parameters()}
    policy = GoldPolicy(actor, arm).eval()
    if arm == "latent":
        assert policy.decoder.prototypes is actor.prototypes
        assert sum(p is actor.prototypes for p in parameters) == (interface == "unfrozen")
    else:
        assert sum(p is actor.embed.weight for p in parameters) == (interface == "unfrozen")
    compile_policy = torch.compile(policy, fullgraph=True, dynamic=False)
    data = episodes()
    tokens, valid, targets = gold_batch(data, 0, 32, "cuda")
    for i in range(len(data)):
        predicted = tokens[i, 1:][targets[i]].tolist()
        assert predicted == [*data.answer_ids[i].tolist(), data.vocab.end_answer]
    optimizer = torch.optim.AdamW(parameters, lr=1e-3, weight_decay=0, fused=True)
    with torch.autocast("cuda", torch.bfloat16):
        logits = compile_policy(tokens, valid)
        loss = ce_loss(logits, tokens, targets)
    assert torch.isfinite(loss)
    loss.backward()
    groups = group_parameters(actor, names)
    for name, group in groups.items():
        grads = [p.grad for p in group if p.grad is not None]
        assert grads, f"missing gradient: {name}"
        assert all(torch.isfinite(g).all() for g in grads), name
        assert sum(float(g.float().square().sum()) for g in grads) > 0, name
    frozen = {name for name, p in actor.named_parameters() if not p.requires_grad}
    assert all(p.grad is None for name, p in actor.named_parameters() if name in frozen)
    optimizer.step()
    changed = {name for name, p in actor.named_parameters() if not torch.equal(before[name], p)}
    assert not changed & frozen
    for name in names:
        assert any(key == name or key.startswith(name + ".") for key in changed), name
    with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
        after = compile_policy(tokens, valid)
    kl = output_kl(logits.detach(), after, targets)
    assert torch.isfinite(kl) and float(kl) > 0


@pytest.mark.parametrize("arm", ["latent", "token"])
def test_compiled_policy_is_causal_and_padding_invariant(arm):
    actor = model(arm)
    configure_trainable(actor, arm, "unfrozen")
    policy = torch.compile(GoldPolicy(actor, arm).eval(), fullgraph=True, dynamic=False)
    data = episodes()
    tokens, valid, targets = gold_batch(data, 0, 32, "cuda")
    # Change the first answer token. Its predicting query and all earlier
    # queries must not see that target (including through the local encoder).
    perturbed = tokens.clone()
    answer_position = len(data.prompt(0, 0))
    perturbed[0, answer_position] = ord("9")
    shifted = torch.full_like(tokens, data.vocab.pad)
    shifted_valid = torch.zeros_like(valid)
    shifted_targets = torch.zeros_like(targets)
    offset = 3
    shifted[:, offset:] = tokens[:, :-offset]
    shifted_valid[:, offset:] = valid[:, :-offset]
    shifted_targets[:, offset:] = targets[:, :-offset]
    with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
        original = policy(tokens, valid)
        future_changed = policy(perturbed, valid)
        padded = policy(shifted, shifted_valid)
    torch.testing.assert_close(original[0, :answer_position], future_changed[0, :answer_position], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(original[targets], padded[shifted_targets], atol=2e-3, rtol=2e-3)
    torch.testing.assert_close(ce_loss(original, tokens, targets), ce_loss(padded, shifted, shifted_targets),
                               atol=2e-3, rtol=2e-3)


@pytest.mark.parametrize("arm", ["latent", "token"])
def test_compiled_dynamic_cached_rollouts_match_eager_and_keep_current_readout(arm):
    actor = model(arm)
    configure_trainable(actor, arm, "unfrozen")
    policy = GoldPolicy(actor, arm).eval()
    compiled_actor = CompiledRolloutActor(actor, arm)
    panel = episodes()
    with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
        if arm == "latent":
            eager = episode_rollout(actor, policy.decoder, panel, slots=0, max_answer=4)
            compiled = episode_rollout(compiled_actor, policy.decoder, panel, slots=0, max_answer=4)
            # Changing the shared decoder is visible to subsequent evaluations.
            assert policy.decoder.prototypes is actor.prototypes
        else:
            eager = token_episode_rollout(actor, panel, slots=0, max_answer=4)
            compiled = token_episode_rollout(compiled_actor, panel, slots=0, max_answer=4)
        # A second, smaller batch exercises dynamic shapes and a fresh cache.
        tail = panel.select([2])
        if arm == "latent":
            eager_tail = episode_rollout(actor, policy.decoder, tail, slots=0, max_answer=4)
            compiled_tail = episode_rollout(compiled_actor, policy.decoder, tail, slots=0, max_answer=4)
        else:
            eager_tail = token_episode_rollout(actor, tail, slots=0, max_answer=4)
            compiled_tail = token_episode_rollout(compiled_actor, tail, slots=0, max_answer=4)
        pairs = [(eager, compiled), (eager_tail, compiled_tail)]
        if arm == "latent":
            # Production's initial/final bottleneck diagnostic re-encodes each
            # decoded token in a width-three encoder window, unlike the full
            # prompt encode. Exercise that compile signature at both batches.
            for part in (panel, tail):
                eager_bottleneck = episode_rollout(actor, policy.decoder, part, slots=0, max_answer=4,
                                                   bottleneck=True)
                compiled_bottleneck = episode_rollout(compiled_actor, policy.decoder, part, slots=0,
                                                      max_answer=4, bottleneck=True)
                pairs.append((eager_bottleneck, compiled_bottleneck))
    for reference, actual in pairs:
        assert torch.equal(reference.tokens, actual.tokens)
        assert torch.equal(reference.valid, actual.valid)
        assert torch.equal(reference.rewards, actual.rewards)
        assert reference.answers == actual.answers


def test_actual_tail_batch_updates_each_example_once():
    """An actual final partial batch has one backward/update, with no replay."""
    actor = model("token")
    _, parameters = configure_trainable(actor, "token", "unfrozen")
    policy = torch.compile(GoldPolicy(actor, "token").eval(), fullgraph=True, dynamic=False)
    optimizer = torch.optim.AdamW(parameters, lr=1e-3, weight_decay=0, fused=True)
    data = episodes()
    ids = ["first", "second", "tail"]
    ledger = Exposure(ids)
    for start, end in batch_ranges(3, 2, 2):
        batch = data.select(np.arange(start, end))
        tokens, valid, targets = gold_batch(batch, 0, 32, "cuda")
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", torch.bfloat16):
            loss = ce_loss(policy(tokens, valid), tokens, targets)
        loss.backward()
        optimizer.step()
        ledger.accept(ids[start:end])
    assert ledger.finish() == {
        "dataset_examples": 3, "optimizer_example_exposures": 3,
        "unique_optimizer_examples": 3, "duplicate_optimizer_exposures": 0,
        "optimizer_updates": 2, "dataset_passes": 1,
    }
