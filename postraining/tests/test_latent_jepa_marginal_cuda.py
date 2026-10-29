"""``marginal._ExpectedExactMatch``, the CUDA kernels of E[R | z], against
``marginal.reference``, the torch recursion, in float64: forward within
1e-12 absolute, the gradient with respect to logp within
1e-10 max(1, max |reference gradient|), on the real BPE vocabulary's
lattices at the RL batch's shape (1024 rows to the lattice horizon), and
bitwise deterministic under ``torch.use_deterministic_algorithms``."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from postraining.latent_jepa import marginal as M
from postraining.latent_jepa import vocab as V
from postraining.tests.test_latent_jepa_marginal import TinyVocab, brute_force

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA kernels")

CORPUS = Path("/home/marvin/Documents/repositories/parameter-golf/data/datasets/latent_tokens_mathmix_v1")
FORWARD_ATOL = 1e-12
GRAD_SCALE = 1e-10
ROWS, GROUP = 1024, 16


@pytest.fixture(scope="module")
def corpus():
    if not (CORPUS / "manifest.json").exists():
        pytest.skip("the RL corpus is not on this machine")
    vocab = V.from_contract(json.loads((CORPUS / "manifest.json").read_text())["vocab"], CORPUS)
    frame = pd.read_parquet(CORPUS / "dm.parquet", columns=["split", "answer"])
    return vocab, frame.loc[frame["split"] == "train", "answer"].tolist()


def lattice_answers(answers, seed: int) -> list[str]:
    """64 golds x 16 rows: the four longest, four single-byte, the rest drawn."""
    rng = np.random.default_rng(seed)
    lengths = np.fromiter((len(a.encode()) for a in answers), int, len(answers))
    longest = np.argsort(-lengths, kind="stable")[:4]
    single = np.flatnonzero(lengths == 1)[:4]
    picks = np.concatenate([longest, single, rng.choice(len(answers), ROWS // GROUP - 8, replace=False)])
    return [answers[i] for i in picks for _ in range(GROUP)]


def batch(vocab, answers, seed: int, confident: bool = False):
    """``ROWS`` rows of 64 prompts x 16, the longest and single-byte golds
    among them; random log-softmax slots, each row's gold spelling boosted
    by a per-row amount (``confident``: probabilities within ~1e-17 of 1);
    valid prefixes to the horizon, shorter, or empty."""
    gold = lattice_answers(answers, seed)
    lattice = M.LatticeBuilder(vocab)(gold, "cuda")
    slots = lattice.max_length + 1
    g = torch.Generator().manual_seed(seed)
    logits = torch.randn(ROWS, slots, vocab.size, generator=g, dtype=torch.float64)
    boost = torch.full((ROWS,), 40.0, dtype=torch.float64) if confident else torch.rand(ROWS, generator=g,
                                                                                         dtype=torch.float64) * 14
    for r, answer in enumerate(gold):
        for j, t in enumerate([*vocab.encode(answer), vocab.end_answer]):
            logits[r, j, t] += boost[r]
    horizon = lattice.horizon.cpu()
    kind = torch.randint(0, 4, (ROWS,), generator=g)
    short = (torch.rand(ROWS, generator=g) * horizon).long()
    room = torch.where(kind == 0, horizon, torch.where(kind == 1, short, torch.where(kind == 2, 0, slots)))
    room[:GROUP] = 0  # a whole group with no slots
    valid = torch.arange(slots)[None] < room[:, None]
    weight = torch.randn(ROWS, generator=g, dtype=torch.float64)
    return logits.log_softmax(-1).cuda(), valid.cuda(), lattice, weight.cuda()


def compare(logp, valid, lattice, weight):
    logp = logp.detach().requires_grad_()
    ref = M.reference(logp, valid, lattice)
    (ref_grad,) = torch.autograd.grad((ref * weight).sum(), logp)
    out = M.expected_exact_match(logp, valid, lattice)
    (grad,) = torch.autograd.grad((out * weight).sum(), logp)
    forward = float((out - ref).detach().abs().max())
    backward = float((grad - ref_grad).abs().max())
    scale = max(1.0, float(ref_grad.abs().max()))
    print(f"forward max err {forward:.3e}; grad max err {backward:.3e} (bound {GRAD_SCALE * scale:.3e}); "
          f"max E[R|z] {float(ref.max()):.6f}, mean {float(ref.mean()):.4e}")
    assert out.dtype == torch.float64 and grad.dtype == logp.dtype
    assert forward <= FORWARD_ATOL
    assert backward <= GRAD_SCALE * scale
    return ref, out, grad


@pytest.mark.parametrize("confident", [False, True])
def test_kernels_match_the_reference_on_real_lattices(corpus, confident):
    vocab, answers = corpus
    logp, valid, lattice, weight = batch(vocab, answers, seed=11 + confident, confident=confident)
    ref, _, _ = compare(logp, valid, lattice, weight)
    if confident:  # rows with the slots their boosted spelling needs score ~1; rows short of it ~0
        needed = torch.tensor([len(vocab.encode(a)) + 1 for a in lattice_answers(answers, seed=12)], device="cuda")
        enough = valid.sum(1) >= needed
        assert float(ref[enough].min()) > 1 - 1e-9 and float(ref[~enough].max()) < 1e-12


def test_kernels_match_the_reference_at_the_production_dtype(corpus):
    """float32 logp, as the decoder's: the same float64 recursion, so the
    forward meets the float64 bound; the gradient is rounded to float32 once."""
    vocab, answers = corpus
    logp, valid, lattice, weight = batch(vocab, answers, seed=13)
    logp = logp.float().requires_grad_()
    ref = M.reference(logp, valid, lattice)
    (ref_grad,) = torch.autograd.grad((ref * weight).sum(), logp)
    out = M.expected_exact_match(logp, valid, lattice)
    (grad,) = torch.autograd.grad((out * weight).sum(), logp)
    assert float((out - ref).abs().max()) <= FORWARD_ATOL
    torch.testing.assert_close(grad, ref_grad, rtol=2 ** -22, atol=float(ref_grad.abs().max()) * 2 ** -23)


def test_kernels_are_deterministic(corpus):
    vocab, answers = corpus
    logp, valid, lattice, weight = batch(vocab, answers, seed=17)
    before = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(True)
    try:
        runs = []
        for _ in range(3):
            x = logp.detach().requires_grad_()
            out = M.expected_exact_match(x, valid, lattice)
            (grad,) = torch.autograd.grad((out * weight).sum(), x)
            runs.append((out, grad))
    finally:
        torch.use_deterministic_algorithms(before)
    for out, grad in runs[1:]:
        assert torch.equal(out, runs[0][0]) and torch.equal(grad, runs[0][1])


def test_no_grad_forward_matches_and_records_nothing(corpus):
    vocab, answers = corpus
    logp, valid, lattice, _ = batch(vocab, answers, seed=19)
    with torch.no_grad():
        out = M.expected_exact_match(logp.requires_grad_(), valid, lattice)
    assert out.grad_fn is None
    assert float((out - M.reference(logp.detach(), valid, lattice)).abs().max()) <= FORWARD_ATOL


@pytest.mark.parametrize("gold", ["aba", "ab", "b", ""])
def test_kernels_are_the_enumerated_expectation(gold):
    """The CPU test's brute force, on the kernels: every segmentation of a
    vocabulary whose tokens overlap (and repeat within one lattice slot)."""
    vocab = TinyVocab()
    rows, slots = 4, 5
    g = torch.Generator().manual_seed(1)
    logp = torch.randn(rows, slots, vocab.size, generator=g, dtype=torch.float64).log_softmax(-1)
    valid = torch.arange(slots)[None] < torch.tensor([5, 4, 2, 1])[:, None]
    lattice = M.LatticeBuilder(vocab)([gold] * rows, "cuda")
    out = M.expected_exact_match(logp.cuda(), valid.cuda(), lattice)
    torch.testing.assert_close(out.cpu(), brute_force(logp.exp(), valid, gold.encode(), vocab), rtol=1e-9, atol=1e-15)


def test_kernels_gradcheck():
    vocab = TinyVocab()
    g = torch.Generator().manual_seed(2)
    logits = torch.randn(4, 6, vocab.size, generator=g, dtype=torch.float64).cuda().requires_grad_()
    lattice = M.LatticeBuilder(vocab)(["aba", "ba", "a", "ababab"], "cuda")
    valid = (torch.arange(6)[None] < torch.tensor([6, 3, 0, 6])[:, None]).cuda()
    torch.autograd.gradcheck(lambda x: M.expected_exact_match(x.log_softmax(-1), valid, lattice), (logits,),
                             eps=1e-6, atol=1e-8)
    # And against the reference on the same small case, at the stated bounds.
    weight = torch.randn(4, generator=g, dtype=torch.float64).cuda()
    compare(logits.detach().log_softmax(-1), valid, lattice, weight)
