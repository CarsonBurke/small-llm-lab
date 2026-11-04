from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
import torch

from postraining.latent_jepa import vocab as V
from postraining.latent_jepa.model import Decoder, LatentConfig, LatentModel, TokenLM
from postraining.latent_jepa.text import (ANSWER_REGION, PROMPT, SLOT_REGION, WEB, Episodes, Ragged, TextCorpus,
                                          episode_ids, episode_rollout, parse_answer, prompt_ids, sha256_file, word_cut,
                                          token_episode_rollout)

BYTES = V.Bytes()

SMALL = dict(vocab=V.VOCAB, pad_id=V.PAD, dim=32, heads=2, encoder_layers=1, predictor_layers=2, latent_dim=16,
             projector_hidden=64, inverse_hidden=64, anchor="prototype")


def fake_corpus(root, n=40, modulus=None):
    """A byte corpus of web text and ``a + b`` DeepMind rows; ``modulus``
    asks for the sum mod ``modulus`` instead, a small answer space a briefly
    pretrained model sometimes guesses (mixed-reward RL groups)."""
    root.mkdir()
    rng = np.random.default_rng(0)
    docs = [[V.EOT, *BYTES.encode("doc %d " % i * rng.integers(3, 30))] for i in range(200)]
    web = np.array([t for d in docs for t in d], dtype=np.uint16)
    np.save(root / "web_train.npy", web)
    np.save(root / "web_val.npy", web[:5000])
    rows = []
    for split in ("train", "dev", "sealed"):
        for i in range(n):
            a, b = int(rng.integers(0, 100)), int(rng.integers(0, 100))
            rows.append({"problem_id": f"{split}{i}", "module": f"m{i % 3}", "split": split,
                         "question": f"What is {a} + {b}?" if modulus is None else f"What is ({a} + {b}) mod {modulus}?",
                         "answer": str(a + b if modulus is None else (a + b) % modulus), "gradable": i % 3 != 2})
    pd.DataFrame(rows).to_parquet(root / "dm.parquet")
    outputs = {f: {"sha256": sha256_file(root / f), "bytes": (root / f).stat().st_size}
               for f in ("web_train.npy", "web_val.npy", "dm.parquet")}
    (root / "manifest.json").write_text(json.dumps({"schema": "latent_jepa_byte_corpus/v1", "vocab": BYTES.contract(),
                                                    "outputs": outputs}))
    return root


def corpus(root, seed=0, slots=2):
    return TextCorpus(root, seq_len=64, dm_fraction=0.5, gradable_weight=2.0, slots=slots, seed=seed)


def test_episode_layout_and_answer_parsing():
    ids, regions = episode_ids(BYTES, b"1+1?", b"2", slots=2)
    assert ids == [V.EOT, *b"1+1?", V.THINK, V.SLOT, V.SLOT, V.END_THINK, V.ANSWER, ord("2"), V.END_ANSWER]
    assert regions[:8] == [PROMPT] * 6 + [SLOT_REGION] * 2 and regions[-2:] == [ANSWER_REGION] * 2
    assert prompt_ids(BYTES, b"1+1?", 2) == ids[:-2]
    assert parse_answer(BYTES, [ord("4"), ord("2"), V.END_ANSWER, 7]) == "42"
    assert parse_answer(BYTES, [ord("4")]) is None
    assert parse_answer(BYTES, [V.SLOT, V.END_ANSWER]) is None
    assert parse_answer(BYTES, [0xFF, V.END_ANSWER]) is None


def test_ragged_take_matches_rows():
    rows = [[1, 2, 3], [], [4], [5, 6], [7, 8, 9, 10]]
    r = Ragged.from_lists(rows)
    assert r.flat.dtype == np.uint16 and r.lengths.tolist() == [3, 0, 1, 2, 4]
    for index in ([0, 2, 3], [4, 0, 4, 1], [], [1, 3, 4]):
        got = r.take(index)
        assert [got[i].tolist() for i in range(len(got))] == [rows[i] for i in index]


def test_corpus_rejects_tampered_outputs(tmp_path):
    root = fake_corpus(tmp_path / "c")
    corpus(root)
    np.save(root / "web_val.npy", np.zeros(10, dtype=np.uint16))
    with pytest.raises(SystemExit):
        corpus(root)


def test_batches_pack_whole_episodes_and_resume_exactly(tmp_path):
    c = corpus(fake_corpus(tmp_path / "c"))
    b = c.batches(8, 3, "cpu")
    assert b["tokens"].shape == (3, 8, 64)
    assert torch.equal(b["valid"], b["tokens"] != V.PAD)
    dm = b["tokens"][:, :4].reshape(-1, 64)
    assert (dm[:, 0] == V.EOT).all()
    for row, reg in zip(dm.tolist(), b["regions"][:, :4].reshape(-1, 64).tolist()):
        # Every episode in a row is complete: as many </answer> as <eot>.
        assert row.count(V.EOT) == row.count(V.END_ANSWER) >= 1
        assert all(r == -1 for t, r in zip(row, reg) if t == V.PAD)
    assert (b["regions"][:, 4:] == WEB).all()
    seg = b["segments"]
    assert ((seg[..., 1:] - seg[..., :-1]) == (b["tokens"][..., 1:] == V.EOT).long()).all()
    state = c.state()
    nxt = c.batches(8, 2, "cpu")
    c.set_state(state)
    again = c.batches(8, 2, "cpu")
    assert all(torch.equal(nxt[k], again[k]) for k in nxt)
    other = corpus(tmp_path / "c", seed=1).batches(8, 3, "cpu")
    assert not torch.equal(other["tokens"], b["tokens"])


def test_validation_panel_is_fixed_and_uses_dev(tmp_path):
    c = corpus(fake_corpus(tmp_path / "c"))
    a, b = c.validation(6, "cpu"), c.validation(6, "cpu")
    assert all(torch.equal(a[k], b[k]) for k in a)
    texts = c.vocab.render(a["tokens"][0].tolist())
    assert any(q in texts for q in c.splits["dev"].questions)


def _episodes(n=5):
    qs = ["What is 1 + 22?", "Sort 3, 1.", "What is 7?", "Calculate 123 - 4 + 5 - 6.", "x"]
    return episodes(qs[:n], ["23", "1, 3", "7", "118", "y"][:n])


def episodes(questions, answers):
    n = len(questions)
    return Episodes.from_frame(BYTES, pd.DataFrame({"question": questions, "answer": answers, "module": ["a"] * n,
                                                    "gradable": [True] * n}))


def test_episode_rollout_is_its_own_full_forward():
    """Left-padded, cached free run == each episode's own full forward over
    [prompt encoder latents, generated latents] at positions 0.."""
    torch.manual_seed(0)
    model = LatentModel(LatentConfig(**SMALL)).eval()
    decoder = Decoder(16, V.VOCAB).eval()
    eps = _episodes()
    run = episode_rollout(model, decoder, eps, slots=2, max_answer=6, noise_scale=0.5,
                          generator=torch.Generator().manual_seed(1))
    for i, prompt in enumerate(run.prompts):
        n = int(run.valid[i].sum())
        e = model.encode(torch.tensor([prompt]))
        seq = torch.cat([e, run.latents[i : i + 1, : n - 1]], 1)
        mu, _ = model.predict(seq)
        torch.testing.assert_close(run.means[i, :n], mu[0, len(prompt) - 1 :], atol=1e-5, rtol=1e-5)
    assert run.rewards.shape == (5,)
    bottleneck = episode_rollout(model, decoder, eps, slots=2, max_answer=6, bottleneck=True)
    for i, prompt in enumerate(bottleneck.prompts):
        n = int(bottleneck.valid[i].sum())
        text = torch.tensor([prompt + bottleneck.tokens[i, : n - 1].tolist()])
        mu, _ = model.predict(model.encode(text))
        torch.testing.assert_close(bottleneck.means[i, :n], mu[0, len(prompt) - 1 :], atol=1e-5, rtol=1e-5)


def test_token_episode_rollout_is_greedy_on_the_full_forward():
    torch.manual_seed(0)
    lm = TokenLM(V.VOCAB, 32, 2, 2, 128).eval()
    run = token_episode_rollout(lm, _episodes(), slots=1, max_answer=5)
    for i, prompt in enumerate(run.prompts):
        n = int(run.valid[i].sum())
        seq = torch.tensor([prompt + run.tokens[i, :n].tolist()])
        greedy = lm(seq[:, :-1]).argmax(-1)[0, len(prompt) - 1 :]
        assert torch.equal(greedy, run.tokens[i, :n])


def _never_answers(latent_dim):
    """A decoder that always emits the byte 'x' (never </answer>)."""
    decoder = Decoder(latent_dim, V.VOCAB).eval()
    with torch.no_grad():
        decoder.net.weight.zero_()
        decoder.net.bias.fill_(-10.0)
        decoder.net.bias[ord("x")] = 10.0
    return decoder


def test_rollout_rows_stop_at_their_own_window_end():
    """A long prompt in the panel does not shorten a short prompt's answer
    budget; each row stops where its own window ends."""
    cfg = LatentConfig(**{**SMALL, "max_len": 32})
    model = LatentModel(cfg).eval()
    eps = episodes(["What is 1 + 2 + 3?", "x"], ["15", "y"])
    lengths = [len(eps.prompt(i, 2)) for i in range(len(eps))]
    run = episode_rollout(model, _never_answers(16), eps, slots=2, max_answer=12)
    assert run.valid.sum(1).tolist() == [min(12, 32 - n) for n in lengths]
    lm = TokenLM(V.VOCAB, 32, 2, 2, 32).eval()
    with torch.no_grad():
        lm.embed.weight.zero_()  # uniform logits: argmax is id 0, never </answer>
    tok = token_episode_rollout(lm, eps, slots=2, max_answer=12)
    assert tok.valid.sum(1).tolist() == [min(12, 32 - n) for n in lengths]
    with pytest.raises(ValueError):
        episode_rollout(model, _never_answers(16), episodes(["q" * 40], ["a"]), slots=2)


def test_bench_panels_hold_only_episodes_that_fit_a_row():
    eps = episodes(["short?", "l" * 80], ["1", "2"])
    fit = eps.fitting(64, 2)
    assert fit.questions == ["short?"] and fit.question_ids[0].tolist() == list(b"short?")
    assert eps.lengths(2).tolist() == [len(eps.ids(i, 2)[0]) for i in range(2)]


def test_word_cut_keeps_whole_words_within_the_limit():
    assert word_cut(b"short doc", 20, complete=True) == 9
    assert word_cut(b"short doc", 9, complete=False) == 5  # the document goes on
    assert word_cut(b"one two three", 9, complete=True) == 7  # " three" would end past 9
    assert word_cut(b"a\xc2\xa0 b c", 6, complete=False) == 5
    assert word_cut(b"a\xc2\xa0 b c", 5, complete=False) == 0  # a space after NBSP is no boundary
    assert word_cut("x é yz".encode(), 5, complete=False) == 4
    assert word_cut("x é yz".encode(), 3, complete=False) == 1  # a cut "é" is dropped, not split
    assert word_cut(b"nospaceatall", 5, complete=True) == 0
