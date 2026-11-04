"""Static-KV decoding (``latent_jepa.decode``) against the dict-cache
rollout it replaces.

Tolerances, fixed before measurement. The actor is IEEE fp32. Every
attention reads exactly the keys written so far (views of the static
buffers, with the dict caches' shapes and values) through the same
kernels, so the two paths can differ at most by a kernel's response to a
strided view:

- per tensor, max |static - eager| <= ``ATOL_SCALE`` * max(1, max |eager|)
  for the predictor's mu and hidden state, the decoder's logits and log
  probabilities, and every recorded rollout tensor (latents, means, noise,
  thought means and noise, prompt latents);
- tokens, validity, answers and rewards equal exactly (a flipped argmax
  would be a trajectory change, not rounding);
- the noise draws equal bitwise: the generator is consumed in the same
  order by the same kernels.

The CUDA graph path is held to the same tolerances by the CUDA tests at
the end (run through mlq); on the real checkpoint and batch the in-run
measurement (perf_ljepa_20261029/tools/step_parity.py) is bitwise."""

from __future__ import annotations

import pytest
import torch

from postraining.latent_jepa import decode as D
from postraining.latent_jepa import policy as P
from postraining.latent_jepa import vocab as V
from postraining.latent_jepa.decode import StaticDecoder, static_decoder
from postraining.latent_jepa.model import Decoder, LatentConfig, LatentModel, padded_mask
from postraining.latent_jepa.text import _left_pad, episode_rollout
from postraining.tests.test_latent_jepa_text import SMALL, _episodes

ATOL_SCALE = 1e-5


def close(new: torch.Tensor, ref: torch.Tensor, what: str):
    bound = ATOL_SCALE * max(1.0, float(ref.abs().max())) if ref.numel() else 0.0
    err = float((new.double() - ref.double()).abs().max()) if ref.numel() else 0.0
    assert new.shape == ref.shape and err <= bound, f"{what}: max abs error {err:.3g} > {bound:.3g}"


def model_and_decoder(seed=0, max_len=None):
    torch.manual_seed(seed)
    cfg = dict(SMALL) if max_len is None else {**SMALL, "max_len": max_len}
    return LatentModel(LatentConfig(**cfg)).eval(), Decoder(16, V.VOCAB).eval()


def compare(a, b):
    for name in ("tokens", "valid", "rewards"):
        assert torch.equal(getattr(a, name), getattr(b, name)), name
    assert a.answers == b.answers
    assert torch.equal(a.noise, b.noise)
    for name in ("latents", "means", "prompt_latents"):
        close(getattr(a, name), getattr(b, name), name)
    if a.think:
        assert torch.equal(a.think_noise, b.think_noise)
        close(a.think_means, b.think_means, "think_means")


@pytest.mark.parametrize("think", [False, True])
@pytest.mark.parametrize("horizon", [False, True])
def test_static_rollout_matches_the_dict_cache_rollout(think, horizon):
    model, decoder = model_and_decoder()
    std = P.ThoughtStd(model.cfg.dim, model.cfg.latent_dim, 0.5).requires_grad_(False)
    eps, group = _episodes(), 3
    runs = []
    for static in (True, False):
        kw = dict(slots=3, max_answer=6, std=std, generator=torch.Generator().manual_seed(1), group=group,
                  think=think, static_kv=static)
        if horizon:
            kw["horizon"] = torch.tensor([1, 2, 3, 4, 6] * group).view(group, -1).T.reshape(-1)
        runs.append(episode_rollout(model, decoder, eps, **kw))
    compare(*runs)


def test_static_rollout_matches_with_a_sampled_decoder():
    model, decoder = model_and_decoder(1)
    std = P.ThoughtStd(model.cfg.dim, model.cfg.latent_dim, 0.5).requires_grad_(False)
    runs = [episode_rollout(model, decoder, _episodes(), slots=2, max_answer=6, std=std, group=4, think=True,
                            generator=torch.Generator().manual_seed(2),
                            decode_generator=torch.Generator().manual_seed(3), static_kv=static)
            for static in (True, False)]
    compare(*runs)


def test_a_step_matches_the_dict_cache_predict_on_fixed_inputs():
    """(a) on fixed inputs: mu, the hidden state, the decoder's logits and log
    probabilities of a sequence of one-latent steps after a prefill."""
    model, decoder = model_and_decoder(2)
    g = torch.Generator().manual_seed(4)
    prompts = [[int(t) for t in torch.randint(0, 200, (n,), generator=g)] for n in (3, 7, 5, 9)]
    tokens, key_valid, positions = _left_pad(prompts, V.PAD, "cpu")
    rows = tokens.shape[0]
    with torch.no_grad():
        e = model.encode(tokens)
        caches = model.new_caches()
        model.predict(e, caches=caches, positions=positions, mask=padded_mask(key_valid))
        dec = StaticDecoder(model, rows)
        dec.load(caches, key_valid)
        kv, last = key_valid, positions[:, -1]
        for j in range(6):
            fed = torch.randn(rows, 1, model.cfg.latent_dim, generator=g)
            pos = (last + j + 1)[:, None]
            kv = torch.cat([kv, torch.ones(rows, 1, dtype=torch.bool)], 1)
            mu_ref, h_ref = model.predict(fed, caches=caches, positions=pos, mask=kv[:, None, None, :])
            mu, h = dec.step(fed, pos)
            close(mu, mu_ref, f"mu step {j}")
            close(h, h_ref, f"h step {j}")
            logits, ref = decoder(mu[:, 0]).float(), decoder(mu_ref[:, 0]).float()
            close(logits, ref, f"logits step {j}")
            close(logits.log_softmax(-1), ref.log_softmax(-1), f"log probs step {j}")


def test_the_static_caches_refuse_to_run_past_their_columns():
    model, _ = model_and_decoder(max_len=16)
    tokens, key_valid, positions = _left_pad([[1] * 15], V.PAD, "cpu")
    with torch.no_grad():
        caches = model.new_caches()
        model.predict(model.encode(tokens), caches=caches, positions=positions, mask=padded_mask(key_valid))
        dec = StaticDecoder(model, 1)
        dec.load(caches, key_valid)
        dec.step(torch.zeros(1, 1, model.cfg.latent_dim), positions[:, -1:])
        with pytest.raises(ValueError, match="columns"):
            dec.step(torch.zeros(1, 1, model.cfg.latent_dim), positions[:, -1:])


def test_a_decoder_is_kept_per_model_row_count_and_column_bucket():
    model, _ = model_and_decoder()
    window = model.cfg.max_len
    a = static_decoder(model, 4, 10)
    assert a.length == window and static_decoder(model, 4, window) is a
    assert static_decoder(model, 5, 10) is not a and static_decoder(model, 5, 10).rows == 5
    assert static_decoder(model_and_decoder()[0], 4, 10) is not static_decoder(model, 4, 10)
    longer = static_decoder(model, 4, window + 1)
    assert longer.length > window and longer.length % 32 == 0 and longer is static_decoder(model, 4, longer.length)


def test_only_the_most_recent_decoders_are_kept():
    model, _ = model_and_decoder()
    kept = [static_decoder(model, rows, 1) for rows in range(2, 2 + D.KEPT_DECODERS)]
    assert all(static_decoder(model, rows, 1) is d for rows, d in zip(range(2, 2 + D.KEPT_DECODERS), kept))
    static_decoder(model, 99, 1)  # drops kept[0], the least recent
    assert static_decoder(model, 2, 1) is not kept[0]
    assert len(D._DECODERS[model]) == D.KEPT_DECODERS


def test_a_dropped_decoder_is_freed_without_the_cycle_collector():
    """A decoder that only the collector could free would be freed at an
    arbitrary point, possibly mid-capture, destroying its graphs there."""
    import gc
    import weakref
    model, _ = model_and_decoder()
    collecting = gc.isenabled()
    gc.disable()
    try:
        dec = StaticDecoder(model, 2)
        ref = weakref.ref(dec)
        del dec
        assert ref() is None
        ref = weakref.ref(static_decoder(model, 6, 1))
        for rows in range(7, 7 + D.KEPT_DECODERS):
            static_decoder(model, rows, 1)  # the last evicts 6
        assert ref() is None
    finally:
        if collecting:
            gc.enable()


def test_static_decoding_is_opt_in():
    import inspect

    from postraining.latent_jepa.env import TextEnv
    assert inspect.signature(episode_rollout).parameters["static_kv"].default is False
    assert inspect.signature(TextEnv).parameters["static_kv"].default is False


def _prefilled(model, rows=2):
    tokens, key_valid, positions = _left_pad([[1, 2, 3]] * rows, V.PAD, "cpu")
    caches = model.new_caches()
    model.predict(model.encode(tokens), caches=caches, positions=positions, mask=padded_mask(key_valid))
    return caches, key_valid


def test_static_decoding_refuses_autocast_and_hooks():
    """A graph cannot read autocast's weight-cast cache, and would run a
    hook once, at capture: both are refused, never silently mishandled."""
    model, _ = model_and_decoder()
    with torch.no_grad():
        caches, key_valid = _prefilled(model)
        dec = StaticDecoder(model, 2)
        with torch.autocast("cpu", torch.bfloat16), pytest.raises(ValueError, match="autocast"):
            dec.load(caches, key_valid)
        handle = model.predictor.blocks[0].register_forward_hook(lambda *_: None)
        try:
            with pytest.raises(ValueError, match="hooks"):
                dec.load(caches, key_valid)
        finally:
            handle.remove()
        dec.load(caches, key_valid)


@pytest.mark.parametrize("think", [False, True])
def test_a_padded_batch_may_write_more_columns_than_the_window(think):
    """Rows are left-padded to the longest prompt and each stops at its own
    window end, so a short row keeps stepping after the batch's columns
    pass ``max_len``: the static buffers must hold them, as the dict
    caches do."""
    from postraining.tests.test_latent_jepa_text import _never_answers, episodes
    torch.manual_seed(5)
    model = LatentModel(LatentConfig(**{**SMALL, "max_len": 32})).eval()
    std = P.ThoughtStd(model.cfg.dim, model.cfg.latent_dim, 0.5).requires_grad_(False)
    eps = episodes(["What is 1 + 2 + 3?", "x"], ["15", "y"])
    runs = [episode_rollout(model, _never_answers(16), eps, slots=2, max_answer=12, std=std, think=think, group=2,
                            generator=torch.Generator().manual_seed(6), static_kv=static) for static in (True, False)]
    assert runs[0].prompt_tokens.shape[1] + runs[0].tokens.shape[1] - 1 > model.cfg.max_len
    compare(*runs)


# -- CUDA: the captured graph (through mlq) ------------------------------------

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graph path")


@cuda
@pytest.mark.parametrize("think", [False, True])
def test_cuda_graph_rollout_matches_the_dict_cache_rollout(think):
    torch.backends.cuda.matmul.allow_tf32 = False
    model, decoder = model_and_decoder(3)
    model, decoder = model.cuda(), decoder.cuda()
    std = P.ThoughtStd(model.cfg.dim, model.cfg.latent_dim, 0.5).requires_grad_(False).cuda()
    runs = [episode_rollout(model, decoder, _episodes(), slots=3, max_answer=6, std=std, group=8, think=think,
                            generator=torch.Generator("cuda").manual_seed(1), static_kv=static)
            for static in (True, False)]
    compare(*runs)


@cuda
def test_cuda_graph_reads_in_place_updates_and_recaptures_moved_weights():
    """An in-place weight update is read by the next replay; a replaced
    parameter tensor triggers a fresh capture at the next rollout."""
    torch.backends.cuda.matmul.allow_tf32 = False
    model, decoder = model_and_decoder(4)
    model, decoder = model.cuda(), decoder.cuda()
    std = P.ThoughtStd(model.cfg.dim, model.cfg.latent_dim, 0.5).requires_grad_(False).cuda()

    def both():
        return [episode_rollout(model, decoder, _episodes(), slots=3, max_answer=6, std=std, group=4, think=True,
                                generator=torch.Generator("cuda").manual_seed(1), static_kv=static)
                for static in (True, False)]

    compare(*both())
    with torch.no_grad():
        for p in model.predictor.parameters():
            p.add_(0.05 * torch.randn_like(p))
    compare(*both())
    blk = model.predictor.blocks[0]
    blk.qkv.weight = torch.nn.Parameter(blk.qkv.weight.detach() * 1.1)
    compare(*both())


@cuda
def test_cuda_graphs_are_captured_again_when_the_matmul_precision_changes():
    torch.backends.cuda.matmul.allow_tf32 = False
    model, decoder = model_and_decoder(5)
    model, decoder = model.cuda(), decoder.cuda()
    std = P.ThoughtStd(model.cfg.dim, model.cfg.latent_dim, 0.5).requires_grad_(False).cuda()

    def run(static):
        return episode_rollout(model, decoder, _episodes(), slots=3, max_answer=6, std=std, group=4, think=True,
                               generator=torch.Generator("cuda").manual_seed(1), static_kv=static)

    run(True)
    dec = next(iter(D._DECODERS[model].values()))
    before = dict(dec.graphs)
    try:
        torch.backends.cuda.matmul.allow_tf32 = True
        compare(run(True), run(False))
        assert all(dec.graphs[n] is not before[n] for n in before if n in dec.graphs)
    finally:
        torch.backends.cuda.matmul.allow_tf32 = False


@cuda
def test_cuda_graph_rollouts_across_evicted_decoders_match():
    """Three row counts in turn (more than the decoders kept): every
    eviction destroys its graphs outside the next decoder's captures."""
    torch.backends.cuda.matmul.allow_tf32 = False
    model, decoder = model_and_decoder(6)
    model, decoder = model.cuda(), decoder.cuda()
    std = P.ThoughtStd(model.cfg.dim, model.cfg.latent_dim, 0.5).requires_grad_(False).cuda()
    for group in (4, 8, 2, 4, 8, 2):
        compare(*[episode_rollout(model, decoder, _episodes(), slots=3, max_answer=6, std=std, group=group,
                                  think=True, generator=torch.Generator("cuda").manual_seed(group), static_kv=static)
                  for static in (True, False)])


@cuda
def test_a_kept_decoder_replays_after_another_is_evicted():
    """Rows X, Y, Z, Y, X, Y: each arrival evicts (with more than one kept,
    a kept decoder's graphs replay after another's are destroyed: a cuBLAS
    workspace shared across captures would have lived in the first's pool)."""
    torch.backends.cuda.matmul.allow_tf32 = False
    model, decoder = model_and_decoder(7)
    model, decoder = model.cuda(), decoder.cuda()
    std = P.ThoughtStd(model.cfg.dim, model.cfg.latent_dim, 0.5).requires_grad_(False).cuda()
    for group in (64, 32, 16, 32, 64, 32):
        compare(*[episode_rollout(model, decoder, _episodes(), slots=3, max_answer=6, std=std, group=group,
                                  think=True, generator=torch.Generator("cuda").manual_seed(group), static_kv=static)
                  for static in (True, False)])
        torch.cuda.synchronize()
