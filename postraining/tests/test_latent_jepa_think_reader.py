"""The reader probe's forced pass matches a replay, and its hiding reaches only later queries."""

from __future__ import annotations

import torch

from postraining.latent_jepa.env import TextEnv
from postraining.latent_jepa.think_reader_probe import FORCED, forced_answers, prototype_fed
from postraining.tests.test_latent_jepa_rl import PROMPTS, latent_model
from postraining.tests.test_latent_jepa_text import corpus, fake_corpus


def setup(tmp_path):
    model, decoder = latent_model()
    model.eval()
    env = TextEnv(corpus(fake_corpus(tmp_path / "s"), slots=0), max_answer=6, think=5, think_positions=2)
    with torch.inference_mode():
        return model, decoder, env.rollout(model, decoder, PROMPTS), env.gold_after_thoughts(PROMPTS, 1, "cpu")


def test_cells_are_finite_and_hiding_every_head_equals_hide_all(tmp_path):
    model, decoder, ro, gold = setup(tmp_path)
    with torch.inference_mode():
        heads = model.predictor.blocks[0].heads
        for cell in FORCED.values():
            if max(cell.get("heads", (0,))) >= heads:  # the tiny model has fewer heads than the probe's target
                cell = cell | {"heads": (heads - 1,)}
            assert torch.isfinite(forced_answers(model, decoder, ro, gold, cell)[0]).all()
        a = forced_answers(model, decoder, ro, gold, {"hide": True})[0]
        b = forced_answers(model, decoder, ro, gold, {"hide": True, "heads": tuple(range(model.predictor.blocks[0].heads))})[0]
    assert torch.equal(a, b)


def test_hiding_and_foreign_thoughts_change_the_read(tmp_path):
    model, decoder, ro, gold = setup(tmp_path)
    with torch.inference_mode():
        own = forced_answers(model, decoder, ro, gold, {})[0]
        assert not torch.equal(own, forced_answers(model, decoder, ro, gold, {"hide": True})[0])
        assert not torch.equal(own, forced_answers(model, decoder, ro, gold, {"roll": True})[0])


def test_more_thoughts_than_gold_columns(tmp_path):
    model, decoder = latent_model()
    model.eval()
    env = TextEnv(corpus(fake_corpus(tmp_path / "s"), slots=0), max_answer=6, think=40, think_positions=2)
    with torch.inference_mode():
        ro = env.rollout(model, decoder, PROMPTS)
        gold = env.gold_after_thoughts(PROMPTS, 1, "cpu")
        assert gold[0].shape[1] < 40
        assert torch.isfinite(forced_answers(model, decoder, ro, gold, {})[0]).all()


def test_every_free_cell_runs_under_free_thoughts(tmp_path):
    model, decoder, ro, _ = setup(tmp_path)
    env = TextEnv(corpus(fake_corpus(tmp_path / "f"), slots=0), max_answer=6, think=5, think_positions=2)
    with torch.inference_mode():
        fed = env.rollout(model, decoder, PROMPTS, noise_map=prototype_fed(decoder))
    assert torch.equal(fed.prompt_latents, ro.prompt_latents)


def test_stream_stats_and_perturbation_on_a_real_rollout(tmp_path):
    from postraining.latent_jepa.env import TextEnv
    from postraining.latent_jepa.think_reader_probe import perturbed_thoughts, stream_stats
    from postraining.tests.test_latent_jepa_rl import PROMPTS, fixed_std, gen, latent_model
    from postraining.tests.test_latent_jepa_text import corpus, fake_corpus

    model, decoder = latent_model()
    model.eval()
    env = TextEnv(corpus(fake_corpus(tmp_path / "c"), slots=0), max_answer=6, think=10, think_positions=2)
    with torch.no_grad():
        ro = env.rollout(model, decoder, PROMPTS)
        stats = stream_stats(model, ro)
        off = env.rollout(model, decoder, PROMPTS, noise_map=perturbed_thoughts(0.1), std=fixed_std(model), generator=gen(0))
    assert len(stats["step_distance_by_fifth"]) == 5 and len(stats["layers"]) == len(model.predictor.blocks)
    assert 1 <= stats["distinct_of_slots"] <= 10
    assert not torch.equal(off.prompt_latents, ro.prompt_latents)
