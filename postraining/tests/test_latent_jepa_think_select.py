"""The selector's tie rule, the archive's exclusions, and the features on a real rollout."""

from __future__ import annotations

import numpy as np
import torch

from postraining.latent_jepa.env import TextEnv
from postraining.latent_jepa.rl import latent_policy
from postraining.latent_jepa.think_select_probe import SAMPLES, archive, candidate_features, fit, majority, pool, selected, stack
from postraining.tests.test_latent_jepa_rl import PROMPTS, fixed_std, gen, latent_model
from postraining.tests.test_latent_jepa_text import corpus, fake_corpus


def test_a_prefix_of_candidates_selects_among_itself():
    reward = torch.tensor([[0.0, 0.0, 1.0]])
    score = torch.tensor([[0.0, 1.0, 2.0]])
    assert selected(score[:, :2], reward[:, :2]).tolist() == [0.0]
    assert selected(score, reward).tolist() == [1.0]


def test_ties_go_to_the_mean_candidate():
    reward = torch.tensor([[0.0, 1.0, 1.0], [1.0, 0.0, 0.0]])
    assert selected(torch.zeros(2, 3), reward).tolist() == [0.0, 1.0]
    assert selected(torch.tensor([[0.0, 2.0, 1.0], [1.0, 0.0, 0.0]]), reward).tolist() == [1.0, 1.0]


def test_a_learnable_label_fits():
    torch.manual_seed(0)
    x = torch.randn(4000, 8)
    y = (x[:, 0] > 0).float()
    assert ((fit(x, y)(x) > 0).float() == y).float().mean() > 0.95


def test_archive_reads_only_its_sets_and_majority_counts():
    assert archive(np.array([[1, 2], [3, 4]]), [{2}, set()]).tolist() == [[False, True], [False, False]]
    assert majority(["a", "b", "b"]) == 1 and majority([None, None, "b"]) == 0


def test_pool_shapes_and_mean_candidate_first(tmp_path):
    model, decoder = latent_model()
    model.eval()
    env = TextEnv(corpus(fake_corpus(tmp_path / "c"), slots=0), max_answer=6)
    std = fixed_std(model)
    with torch.no_grad():
        feats, det, sam, det_a, sam_a = pool(env, model, std, decoder, True, PROMPTS, 3, latent_policy, "cpu")
    x = stack(feats["model"])
    assert x.shape[:2] == (len(PROMPTS), SAMPLES + 1)
    assert sam.shape == (len(PROMPTS), SAMPLES) and len(sam_a) == len(PROMPTS) * SAMPLES
    assert stack(feats["surface"]).shape[:2] == (len(PROMPTS), SAMPLES + 1)
