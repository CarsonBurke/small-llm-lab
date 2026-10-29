"""``mech_superposition``: the entropy decomposition, its shuffle null, and
exact candidate probabilities on a toy prototype decoder (CPU)."""

from __future__ import annotations

import numpy as np
import torch

from postraining.latent_jepa import mech_superposition as SP
from postraining.latent_jepa import mech_variables as MV


def test_decomposition_separates_superposition_from_trajectories():
    eye = np.eye(4)
    committed = np.stack([eye[i % 4] for i in range(16)])  # each draw sure, draws disagree
    spread = np.full((16, 4), 0.25)  # every draw uniform: one state, many candidates
    a, b = SP.decomposition(committed), SP.decomposition(spread)
    assert np.isclose(a["h_draw"], 0) and np.isclose(a["mutual_information"], np.log(4))
    assert np.isclose(b["h_draw"], np.log(4)) and np.isclose(b["mutual_information"], 0)
    agree = np.stack([eye[0]] * 16)  # all draws sure of one candidate
    rng = np.random.default_rng(0)
    assert np.isclose(SP.decomposition(agree)["mutual_information"], 0)
    assert SP.shuffled_information(agree, rng, 50) > 1.0  # the null would scatter them


class ToyVocab:
    end_answer = 3
    text_ids = 3

    def token_bytes(self, i):
        return [b"1", b"2", b"12"][i]


def test_candidate_probs_sum_over_tokenizations():
    from postraining.latent_jepa.marginal import LatticeBuilder

    lat = LatticeBuilder(ToyVocab())
    protos = torch.eye(4) * 10  # token t's prototype: 10 e_t
    # step 0 favours "12" strongly, step 1 favours </answer>
    means = np.zeros((1, 3, 4), dtype=np.float32)
    means[0, 0, 2] = 10
    means[0, 1, 3] = 10
    p = SP.candidate_probs(means, np.ones((1, 3), bool), ["12", "1", "2"], protos, lat)
    assert p[0, 0] > 0.99 and p[0, 1] < 1e-3 and p.sum() <= 1 + 1e-9


def test_candidate_set_is_target_first_and_deduplicated():
    prob = MV.parse("numbers__place_value", "What is the tens digit of 81632?")
    cands, roles = SP.candidate_set(prob)
    assert cands[0] == "3" and roles[0] == "target" and len(cands) == len(set(cands))
