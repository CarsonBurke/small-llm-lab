"""FM10's distillation moves only the mean head, and only where told, as far as its states allow; its prompt blocks never
reach what FM8 and FM9 read, on CPU."""

from __future__ import annotations

import copy

import numpy as np
import pytest
import torch

from postraining.latent_jepa.model import Projector
from postraining.latent_jepa.thought_slot_one_distill import distill_mean, distill_report, fresh_blocks, noise_units, strata


def scale_of(h):
    return torch.full((len(h), 4), .1)


def problem(separated: bool):
    torch.manual_seed(0)
    head = Projector(8, 64, 4).eval()
    slot = torch.randn(4000, 8)
    anchors = torch.randn(4000, 8) + (torch.tensor([4.] + [0.] * 7) if separated else 0)
    shift = torch.nn.functional.normalize(torch.stack([slot[:, 0], slot[:, 1], -slot[:, 0], torch.ones(4000)], 1), dim=-1) * 8
    return head, slot, shift, anchors


def test_distillation_moves_the_mean_on_slot_states_and_holds_it_elsewhere():
    head, slot, shift, anchors = problem(separated=True)
    frozen = copy.deepcopy(head)
    running = head.bn.running_mean.clone()
    distill_mean(head, scale_of, slot[:3000], shift[:3000], {"other": anchors[:3000]}, torch.Generator().manual_seed(0), steps=1500, batch=512, lr=3e-3)
    report = distill_report(head, frozen, scale_of, slot[3000:], shift[3000:], {"other": anchors[3000:]})
    assert report["dose"] > 6 and report["cosine"] > .9
    assert report["off_other"] < 1.5
    assert torch.equal(head.bn.running_mean, running)
    assert not any(p.requires_grad for p in head.parameters())


def test_distillation_cannot_do_both_on_states_it_cannot_tell_apart():
    head, slot, shift, anchors = problem(separated=False)
    frozen = copy.deepcopy(head)
    distill_mean(head, scale_of, slot[:3000], shift[:3000], {"other": anchors[:3000]}, torch.Generator().manual_seed(0), steps=1500, batch=512, lr=3e-3)
    report = distill_report(head, frozen, scale_of, slot[3000:], shift[3000:], {"other": anchors[3000:]})
    assert report["dose"] < 5 and report["off_other"] > 2  # about half at each, which the rule's gate must catch


def test_noise_units_is_zero_at_the_start_and_scales_with_the_std():
    head = Projector(8, 16, 4).eval()
    frozen = copy.deepcopy(head)
    h = torch.randn(5, 8)
    assert torch.equal(noise_units(head, frozen, scale_of, h), torch.zeros(5, 4))
    with torch.no_grad():
        head.out.bias += .1
    assert torch.allclose(noise_units(head, frozen, scale_of, h), torch.ones(5, 4), atol=1e-4)


def test_fresh_blocks_are_disjoint_and_miss_what_was_read():
    blocks = fresh_blocks(100, 10, 5, {"select": 40, "panel": 5, "det": 40})
    assert blocks == {"select": (10, 50), "panel": (50, 55), "det": (55, 95)}
    with pytest.raises(SystemExit):
        fresh_blocks(100, 10, 5, {"select": 86})


def test_strata_are_the_registered_cuts():
    modules = np.array(["numbers__place_value", "numbers__lcm", "numbers__gcd", "arithmetic__div", "comparison__pair"])
    cut = strata(modules)
    assert cut["all"].all()
    assert cut["place_value"].tolist() == [True, False, False, False, False]
    assert cut["ex_place_value"].tolist() == [False, True, True, True, True]
    assert cut["ex_four"].tolist() == [False, False, False, False, True]


def test_anchor_sets_weigh_the_same_however_many_rows_they_hold():
    # A small set must hold as well as a large one, on states of its own the head can tell apart.
    torch.manual_seed(0)
    head = Projector(8, 64, 4).eval()
    frozen = copy.deepcopy(head)
    slot, shift = torch.randn(3000, 8), torch.nn.functional.normalize(torch.ones(3000, 4), dim=-1) * 8
    big, small = torch.randn(30000, 8) + torch.tensor([4.] + [0.] * 7), torch.randn(50, 8) - torch.tensor([4.] + [0.] * 7)
    distill_mean(head, scale_of, slot, shift, {"big": big, "small": small}, torch.Generator().manual_seed(0), steps=1500, batch=256, lr=3e-3)
    report = distill_report(head, frozen, scale_of, slot, shift, {"big": big[:2000], "small": small})
    assert report["off_big"] < 1.5 and report["off_small"] < 1.5
