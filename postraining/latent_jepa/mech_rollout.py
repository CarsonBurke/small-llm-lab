"""The deterministic thinking rollout with causal-path interventions, for the
thought-mechanism study's C1 and C3 (docs/latent_jepa_thought_mechanism_plan_20261029.md
§5.3). It computes what ``text.episode_rollout(think=True)`` computes at the
policy's mean: each thought is mu of the state before it, the answer latents
are mu fed back, and tokens are argmax. On top of that it adds explicit
control of the attention keys and of the residual stream.

- ``think_forced`` / ``think_override``: slot s is fed a given latent, as in
  ``episode_rollout``.
- ``residual_patch``: (layer, slot, fn). Layer indexes the capture's
  ``LAYER_NAMES``: 0 the predictor input, l the output of block l, and
  ``len(blocks) + 1`` the final norm h. The state at that layer, at the step
  that consumes slot s's thought is replaced by fn(x). Everything after it is
  recomputed from the patched state.
- ``plan`` (``PathPlan``): the attention keys of slot j, separating the three
  paths by which slot j's content can act.
  - (i) its K/V, read by the readout queries (``</think>``, ``<answer>``, and
    the answer steps);
  - (ii) its K/V, read by later slot queries;
  - (iii) the recurrence: the next thought is mu of the state that consumed z_j.

  A dual-step mode runs the slot-j step twice, once with the clean z_j and once
  with the donor z_j, from the same caches. It keeps the chosen K/V copies, each
  visible to the audience the mode names, and continues from the chosen state.
  The knockout modes hide slot j's key from an audience. ``latest_only`` lets
  each slot query see only the slot before it, and the readout only the last
  slot.

``record``: every layer's state at every slot step, (rows, slots,
len(blocks) + 2, D), indexed as ``residual_patch``: the donor activations.

``horizon`` (rows,) runs each row exactly that many answer steps, as
``episode_rollout``'s horizon run (for exact candidate log-probabilities from
``answer_means``); without it a row stops at its ``</answer>``.

With no intervention, this reproduces ``env.rollout``'s deterministic run.
Every causal job checks that first and fails closed if it does not.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from .model import padded_mask
from .text import _answer_steps, _left_pad, parse_answer, think_columns

ALL, SLOTS, READOUT = 0, 1, 2  # key audiences
DUAL_MODES = ("kv_all", "recurrence", "kv_readout", "kv_slots")
KNOCKOUT_MODES = ("knockout_all", "knockout_readout", "knockout_slots")
MODES = ("none", "full", *DUAL_MODES, *KNOCKOUT_MODES, "latest_only")


@dataclass
class PathPlan:
    mode: str = "none"
    slot: int = -1
    donor: Tensor | None = None  # (rows, k) the donor thought at ``slot`` (full and dual modes)

    def __post_init__(self):
        if self.mode not in MODES:
            raise ValueError(f"mode is one of {MODES}")
        if (self.mode == "full" or self.mode in DUAL_MODES) != (self.donor is not None):
            raise ValueError("full and dual modes take a donor thought, the others none")
        if self.mode not in ("none", "latest_only") and self.slot < 0:
            raise ValueError("this mode acts on one slot")


def dual_choice(mode: str) -> tuple[list[tuple[str, int]], str]:
    """(kept K/V copies with their audiences, the state the next thought is drawn from)."""
    return {"kv_all": ([("donor", ALL)], "clean"),
            "recurrence": ([("clean", ALL)], "donor"),
            "kv_readout": ([("clean", SLOTS), ("donor", READOUT)], "clean"),
            "kv_slots": ([("donor", SLOTS), ("clean", READOUT)], "clean")}[mode]


def visible(key_valid: Tensor, key_slot: Tensor, key_audience: Tensor, plan: PathPlan, query: str,
            query_slot: int, slots: int) -> Tensor:
    """(B, keys) which cached keys a query sees. ``query`` is ``slot`` (at
    ``query_slot``) or ``readout``; the query's own new key is added by the
    caller."""
    audience = SLOTS if query == "slot" else READOUT
    ok = key_valid & ((key_audience == ALL) | (key_audience == audience))[None]
    hide = torch.zeros_like(key_slot, dtype=torch.bool)
    if plan.mode == "knockout_all" or (plan.mode == "knockout_readout" and query == "readout") or \
            (plan.mode == "knockout_slots" and query == "slot"):
        hide = key_slot == plan.slot
    if plan.mode == "latest_only":
        keep = query_slot - 1 if query == "slot" else slots - 1
        hide = (key_slot >= 0) & (key_slot != keep)
    return ok & ~hide[None]


def _step_mask(seen: Tensor, new: int) -> Tensor:
    """(B, 1, new, keys + new): the cached keys ``seen`` (B, keys) for every
    new query, then causal over the ``new`` keys."""
    b = seen.shape[0]
    causal = torch.ones(new, new, dtype=torch.bool, device=seen.device).tril()
    return torch.cat([seen[:, None, :].expand(b, new, -1), causal[None].expand(b, -1, -1)], -1)[:, None]


@torch.no_grad()
def think_rollout(model, decoder, episodes, *, slots: int, max_answer: int, horizon: Tensor | None = None,
                  think_forced: Tensor | None = None, think_override: Tensor | None = None,
                  residual_patch: tuple[int, int, object] | None = None, plan: PathPlan | None = None,
                  record: bool = False) -> dict:
    plan = plan or PathPlan()
    if model.training:
        raise ValueError("an eval-mode model (training BatchNorm would mix rows)")
    if slots < 1:
        raise ValueError("a thinking rollout has slots")
    if residual_patch is not None and plan.mode in DUAL_MODES:
        raise ValueError("a residual patch and a dual-step plan would both act on one step")
    if record and plan.mode in DUAL_MODES:
        raise ValueError("a dual-step plan runs slot j twice: record the clean run instead")
    if (think_forced is None) != (think_override is None):
        raise ValueError("think_forced and think_override come together")
    if think_override is not None and think_override.shape != (slots,):
        raise ValueError("think_override marks each slot")
    device, vocab = next(model.parameters()).device, episodes.vocab
    pred = model.predictor
    base = [episodes.prompt(i, slots) for i in range(len(episodes))]
    tokens, key_valid, positions = _left_pad(base, vocab.pad, device)
    rows, width = tokens.shape
    if think_forced is not None and think_forced.shape[:2] != (rows, slots):
        raise ValueError("think_forced holds every row's slots")
    if plan.donor is not None and plan.donor.shape[0] != rows:
        raise ValueError("the donor thought holds one row per episode")
    if horizon is not None and horizon.shape != (rows,):
        raise ValueError("horizon holds one count per row")
    cols = think_columns(width, slots)
    if not (tokens[:, cols] == vocab.slot).all():
        raise ValueError("thinking prompts end in the slots and their two closing tokens")
    plain = model.encode(torch.cat([tokens[:, :cols.start], tokens[:, cols.stop:]], 1))
    e = torch.cat([plain[:, :cols.start], plain.new_zeros(rows, slots, plain.shape[-1]), plain[:, cols.start:]], 1)
    k = e.shape[-1]
    caches = model.new_caches()
    head = cols.start
    mu, h = model.predict(e[:, :head], caches=caches, positions=positions[:, :head],
                          mask=padded_mask(key_valid[:, :head]))
    kv = key_valid[:, :head]
    kslot = torch.full((head,), -1, device=device)
    kaud = torch.zeros(head, dtype=torch.long, device=device)
    thoughts, means = torch.zeros(rows, slots, k, device=device), torch.zeros(rows, slots, k, device=device)
    layers = len(pred.blocks) + 2  # the input, each block's output, h: the capture's LAYER_NAMES
    recorded = torch.zeros(rows, slots, layers, h.shape[-1], device=device) if record else None
    hooks, state = [], {"slot": None}

    def touch(index: int, x: Tensor) -> Tensor | None:
        s = state["slot"]
        if s is None:
            return None
        out = None
        if residual_patch is not None and residual_patch[0] == index and residual_patch[1] == s:
            out = x.clone()
            out[:, -1] = residual_patch[2](x[:, -1].float()).to(x.dtype)
        if record:  # the state that flows on (patched, if this is the patched layer)
            recorded[:, s, index] = (x if out is None else out)[:, -1].float()
        return out

    def input_hook(_module, args):
        x = touch(0, args[0])
        return None if x is None else (x, *args[1:])

    hooks.append(pred.blocks[0].register_forward_pre_hook(input_hook))
    for i, module in enumerate([*pred.blocks, pred.norm]):
        hooks.append(module.register_forward_hook(lambda _m, _a, out, i=i: touch(i + 1, out)))

    def step(z: Tensor, t: int, s: int, mask: Tensor):
        state["slot"] = s
        out = model.predict(z[:, None], caches=caches, positions=positions[:, t:t + 1], mask=mask)
        state["slot"] = None
        return out

    try:
        for s, t in enumerate(range(cols.start, cols.stop)):
            mu_s = mu[:, -1].float()
            z = mu_s
            if think_override is not None and bool(think_override[s]):
                z = think_forced[:, s].float()
            if plan.mode == "full" and s == plan.slot:
                z = plan.donor.float()
            thoughts[:, s], means[:, s] = z, mu_s
            seen = visible(kv, kslot, kaud, plan, "slot", s, slots)
            if plan.mode in DUAL_MODES and s == plan.slot:
                start = caches[0]["k"].shape[2]
                runs = {}
                for name, zz in (("clean", z), ("donor", plan.donor.float())):
                    out = step(zz, t, s, _step_mask(seen, 1))
                    runs[name] = (out, [(c["k"][:, :, start:], c["v"][:, :, start:]) for c in caches])
                    for c in caches:
                        c["k"], c["v"] = c["k"][:, :, :start], c["v"][:, :, :start]
                keep, follow = dual_choice(plan.mode)
                for name, audience in keep:
                    for c, (kk, vv) in zip(caches, runs[name][1]):
                        c["k"], c["v"] = torch.cat([c["k"], kk], 2), torch.cat([c["v"], vv], 2)
                    kv = torch.cat([kv, torch.ones(rows, 1, dtype=torch.bool, device=device)], 1)
                    kslot = torch.cat([kslot, kslot.new_tensor([s])])
                    kaud = torch.cat([kaud, kaud.new_tensor([audience])])
                if follow == "donor":
                    thoughts[:, s] = plan.donor.float()
                mu, h = runs[follow][0]
            else:
                mu, h = step(z, t, s, _step_mask(seen, 1))
                kv = torch.cat([kv, torch.ones(rows, 1, dtype=torch.bool, device=device)], 1)
                kslot = torch.cat([kslot, kslot.new_tensor([s])])
                kaud = torch.cat([kaud, kaud.new_tensor([ALL])])
        # The closers (forced encodings), then the answer at the mean.
        tail = slice(cols.stop, width)
        seen = visible(kv, kslot, kaud, plan, "readout", -1, slots)
        mu, h = model.predict(e[:, tail], caches=caches, positions=positions[:, tail],
                              mask=_step_mask(seen, width - cols.stop))
        kv = torch.cat([kv, key_valid[:, tail]], 1)
        kslot = torch.cat([kslot, kslot.new_full((width - cols.stop,), -1)])
        kaud = torch.cat([kaud, kaud.new_zeros(width - cols.stop)])
        # The answer loop of ``episode_rollout``'s deterministic run: each row
        # stops at its ``</answer>`` (or exactly at its horizon) or its window end.
        last = positions[:, -1]
        room = (model.cfg.max_len - last - 1).clamp(max=max_answer)
        if horizon is not None and bool(((horizon < 1) | (horizon > room)).any()):
            raise ValueError("each row's horizon is within its room")
        steps = _answer_steps(positions, model.cfg.max_len, max_answer)
        answer_means = torch.zeros(rows, steps, k, device=device)
        out = torch.full((rows, steps), vocab.pad, dtype=torch.long, device=device)
        valid = torch.zeros(rows, steps, dtype=torch.bool, device=device)
        done = torch.zeros(rows, dtype=torch.bool, device=device)
        mu = mu[:, -1].float()
        for j in range(steps):
            answer_means[:, j] = mu
            token = decoder(mu).argmax(-1)
            out[:, j] = torch.where(done, torch.full_like(token, vocab.pad), token)
            valid[:, j] = ~done
            ended = j + 1 >= horizon if horizon is not None else token == vocab.end_answer
            done = done | ended | (last + j + 2 >= model.cfg.max_len)
            if j == steps - 1 or bool(done.all()):
                break
            seen = visible(kv, kslot, kaud, plan, "readout", -1, slots)
            pos = (last + j + 1).clamp(max=model.cfg.max_len - 1)[:, None]
            mu, h = model.predict(mu[:, None], caches=caches, positions=pos, mask=_step_mask(seen, 1))
            mu = mu[:, 0].float()
            kv = torch.cat([kv, torch.ones(rows, 1, dtype=torch.bool, device=device)], 1)
            kslot = torch.cat([kslot, kslot.new_tensor([-1])])
            kaud = torch.cat([kaud, kaud.new_tensor([ALL])])
        width = int(valid.any(0).nonzero().max()) + 1
        out, valid, answer_means = out[:, :width], valid[:, :width], answer_means[:, :width]
    finally:
        for hk in hooks:
            hk.remove()
    ids = out.cpu().tolist()
    answers = [parse_answer(vocab, r) for r in ids]
    return {"answers": answers, "thoughts": thoughts, "thought_means": means, "answer_means": answer_means,
            "valid": valid, "tokens": out, "recorded": recorded}
