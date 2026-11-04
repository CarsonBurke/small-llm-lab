"""Which part of the thoughts' interference is a constant of the interface, and which depends on what they
say, at fixed weights with every thought kept (CUDA; queue it through mlq). ``think_causal_probe`` found that
hiding the thoughts from L0_h2 alone is catastrophic while hiding them everywhere recovers, and that zeroing
their values kills answers. A value is ``W_V * LN(x)``, and the norm's bias reaches every value as the constant
``b = W_V * beta``, so zeroing removes ``b`` along with the content.

- access factorial: thought keys visible or not to L0_h2, the other L0 heads, and L1-L3;
- ``v_bias``: every thought value is ``b``; ``center_values``: its deviation from the slot mean, plus ``b``;
- ``delta_mean``: each head's output minus a constant, the mean of (thoughts visible - hidden) per layer, head
  and query, fitted on one half of the panel by prompt hash and read on the other. A row's own delta would only
  re-implement hiding;
- archive: per slot, is a thought's decoded token in the row's gold answer, against a same-module donor's.

Thoughts generate as in the control; every intervention acts on queries after them."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .env import load_pretrained
from .text import episode_rollout, think_columns
from .think_attribution_probe import paired
from .think_causal_probe import Intervene
from .think_necessity import policy_at

SCHEMA = "latent_think_interface/v1"
OTHER_L0 = (0, 1, 3)
UPPER = (1, 2, 3)


def access_cells() -> dict[str, list[dict]]:
    """``access_abc``: 1 = thought keys visible to L0_h2 (a), the other L0 heads (b), L1-L3 (c)."""
    out = {}
    for a in (0, 1):
        for b in (0, 1):
            for c in (0, 1):
                hide = [] if a else [{"hide": "all", "layers": (0,), "heads": (2,)}]
                hide += [] if b else [{"hide": "all", "layers": (0,), "heads": OTHER_L0}]
                hide += [] if c else [{"hide": "all", "layers": UPPER}]
                out[f"access_{a}{b}{c}"] = hide
    return out


def value_bias(block) -> torch.Tensor:
    """(heads, head dim): the value every key shares through ``norm1``'s bias, ``W_V * beta``."""
    d = block.qkv.in_features
    return (block.qkv.weight[2 * d:] @ block.norm1.bias).view(block.heads, d // block.heads)


class ValueEdit:
    """At the closers, each thought value becomes ``b`` (``bias``) or its slot-centred value plus ``b`` (``center``)."""

    def __init__(self, actor, cols: slice, how: str):
        self.cols, self.how = cols, how
        self.handles = [b.register_forward_pre_hook(self.hook) for b in actor.predictor.blocks]

    def close(self):
        for h in self.handles:
            h.remove()

    def hook(self, block, args):
        x, cache = args[:2]
        if x.shape[1] != 2 or "k" not in cache or cache["k"].shape[2] < self.cols.stop:
            return None
        v = cache["v"].clone()
        part = v[:, :, self.cols]
        bias = value_bias(block)[None, :, None].to(part.dtype)
        v[:, :, self.cols] = bias.expand_as(part) if self.how == "bias" else part - part.mean(0, keepdim=True) + bias
        cache["v"] = v
        return None


class Delta:
    """Per block and query after the thoughts: record (visible - hidden) per head, or subtract ``means``
    {layer: (queries, heads, head dim)} from the attention output, all keys kept."""

    def __init__(self, actor, cols: slice, means: dict[int, torch.Tensor] | None = None):
        self.cols, self.means = cols, means
        self.record = means is None
        self.queries = {}
        self.deltas: dict[int, list[torch.Tensor]] = {}
        self.hidden = {}
        self.handles = []
        for i, block in enumerate(actor.predictor.blocks):
            if self.record or i in means:
                self.handles.append(block.register_forward_pre_hook(self.before(i)))
                self.handles.append(block.proj.register_forward_pre_hook(self.at_proj(i, block)))

    def close(self):
        for h in self.handles:
            h.remove()

    def before(self, layer: int):
        def run(block, args):
            x, cache, _, mask = args
            self.hidden[layer] = None
            if "k" not in cache or cache["k"].shape[2] < self.cols.stop:
                return None
            self.hidden[layer] = True
            if self.record:
                b, t, d = x.shape
                q, k, v = block.qkv(block.norm1(x)).view(b, t, 3, block.heads, d // block.heads).permute(2, 0, 3, 1, 4)
                k, v = torch.cat([cache["k"], k], 2), torch.cat([cache["v"], v], 2)
                m = mask.expand(b, block.heads, t, k.shape[2]).clone()
                m[..., self.cols.start:self.cols.stop] = False
                self.hidden[layer] = F.scaled_dot_product_attention(q, k, v, attn_mask=m)
            return None
        return run

    def at_proj(self, layer: int, block):
        def run(_, args):
            hidden = self.hidden.get(layer)
            if hidden is None:
                return None
            out = args[0]
            b, t, d = out.shape
            first = self.queries.get(layer, 0)
            self.queries[layer] = first + t
            if self.record:
                visible = out.view(b, t, block.heads, d // block.heads).transpose(1, 2)
                self.deltas.setdefault(layer, []).extend((visible - hidden).float().unbind(2))
                return None
            mean = self.means[layer]
            have = mean.shape[0]
            fill = torch.stack([mean[q] if q < have else torch.zeros_like(mean[0]) for q in range(first, first + t)])
            return (out - fill.flatten(1).to(out.dtype)[None],)
        return run


class DeltaStats:
    """Sums over rows, active queries only: the fit half's mean, the read half's explained variance."""

    def __init__(self):
        self.fit, self.fit_n, self.read, self.read_sq, self.read_n = {}, {}, {}, {}, {}

    def add(self, deltas: dict[int, list[torch.Tensor]], valid: torch.Tensor, fit_rows: torch.Tensor):
        for layer, by_query in deltas.items():
            for q, d in enumerate(by_query):  # (B, heads, head dim)
                # Queries 0 and 1 are the closers; query 2 + i reads answer i and writes answer i + 1.
                active = torch.ones_like(fit_rows) if q < 2 else (valid[:, q - 1] if q - 1 < valid.shape[1] else torch.zeros_like(fit_rows))
                fit, read = active & fit_rows, active & ~fit_rows
                key = layer, q
                self.fit[key] = self.fit.get(key, 0) + d[fit].sum(0).double()
                self.fit_n[key] = self.fit_n.get(key, 0) + int(fit.sum())
                self.read[key] = self.read.get(key, 0) + d[read].sum(0).double()
                self.read_sq[key] = self.read_sq.get(key, 0) + d[read].double().square().sum((0, 2))
                self.read_n[key] = self.read_n.get(key, 0) + int(read.sum())

    def means(self) -> dict[int, torch.Tensor]:
        out = {}
        for layer in sorted({k[0] for k in self.fit}):
            queries = sorted(q for l, q in self.fit if l == layer)
            out[layer] = torch.stack([(self.fit[layer, q] / max(self.fit_n[layer, q], 1)).float() for q in queries])
        return out

    def explained(self) -> dict[str, float]:
        """1 - sum |d - m|^2 / sum |d|^2 on the read half, per layer and head."""
        means = self.means()
        err, total = {}, {}
        for (layer, q), n in self.read_n.items():
            m = means[layer][q].double()
            per_head = self.read_sq[layer, q] - 2 * (m * self.read[layer, q]).sum(-1) + n * m.square().sum(-1)
            err[layer] = err.get(layer, 0) + per_head
            total[layer] = total.get(layer, 0) + self.read_sq[layer, q]
        return {f"L{l}_h{h}": float(1 - err[l][h] / total[l][h].clamp(min=1e-12)) for l in err for h in range(len(err[l]))}


def read_half(episodes) -> np.ndarray:
    """True for the prompts ``delta_mean`` is scored on, by a hash of the prompt's ids."""
    return np.array([hashlib.sha256(np.asarray(episodes.prompt(i, 0), dtype=np.int64).tobytes()).digest()[0] & 1 == 1
                     for i in range(len(episodes))])


def run_cell(actor, decoder, episodes, slots, positions, max_answer, hooks_for, chunk, on_rollout=None):
    rewards, first, thoughts = [], [], []
    for start in range(0, len(episodes), chunk):
        part = episodes.select(np.arange(start, min(start + chunk, len(episodes))))
        width = max(len(part.prompt(i, slots)) for i in range(len(part)))
        hooks = hooks_for(think_columns(width, slots), start)
        try:
            ro = episode_rollout(actor, decoder, part, slots=slots, max_answer=max_answer, think=True, think_positions=positions)
        finally:
            for h in hooks:
                h.close()
        if not (torch.isfinite(ro.means).all() and torch.isfinite(ro.think_means).all()):
            raise SystemExit("non-finite output in a probe cell")
        if on_rollout is not None:
            on_rollout(ro, hooks, start)
        rewards.append(ro.rewards.float().cpu())
        first.append(ro.tokens[:, 0].cpu())
        thoughts.append(ro.think_means.sum((1, 2)).double().cpu())
    return torch.cat(rewards).numpy(), torch.cat(first).numpy(), torch.cat(thoughts)


def archive_hits(decoder, thoughts_by_chunk, gold: list[set[int]]) -> np.ndarray:
    tokens = torch.cat([decoder(t).argmax(-1).cpu() for t in thoughts_by_chunk]).numpy()
    return np.array([[int(t) in g for t in row] for row, g in zip(tokens, gold)])


def donors(modules: np.ndarray) -> np.ndarray:
    """The next prompt of the same module, cyclically."""
    out = np.arange(len(modules))
    for m in set(modules):
        rows = np.flatnonzero(modules == m)
        out[rows] = np.roll(rows, -1)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--pretrain", type=Path, required=True)
    ap.add_argument("--checkpoint", action="append", required=True)
    ap.add_argument("--think0", required=True, help="the think-0 checkpoint whose decoder and misses the archive reads")
    ap.add_argument("--think-slots", type=int, default=100)
    ap.add_argument("--positions", type=int, default=8)
    ap.add_argument("--initial-std", type=float, default=0.1)
    ap.add_argument("--chunk", type=int, default=1024)
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=False)
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = False
    pre = load_pretrained(args.pretrain, device, arm="latent")
    corpus, max_answer = pre.env.corpus, pre.env.max_answer
    slots = corpus.slots + args.think_slots
    episodes = corpus.splits["dev"].fitting_as_bytes(corpus.seq_len, corpus.slots + args.positions).panel(256, 0)
    modules = np.array(episodes.modules)
    reads = read_half(episodes)
    foreign = donors(modules)
    gold = [set(map(int, episodes.answer_ids[i])) for i in range(len(episodes))]
    t0_actor, _, t0_decoder, *_ = policy_at(pre, "think0", args.think0, args, device)
    t0_miss = []
    with torch.inference_mode():
        for start in range(0, len(episodes), args.chunk):
            part = episodes.select(np.arange(start, min(start + args.chunk, len(episodes))))
            t0_miss.append(episode_rollout(t0_actor, t0_decoder, part, slots=corpus.slots, max_answer=max_answer).rewards.cpu() < 0.5)
    t0_miss = torch.cat(t0_miss).numpy()
    summary = {"schema": SCHEMA, "prompts": len(episodes), "read_half": int(reads.sum()), "think": args.think_slots,
               "positions": args.positions, "think0_miss": float(t0_miss.mean()), "checkpoints": {}}

    def save(label, name, reward, first):
        np.savez_compressed(args.out / f"{label}_{name}.npz", reward=reward, first=first)

    checkpoints = [c.split("=", 1) for c in args.checkpoint] + [["think0_writer", args.think0]]
    for label, path in checkpoints:
        actor, _, decoder, _, _, iteration, digest = policy_at(pre, label, path, args, device)
        rng = np.random.default_rng(0)
        report = {"path": path, "sha256": digest, "iteration": iteration, "cells": {}, "validation": {}}
        with torch.inference_mode():
            streams = []
            control, first, stream = run_cell(actor, decoder, episodes, slots, args.positions, max_answer, lambda c, s: [], args.chunk,
                                              lambda ro, h, s: streams.append(ro.think_means))
            save(label, "control", control, first)
            expanded, _, same = run_cell(actor, decoder, episodes, slots, args.positions, max_answer,
                                         lambda c, s: [Intervene(actor, c, {"hide": "all", "heads": ()})], args.chunk)
            report["validation"]["expanded_mask_flips"] = float((expanded != control).mean())
            if not torch.equal(same, stream):
                raise SystemExit("the thought stream moved under a mask-only cell")

            def score(name, hooks_for, half=None):
                r, f, s = run_cell(actor, decoder, episodes, slots, args.positions, max_answer, hooks_for, args.chunk)
                if not torch.equal(s, stream):
                    raise SystemExit(f"{name}: the thought stream moved")
                save(label, name, r, f)
                sel = np.ones(len(r), dtype=bool) if half is None else half
                report["cells"][name] = {"det": float(r[sel].mean()), "control_same_rows": float(control[sel].mean()),
                                         "minus_control": paired(r[sel], control[sel], rng),
                                         "modules": {m: float(r[modules == m].mean()) for m in sorted(set(modules))}}
                print(label, name, round(float(r[sel].mean()), 4), flush=True)
                (args.out / "summary.json").write_text(json.dumps(summary | {"checkpoints": summary["checkpoints"] | {label: report}}, indent=2))
                return r

            # The think-0 writer is the archive a frozen-writer reader would read; its cells are not in question.
            cells = {} if label == "think0_writer" else access_cells()
            for name, cell in cells.items():
                score(name, lambda c, s, cell=cell: [Intervene(actor, c, one) for one in cell])
            if cells:
                base = {k: report["cells"][f"access_{k}"]["det"] for k in ("111", "011", "110", "010")}
                report["factorial_interaction_h2_upper"] = base["111"] - base["011"] - base["110"] + base["010"]
                score("v_zero", lambda c, s: [Intervene(actor, c, {"v": "zero"})])
                score("v_bias", lambda c, s: [ValueEdit(actor, c, "bias")])
                score("center_values", lambda c, s: [ValueEdit(actor, c, "center")])

                stats = DeltaStats()
                fit_rows = torch.from_numpy(~reads).to(device)

                def collect(ro, hooks, start):
                    stats.add(hooks[0].deltas, ro.valid, fit_rows[start:start + ro.valid.shape[0]])

                run_cell(actor, decoder, episodes, slots, args.positions, max_answer, lambda c, s: [Delta(actor, c)], args.chunk, collect)
                means = stats.means()
                report["delta_explained"] = stats.explained()
                score("delta_mean", lambda c, s: [Delta(actor, c, means)], reads)

            own = archive_hits(t0_decoder if label == "think0_writer" else decoder, streams, gold)
            other = archive_hits(t0_decoder if label == "think0_writer" else decoder, streams, [gold[i] for i in foreign])
            diff = own.astype(np.float64) - other
            report["archive"] = {"own_per_slot": own.mean(0).tolist(), "foreign_per_slot": other.mean(0).tolist(),
                                 "own_minus_foreign": paired(own.mean(1), other.mean(1), rng),
                                 "own_minus_foreign_slots2_6": paired(own[:, 2:7].mean(1), other[:, 2:7].mean(1), rng),
                                 "own_minus_foreign_t0_miss": paired(own[t0_miss].mean(1), other[t0_miss].mean(1), rng),
                                 "per_slot_difference": diff.mean(0).tolist()}
        summary["checkpoints"][label] = report
        (args.out / "summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
