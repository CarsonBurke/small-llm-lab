"""Where retrieval attention goes over training, from a run's saved probes.

    python -m sims.attention_credit.diagnose logs/attention_credit/<sweep>/<run> [...]

The probe batch is regenerated from its fixed seed, so each saved attention
map can be split, per retrieval query and for the head that reads the answer
best at the end, into mass on: the binding (answer key), its decoy, other keys
that hold the answer token by chance ("holders"), the last position (the local
shortcut), and the rest. Holders are keys whose first-order advantage looks
the same as the answer key's on one token, so mass and credit they absorb
measure how ambiguous single-token evidence is.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from .task import TASKS, TaskConfig, TaskSampler
from .train import PROBE_SEED


def split_mass(run_dir: Path) -> dict:
    header = json.loads((run_dir / "metrics.jsonl").read_text().splitlines()[0])
    cfg = TaskConfig(**header["task"])
    probes = torch.load(run_dir / "probes.pt")
    batch = TaskSampler(cfg).sample(header["train"]["probe_size"], torch.Generator().manual_seed(PROBE_SEED))
    retrieve = (batch.task == TASKS.index("retrieve")).nonzero()[:, 0]
    T = cfg.context_len
    rows = torch.arange(batch.tokens.shape[0])

    answer = batch.relevant[:, retrieve]  # (B, R, T)
    decoy = batch.decoy[:, retrieve]
    value = batch.tokens[rows[:, None], answer.float().argmax(-1)]  # (B, R) answer token
    holders = (batch.tokens[:, None, :] == value[..., None]) & ~answer & ~decoy
    local = torch.zeros_like(answer)
    local[..., T - 1] = True
    local &= ~answer & ~decoy & ~holders

    steps = sorted(probes["probe_attn"])
    final = probes["probe_attn"][steps[-1]].float()[:, :, retrieve]  # (B, H, R, T)
    best_head = (final * answer[:, None]).sum(-1).mean(dim=(0, 2)).argmax().item()
    out = {"best_head": best_head, "holders_per_query": holders.sum(-1).float().mean().item(), "steps": {}}
    for step in steps:
        a = probes["probe_attn"][step].float()[:, best_head, retrieve]  # (B, R, T)
        parts = {name: (a * m).sum(-1).mean().item() for name, m in
                 (("answer", answer), ("decoy", decoy), ("holders", holders), ("local", local))}
        parts["rest"] = 1.0 - sum(parts.values())
        parts["holder_per_key"] = parts["holders"] / max(out["holders_per_query"], 1e-9)
        out["steps"][step] = parts
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("runs", nargs="+", type=Path)
    args = p.parse_args()
    for run in args.runs:
        d = split_mass(run)
        print(f"{run.name}  head {d['best_head']}  holders/query {d['holders_per_query']:.1f}")
        for step, parts in d["steps"].items():
            cells = "  ".join(f"{k} {v:.3f}" for k, v in parts.items())
            print(f"   {step:5d}  {cells}")


if __name__ == "__main__":
    main()
