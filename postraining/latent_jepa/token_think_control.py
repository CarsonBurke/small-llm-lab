"""Does long thinking cost a token model what it costs the latent one? (CUDA; queue it through mlq.)

The token parent and the latent parent, greedy and deterministic, with K free thoughts at native positions,
on the dev prompts that fit K = 100 natively in both (the same prompts at every K). The token arm's thoughts
are text it reads back through its embedding; the latent arm's are fed-back latents. Frozen weights only."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .env import load_pretrained
from .text import episode_rollout, token_episode_rollout

SCHEMA = "latent_token_think_control/v1"
DOSE = (0, 8, 16, 32, 64, 100)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--latent-pretrain", type=Path, required=True)
    ap.add_argument("--token-pretrain", type=Path, required=True)
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=False)
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = False
    latent, token = load_pretrained(args.latent_pretrain, device, arm="latent"), load_pretrained(args.token_pretrain, device, arm="token")
    from .gate import load_grader
    decoder, _ = load_grader(None, latent.model, device)
    corpus = latent.env.corpus
    if token.env.corpus.contract()["root"] != corpus.contract()["root"]:
        raise SystemExit("the parents read different corpora")
    episodes = corpus.splits["dev"].fitting_as_bytes(corpus.seq_len, corpus.slots + DOSE[-1]).panel(256, 0)
    modules = np.array(episodes.modules)
    summary = {"schema": SCHEMA, "prompts": len(episodes), "arms": {"latent": {}, "token": {}}}
    latent.model.eval(), token.model.eval()
    with torch.inference_mode():
        for k in DOSE:
            for arm in ("latent", "token"):
                rewards, thought_tokens = [], []
                for start in range(0, len(episodes), 1024):
                    part = episodes.select(np.arange(start, min(start + 1024, len(episodes))))
                    if arm == "latent":
                        ro = episode_rollout(latent.model, decoder, part, slots=k, max_answer=latent.env.max_answer, think=k > 0)
                    else:
                        ro = token_episode_rollout(token.model, part, slots=k, max_answer=token.env.max_answer, think=k > 0)
                        if k:
                            thought_tokens.append(ro.prompt_tokens[:, -k - 2:-2].cpu())
                    rewards.append(ro.rewards.float().cpu())
                r = torch.cat(rewards).numpy()
                cell = {"det": float(r.mean()), "place_value": float(r[modules == "numbers__place_value"].mean())}
                if thought_tokens:
                    t = torch.cat(thought_tokens)
                    cell["distinct_per_row"] = float(np.mean([len(set(row)) for row in t.tolist()]))
                    cell["last_repeats_previous"] = float((t[:, -1] == t[:, -2]).float().mean())
                summary["arms"][arm][k] = cell
                print(arm, k, cell, flush=True)
                (args.out / "summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
