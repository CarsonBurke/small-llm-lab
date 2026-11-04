"""Frozen-policy learnability scan on a pretraining checkpoint's DeepMind
episodes: how much group-relative signal each exploration setting gives,
before any gate or RL run picks one.

Latent arm: noise scales ``--scales`` (per latent dimension; 0 is the mean
latent) with noise decoded and fed back (the policy), plus, at every nonzero
scale, the ``decode`` and ``feed`` decompositions (noise only in what is
decoded, or only in what is fed back) and the token-bottleneck control at
scale 0. Token arm: sampling temperatures ``--temperatures`` (0 is greedy).

Every setting runs on the same ``--prompts`` train prompts and the same dev
panel, ``--group`` samples each, with common random numbers across settings.
Per setting and split: accuracy, valid (parseable) rate, mixed-group rate,
and the signal, the mean within-group p(1 - p) (the variance a group-relative
advantage can use). Paired against the deterministic setting (mean latent or
greedy) on the same prompts: the per-prompt accuracy difference with a
prompt-bootstrap 95% interval (is noise better than the mean, not just
different?).

Pre-fixed choice rule (``scan.json``): among exploring settings (nonzero
scale with noise on both, or nonzero temperature) whose train valid rate is
at least ``--min-valid`` and whose paired train accuracy against the
deterministic setting has a 95% lower bound above ``-max-drop``, the one with
the largest train signal.

    python -m postraining.latent_jepa.scan --run-dir ... --pretrain .../final.pt --arm latent
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from .env import TextEnv, load_pretrained
from .gate import load_grader
from .runs import Run


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--tensorboard", type=Path)
    ap.add_argument("--pretrain", type=Path, required=True)
    ap.add_argument("--arm", choices=("latent", "token"), required=True)
    ap.add_argument("--decoder", type=Path, help="decoder stage final.pt (inverse-anchor checkpoints only)")
    ap.add_argument("--scales", default="0,0.025,0.05,0.1,0.2,0.3")
    ap.add_argument("--temperatures", default="0,0.5,0.7,1,1.2")
    ap.add_argument("--prompts", type=int, default=256)
    ap.add_argument("--group", type=int, default=8)
    ap.add_argument("--chunk", type=int, default=64, help="prompts per rollout call")
    ap.add_argument("--min-valid", type=float, default=0.95)
    ap.add_argument("--max-drop", type=float, default=0.05, help="tolerated accuracy loss vs deterministic")
    ap.add_argument("--seed", type=int, default=0)
    return ap.parse_args(argv)


def group_stats(rewards: torch.Tensor, answers: list, group: int) -> dict[str, float]:
    """``rewards`` (prompts * group,) prompt-major."""
    g = rewards.view(-1, group).float()
    mean = g.mean(1)
    return {"accuracy": float(g.mean()), "valid": sum(a is not None for a in answers) / len(answers),
            "mixed": float(((mean > 0) & (mean < 1)).float().mean()),
            "signal": float((mean * (1 - mean)).mean())}


def paired(x: torch.Tensor, y: torch.Tensor, draws: int = 4000) -> dict[str, float]:
    """Mean of x - y over prompts with a prompt-bootstrap 95% interval."""
    d = (x - y).double()
    g = torch.Generator().manual_seed(0)
    idx = torch.randint(len(d), (draws, len(d)), generator=g)
    boot = d[idx].mean(1)
    return {"diff": float(d.mean()), "lower95": float(boot.quantile(0.025)), "upper95": float(boot.quantile(0.975))}


def choose(settings: dict[str, dict], exploring: list[str], min_valid: float, max_drop: float,
           reference: str) -> str | None:
    """The exploring setting with the largest train signal among those that
    keep the valid rate and do not cost accuracy: the paired 95% lower bound
    of (accuracy - the deterministic setting's) above -``max_drop`` (signal
    bought by breaking the policy is not learnable signal). Ties go to the
    earlier, smaller setting."""
    ok = [s for s in exploring if settings[s]["train"]["valid"] >= min_valid
          and settings[s]["train"]["vs_" + reference]["lower95"] > -max_drop]
    return max(ok, key=lambda s: (settings[s]["train"]["signal"], -exploring.index(s))) if ok else None


def main(argv=None):
    args = parse_args(argv)
    if not torch.cuda.is_available():
        raise SystemExit("the scan runs on CUDA")
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    pre = load_pretrained(args.pretrain, device, arm=args.arm)
    model, env = pre.model, pre.env
    if not isinstance(env, TextEnv):
        raise SystemExit("the scan runs on DeepMind episodes")
    model.eval().requires_grad_(False)
    parents = {"pretrain": pre.digest}
    decoder = None
    if args.arm == "latent":
        decoder, parents["decoder"] = load_grader(args.decoder, model, device)
    contract = {"stage": "scan", "arm": args.arm, **env.contract(), "parents": parents,
                "scan": {k: getattr(args, k) for k in ("scales", "temperatures", "prompts", "group", "chunk",
                                                      "min_valid", "max_drop", "seed")}}
    run = Run(args.run_dir, contract, args.tensorboard)
    panels = {"train": env.sample(args.prompts, torch.Generator(device=device).manual_seed(args.seed)),
              "dev": env.panel(args.prompts, args.seed + 1)}

    settings: dict[str, dict] = {}
    if args.arm == "latent":
        for scale in (float(s) for s in args.scales.split(",")):
            settings[f"s{scale:g}"] = {"scale": scale, "noise_at": "both", "bottleneck": False}
            if scale:
                for at in ("decode", "feed"):
                    settings[f"s{scale:g}_{at}"] = {"scale": scale, "noise_at": at, "bottleneck": False}
        settings["s0_bottleneck"] = {"scale": 0.0, "noise_at": "both", "bottleneck": True}
        exploring = [n for n, s in settings.items() if s["scale"] and s["noise_at"] == "both"]
        reference = "s0"
    else:
        for t in (float(t) for t in args.temperatures.split(",")):
            settings[f"t{t:g}"] = {"temperature": t}
        exploring = [n for n, s in settings.items() if s["temperature"]]
        reference = "t0"
    if reference not in settings:
        raise SystemExit(f"the scan needs the deterministic setting {reference}")

    rewards: dict[tuple[str, str], torch.Tensor] = {}
    for name, setting in settings.items():
        for split, prompts in panels.items():
            # Deterministic settings need one sample per prompt.
            group = args.group if setting.get("scale", setting.get("temperature")) else 1
            chunks, answers = [], []
            for lo in range(0, len(prompts), args.chunk):
                rows = torch.arange(lo, min(lo + args.chunk, len(prompts)))
                sub = env.select(prompts, rows)
                # Common random numbers: one stream per (split, chunk), reused by every setting.
                g = torch.Generator(device=device).manual_seed(args.seed + 1000 * (split == "dev") + lo)
                with torch.no_grad():  # fp32 (TF32 matmuls), as the policy runs in the gate and RL
                    if args.arm == "latent":
                        ro = env.rollout(model, decoder, sub, noise_scale=setting["scale"], generator=g, group=group,
                                         bottleneck=setting["bottleneck"], noise_at=setting["noise_at"])
                    else:
                        ro = env.token_rollout(model, sub, temperature=setting["temperature"], generator=g,
                                               group=group)
                chunks.append(ro.rewards.float().cpu())
                answers += ro.answers
            r = torch.cat(chunks)
            rewards[name, split] = r.view(-1, group).mean(1)
            settings[name][split] = group_stats(r, answers, group)
            run.log(0, {f"{name}/{k}": v for k, v in settings[name][split].items()}, f"scan_{split}")
        print(f"{name}: " + json.dumps({s: settings[name][s] for s in panels}), flush=True)
    for name in settings:
        for split in panels:
            settings[name][split]["vs_" + reference] = paired(rewards[name, split], rewards[reference, split])
    chosen = choose(settings, exploring, args.min_valid, args.max_drop, reference)
    out = {"chosen": chosen, "rule": f"max train signal among exploring settings with train valid >= "
                                      f"{args.min_valid} and paired accuracy lower95 vs {reference} > "
                                      f"-{args.max_drop}", "settings": settings}
    if chosen is not None:
        out["value"] = settings[chosen]["scale" if args.arm == "latent" else "temperature"]
    (run.dir / "scan.json").write_text(json.dumps(out, indent=2))
    with open(run.dir / "scan_prompts.jsonl", "w") as f:
        for (name, split), r in rewards.items():
            f.write(json.dumps({"setting": name, "split": split, "accuracy": r.tolist()}) + "\n")
    print("scan: " + json.dumps({"chosen": chosen, "value": out.get("value")}), flush=True)
    run.close()


if __name__ == "__main__":
    main()
