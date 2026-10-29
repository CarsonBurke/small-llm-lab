"""Stage 3: fine-tune the pretraining readout on the frozen latent model.

The decoder is the pretraining monitor readout (encoder latent e_t -> token
t), started from its pretraining weights and trained further with the same
objective on clean encoder latents of the same corpus. During pretraining that
readout chases a moving encoder; here the encoder is final, so the decoder
settles exactly on the latents RL will be graded against. It never trains on
the predictor's outputs, so it cannot learn to correct the predictor toward
the reference.

Prototype-anchor checkpoints have no decoder stage: their prototypes are the
decoder (``gate.load_grader``).

    python -m postraining.latent_jepa.decoder --run-dir ... --pretrain .../final.pt
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from .bench import latent_bench
from .model import Decoder, LatentConfig, LatentModel
from .runs import Run, load_parent, rng_state, set_rng_state, warmup_cosine
from .task import Corpus, SumTask


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--pretrain", type=Path, required=True)
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--bench-every", type=int, default=1000)
    ap.add_argument("--data-chunk", type=int, default=50)
    return ap.parse_args(argv)


def load_latent(path: Path, device) -> tuple[LatentModel, SumTask, dict, str, dict]:
    """The frozen latent model, its task, contract, digest and pretraining
    readout weights."""
    state, digest = load_parent(path)
    contract = state["contract"]
    if contract["stage"] != "pretrain" or contract["arm"] != "latent":
        raise SystemExit(f"{path} is not a latent pretraining checkpoint")
    task_contract = {k: v for k, v in contract["task"].items() if k != "schema"}
    task = SumTask(**task_contract)
    if task.contract() != contract["task"]:
        raise SystemExit("task schema mismatch")
    model = LatentModel(LatentConfig(**contract["config"])).to(device)
    model.load_state_dict(state["model"])
    readout = {k.removeprefix("readout."): v for k, v in state["probes"].items() if k.startswith("readout.")}
    return model, task, contract, digest, readout


def main(argv=None):
    args = parse_args(argv)
    if args.bench_every % args.data_chunk or args.steps % args.data_chunk:
        raise SystemExit("bench (checkpoint) and total steps must be multiples of --data-chunk for exact resume")
    if not torch.cuda.is_available():
        raise SystemExit("decoder training runs on CUDA")
    device = torch.device("cuda")
    model, task, parent, digest, readout = load_latent(args.pretrain, device)
    if model.cfg.anchor == "prototype":
        raise SystemExit("prototype-anchor checkpoints are graded by their prototypes; there is no decoder stage")
    model.eval().requires_grad_(False)
    cfg = model.cfg
    hidden = parent["optimization"]["readout_hidden"]
    contract = {"stage": "decoder", "parent": {"path": str(args.pretrain.resolve()), "sha256": digest},
                "task": task.contract(), "config": parent["config"],
                "decoder": {"init": "pretrain_readout", "hidden": hidden}
                | {k: getattr(args, k) for k in ("steps", "batch", "lr", "warmup", "seed")}}
    run = Run(args.run_dir, contract)
    torch.manual_seed(args.seed)
    corpus = Corpus(task, parent["optimization"]["corpus_seed"], parent["optimization"]["trace_fraction"], device)
    data = torch.Generator(device=device).manual_seed(args.seed + 1)
    decoder = Decoder(cfg.latent_dim, cfg.vocab, hidden).to(device)
    decoder.load_state_dict(readout)
    opt = torch.optim.AdamW(decoder.parameters(), lr=args.lr, fused=True)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: warmup_cosine(s, args.steps, args.warmup))
    step = 0
    state = run.resume()
    if state is not None:
        decoder.load_state_dict(state["decoder"])
        opt.load_state_dict(state["opt"])
        sched.load_state_dict(state["sched"])
        set_rng_state(state["rng"], data)
        step = state["step"]

    def objective(tokens, valid):
        """The pretraining readout loss: encoder latent e_t -> written token t."""
        with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
            e = model.encode(tokens).float()
        logits = decoder(e)
        ce = F.cross_entropy(logits.reshape(-1, logits.size(-1)), tokens.reshape(-1), reduction="none")
        w = valid.reshape(-1).float()
        accuracy = ((logits.argmax(-1) == tokens).reshape(-1).float() * w).sum() / w.sum()
        return (ce * w).sum() / w.sum(), accuracy

    compiled = torch.compile(objective, dynamic=False)

    def bench():
        values, rows = latent_bench(model, decoder, task, corpus)
        model.eval()
        decoder.train()
        run.log(step, values, "bench")
        run.log_samples(step, rows)
        print(f"bench {step}: " + json.dumps({k: round(v, 4) for k, v in values.items()
                                             if k.startswith(("readout", "free_mean/acc", "reencode"))}), flush=True)

    if step == 0:
        bench()  # the pretraining readout as handed over
    decoder.train()
    sums = {}
    while step < args.steps:
        if step % args.data_chunk == 0:
            pool = corpus.batches(args.batch, args.data_chunk, data)
        loss, acc = compiled(pool[0][step % args.data_chunk], pool[1][step % args.data_chunk])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        step += 1
        sums["ce"] = sums.get("ce", 0.0) + loss.detach()
        sums["accuracy"] = sums.get("accuracy", 0.0) + acc.detach()
        if step % args.log_every == 0:
            run.log(step, {k: float(v) / args.log_every for k, v in sums.items()} | {"lr": sched.get_last_lr()[0]})
            sums = {}
        if step % args.bench_every == 0 or step == args.steps:
            bench()
            run.save({"decoder": decoder.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                      "rng": rng_state(data), "step": step})
    digest = run.save({"decoder": decoder.state_dict(), "step": step, "hidden": hidden}, "final.pt")
    print(f"final.pt sha256 {digest}", flush=True)
    run.close()


if __name__ == "__main__":
    main()
