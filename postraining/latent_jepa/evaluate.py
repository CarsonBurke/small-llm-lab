"""Re-bench a finished latent pretraining checkpoint with the current bench.

Bench metrics are added over time (the token-bottleneck control, decoder
comparisons); a finished run keeps the bench it was trained with. This
writes the current bench of its final weights, through its pretraining
readout and (prototype anchor) its prototypes, into a new run directory
bound to the checkpoint's SHA-256.

    python -m postraining.latent_jepa.evaluate --run-dir postraining/runs/<name> --pretrain .../final.pt
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from .bench import latent_bench
from .decoder import load_latent
from .model import Decoder
from .runs import Run
from .task import Corpus


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--pretrain", type=Path, required=True)
    args = ap.parse_args(argv)
    if not torch.cuda.is_available():
        raise SystemExit("the bench runs on CUDA")
    device = torch.device("cuda")
    model, task, parent, digest, readout = load_latent(args.pretrain, device)
    model.eval().requires_grad_(False)
    decoder = Decoder(model.cfg.latent_dim, model.cfg.vocab, parent["optimization"]["readout_hidden"]).to(device)
    decoder.load_state_dict(readout)
    run = Run(args.run_dir, {"stage": "evaluate", "parent": {"path": str(args.pretrain.resolve()), "sha256": digest},
                             "task": task.contract(), "config": parent["config"]})
    corpus = Corpus(task, parent["optimization"]["corpus_seed"], parent["optimization"]["trace_fraction"], device)
    step = int(torch.load(args.pretrain, map_location="cpu", weights_only=False)["step"])
    values, rows = latent_bench(model, decoder.eval(), task, corpus)
    run.log(step, values, "bench")
    run.log_samples(step, rows)
    print(json.dumps({k: round(v, 4) for k, v in values.items()
                      if k.startswith(("free_mean/acc", "free_bottleneck", "proto_free_mean/acc",
                                       "proto_free_bottleneck"))}), flush=True)
    run.close()


if __name__ == "__main__":
    main()
