#!/usr/bin/env python3
"""Queue-only numerical audit of the exact first one-pass SFT minibatch.

No optimizer or backward pass is constructed. This is a numerical correctness
diagnostic, not a reduced training run or efficacy evidence. Existing runs,
checkpoints and dataset orders are read without modification.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
from contextlib import nullcontext
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
import torch.nn.functional as F

from postraining.latent_jepa.env import load_pretrained
from postraining.latent_jepa.runs import sha256_file
from postraining.latent_jepa.sft_onepass import (GoldPolicy, ce_loss, configure_trainable, digest_ids,
                                               gold_batch, question_id)
import postraining.latent_jepa.sft_onepass as onepass_source


def state_digest(module):
    digest = hashlib.sha256()
    for name, tensor in sorted(module.state_dict().items()):
        digest.update(name.encode())
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def summary(logits, targets, token_ids):
    chosen = logits[targets].detach().float()
    loss = F.cross_entropy(chosen, token_ids, reduction="none")
    top = chosen.topk(2, dim=-1).values
    return chosen, {"answer_ce": float(loss.mean()), "answer_tokens": len(token_ids),
                    "teacher_forced_token_accuracy": float((chosen.argmax(-1) == token_ids).float().mean()),
                    "minimum_argmax_margin": float((top[:, 0] - top[:, 1]).min()),
                    "mean_argmax_margin": float((top[:, 0] - top[:, 1]).mean())}


def compare(left, right, row_ids):
    delta = right - left
    changed = right.argmax(-1) != left.argmax(-1)
    left_lp, right_lp = left.log_softmax(-1), right.log_softmax(-1)
    kl = (left_lp.exp() * (left_lp - right_lp)).sum(-1)
    return {"max_absolute_logit_difference": float(delta.abs().max()),
            "rms_logit_difference": float(delta.square().mean().sqrt()),
            "mean_teacher_forced_softmax_kl": float(kl.mean()),
            "max_teacher_forced_softmax_kl": float(kl.max()),
            "different_argmax_tokens": int(changed.sum()),
            "answer_tokens": len(changed),
            "affected_prompt_ids": sorted(set(row_ids[changed].cpu().tolist()))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frozen-run", type=Path, required=True)
    parser.add_argument("--unfrozen-run", type=Path, required=True)
    parser.add_argument("--pretrain", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is mandatory; no CPU fallback")
    if args.output_dir.exists():
        raise SystemExit("output directory must be fresh")
    manifests = [json.loads((path / "manifest.json").read_text())["contract"]
                 for path in (args.frozen_run, args.unfrozen_run)]
    if manifests[0]["arm"] != manifests[1]["arm"]:
        raise SystemExit("comparison must use the same arm")
    for key in ("parents", "data", "dataset", "model"):
        if manifests[0][key] != manifests[1][key]:
            raise SystemExit(f"runs differ in {key}")
    if [m["interface"] for m in manifests] != ["frozen", "unfrozen"]:
        raise SystemExit("provide frozen and unfrozen runs in that order")
    batch = manifests[0]["sft"]["batch"]
    if batch != manifests[1]["sft"]["batch"]:
        raise SystemExit("batch sizes differ")
    orders = []
    for path in (args.frozen_run, args.unfrozen_run):
        with open(path / "dataset_order.jsonl") as stream:
            orders.append([json.loads(next(stream)) for _ in range(batch)])
        snapshot = path / "source" / "sft_onepass.py"
        if sha256_file(snapshot) != sha256_file(Path(onepass_source.__file__)):
            raise SystemExit(f"current trainer differs from run snapshot {snapshot}")
    if orders[0] != orders[1]:
        raise SystemExit("first minibatches differ")
    device = torch.device("cuda")
    torch.manual_seed(manifests[0]["sft"]["seed"])
    torch._dynamo.config.suppress_errors = False
    torch.backends.cuda.matmul.allow_tf32 = True
    arm = manifests[0]["arm"]
    pre = load_pretrained(args.pretrain, device, arm=arm)
    if pre.digest != manifests[0]["parents"]["pretrain"]:
        raise SystemExit("wrong parent checkpoint")
    env = pre.env
    rows = orders[0]
    episodes = env.train.select([r["eligible_pool_index"] for r in rows])
    if [question_id(q) for q in episodes.questions] != [r["id"] for r in rows]:
        raise SystemExit("dataset indices no longer identify expected questions")
    width = pre.model.cfg.max_len if arm == "latent" else pre.model.body.pos.shape[0]
    tokens, valid, targets = gold_batch(episodes, env.corpus.slots, width, device)
    answer_ids = tokens[:, 1:][targets]
    prompt_indices = torch.arange(len(rows), device=device)[:, None].expand_as(targets)[targets]
    outputs, measurements = {}, {}
    state_hashes = {}
    # Compile the same GoldPolicy, preserving its exact production return signature.
    # A no-grad warmup on the first fixed dev batch reproduces production's initial
    # evaluation specialization before the first grad-enabled training forward.
    dev = env.dev.panel(manifests[0]["sft"]["dev_per_module"], manifests[0]["sft"]["seed"])
    dev_part = dev.select(list(range(min(batch, len(dev)))))
    warm_tokens, warm_valid, _ = gold_batch(dev_part, env.corpus.slots, width, device)
    for precision in ("strict_fp32", "bf16"):
        torch.backends.cuda.matmul.allow_tf32 = precision != "strict_fp32"
        torch.backends.cudnn.allow_tf32 = precision != "strict_fp32"
        for interface in ("frozen", "unfrozen"):
            torch._dynamo.reset()
            actor = copy.deepcopy(pre.model)
            configure_trainable(actor, arm, interface)
            policy = GoldPolicy(actor, arm).eval()
            before = state_digest(policy)
            modes = ("eager",) if precision == "strict_fp32" else ("eager", "compiled")
            for mode in modes:
                forward = policy if mode == "eager" else torch.compile(policy, fullgraph=True, dynamic=False)
                amp = lambda: torch.autocast("cuda", torch.bfloat16) if precision == "bf16" else nullcontext()
                if mode == "compiled":
                    with torch.no_grad(), amp():
                        warm = forward(warm_tokens, warm_valid)
                    del warm
                for grad_enabled in (False, True):
                    label = f"{precision}_{mode}_{interface}_{'grad' if grad_enabled else 'nograd'}"
                    with torch.set_grad_enabled(grad_enabled), amp():
                        logits = forward(tokens, valid)
                        full_loss = ce_loss(logits, tokens, targets)
                    selected, stats = summary(logits, targets, answer_ids)
                    stats["production_full_tensor_loss"] = float(full_loss.detach())
                    with torch.set_grad_enabled(grad_enabled), amp():
                        repeat = forward(tokens, valid)
                    stats["repeat_max_abs_difference"] = float((repeat[targets].detach() - selected).abs().max())
                    outputs[label] = selected
                    measurements[label] = stats
                    print(json.dumps({"variant": label, **stats}), flush=True)
                    del logits, full_loss, repeat
            after = state_digest(policy)
            if before != after:
                raise RuntimeError("diagnostic unexpectedly mutated model parameters/buffers")
            state_hashes[f"{precision}_{interface}"] = before
            del policy, actor
    pairs = {}
    for precision in ("strict_fp32", "bf16"):
        for mode in (("eager",) if precision == "strict_fp32" else ("eager", "compiled")):
            for grad in ("grad", "nograd"):
                left, right = f"{precision}_{mode}_frozen_{grad}", f"{precision}_{mode}_unfrozen_{grad}"
                pairs[f"{left}__vs__{right}"] = compare(outputs[left], outputs[right], prompt_indices)
    reference = outputs["strict_fp32_eager_frozen_grad"]
    for label, value in outputs.items():
        pairs[f"strict_fp32_reference__vs__{label}"] = compare(reference, value, prompt_indices)
    for interface in ("frozen", "unfrozen"):
        for mode in ("eager", "compiled"):
            left, right = f"bf16_{mode}_{interface}_nograd", f"bf16_{mode}_{interface}_grad"
            pairs[f"{left}__vs__{right}"] = compare(outputs[left], outputs[right], prompt_indices)
    report = {"purpose": "numerical diagnostic; no optimizer, no backward, no training efficacy inference",
              "arm": arm, "pretrain_sha256": pre.digest, "torch": torch.__version__,
              "device": torch.cuda.get_device_name(), "source_sha256": sha256_file(Path(__file__)),
              "trainer_sha256": sha256_file(Path(onepass_source.__file__)),
              "first_batch_ids_sha256": digest_ids([r["id"] for r in rows]),
              "first_batch_prompt_ids": [r["id"] for r in rows],
              "model_state_hashes_before_equals_after": state_hashes,
              "measurements": measurements, "comparisons": pairs}
    args.output_dir.mkdir(parents=True)
    (args.output_dir / "precision.json").write_text(json.dumps(report, indent=2, sort_keys=True))
    print(f"report {args.output_dir / 'precision.json'}", flush=True)


if __name__ == "__main__":
    main()
