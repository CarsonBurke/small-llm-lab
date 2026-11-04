"""Recover missing initial dev outcomes using the original frozen source.

Evaluation only: no optimizer, backward, training, CPU model forward, altered
precision, compilation, new seeds, or sealed evaluation. Submit through MLQ.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path


RUNS = {
    "latent": {
        "parent": "ljepa_bpe_latent_w3_v11recipe_90k_v1_20261026",
        "old": ["ljepa_rl_bpe_latent_score_90k_s0.05_v1_20261026",
                "ljepa_rl_bpe_latent_sft_90k_s0.05_v1_20261026"],
        "prefix": "free_mean", "expected": 109 / 576,
    },
    "token": {
        "parent": "ljepa_bpe_token_l6_90k_v1_20261026",
        "old": ["ljepa_rl_bpe_token_score_90k_t0.5_v1_20261026",
                "ljepa_rl_bpe_token_sft_90k_t0.5_v1_20261026"],
        "prefix": "greedy", "expected": 233 / 576,
    },
}


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def prompt_keys(rows):
    keys = [(r["module"], r["question"], r["target"]) for r in rows]
    if len(keys) != len(set(keys)):
        raise ValueError("duplicate evaluation prompt keys")
    return keys


def verify_reconstruction(rows, metrics, finals, *, prefix, expected):
    keys = prompt_keys(rows)
    if len(rows) != 576 or set(Counter(r["module"] for r in rows).values()) != {32}:
        raise ValueError("expected 576 prompts, 32 in each of 18 modules")
    observed = sum(r["reward"] for r in rows) / len(rows)
    initial = next(r for r in metrics if r["kind"] == "bench_dev" and r["step"] == 0)
    if abs(observed - expected) > 1e-7 or abs(observed - initial[prefix + "/accuracy"]) > 1e-7:
        raise ValueError(f"initial accuracy did not reproduce: reconstructed={observed}, "
                         f"recorded={initial[prefix + '/accuracy']}, expected={expected}")
    for module in sorted({r["module"] for r in rows}):
        values = [r["reward"] for r in rows if r["module"] == module]
        if abs(sum(values) / len(values) - initial[f"{prefix}_module/{module}"]) > 1e-7:
            raise ValueError(f"initial module accuracy did not reproduce: {module}")
    for final in finals:
        if set(keys) != set(prompt_keys(final)):
            raise ValueError("reconstructed initial keys differ from saved final prompt keys")
    return observed


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--runs-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    source, root, output = args.source_root.resolve(), args.runs_root.resolve(), args.output.resolve()
    package = source / "postraining/latent_jepa"
    if not (package / "rl.py").is_file():
        parser.error("source-root must contain the original postraining/latent_jepa package")
    if output.exists() or not output.is_relative_to(root):
        parser.error("output must be a NEW directory inside runs-root")
    if any(name == "postraining" or name.startswith("postraining.") for name in sys.modules):
        raise RuntimeError("postraining imported before installing the original source path")
    source_hashes = {p.name: sha256(p) for p in sorted(package.glob("*.py"))}
    old_manifests = {}
    for specification in RUNS.values():
        for name in specification["old"]:
            old_manifests[name] = json.loads((root / name / "manifest.json").read_text())
            expected_sources = old_manifests[name]["contract"]["sources"]
            if source_hashes != expected_sources:
                raise ValueError(f"original frozen source differs from {name}'s source contract")
    sys.path.insert(0, str(source))
    import torch
    from postraining.latent_jepa.env import load_pretrained
    from postraining.latent_jepa.gate import load_grader
    from postraining.latent_jepa.text import episode_rollout
    if Path(sys.modules[load_pretrained.__module__].__file__).resolve() != package / "env.py":
        raise RuntimeError("import did not use the requested frozen source")
    if not torch.cuda.is_available():
        raise SystemExit("initial-outcome reconstruction requires CUDA; no CPU fallback")
    torch.set_default_dtype(torch.float32)
    torch.backends.cuda.matmul.allow_tf32 = True
    device = torch.device("cuda")
    manifest = {"schema": "latent_jepa_initial_reconstruction/v1", "stage": "evaluation_only",
                "source_root": str(source), "source_sha256": source_hashes,
                "script_sha256": sha256(Path(__file__).resolve()), "torch": torch.__version__,
                "device": torch.cuda.get_device_name(), "precision": "fp32; TF32 matmul allowed; no autocast",
                "optimizer_updates": 0, "backward_passes": 0, "sealed_evaluation": False,
                "panel": "dev.fitting_as_bytes(seq_len, slots).panel(32, 0); one full batched rollout per arm",
                "arms": {}}
    outputs = {}
    for arm, specification in RUNS.items():
        checkpoint = root / specification["parent"] / "final.pt"
        pre = load_pretrained(checkpoint, device, arm=arm)
        model, env = pre.model.eval(), pre.env
        if any(p.device.type != "cuda" or p.dtype != torch.float32 for p in model.parameters()):
            raise ValueError("original model must execute on CUDA in fp32")
        for name in specification["old"]:
            if pre.digest != old_manifests[name]["contract"]["parents"]["pretrain"]:
                raise ValueError(f"parent checkpoint differs from {name}")
        corpus = env.corpus
        episodes = corpus.splits["dev"].fitting_as_bytes(corpus.seq_len, corpus.slots).panel(32, 0)
        with torch.no_grad():
            if arm == "latent":
                decoder, decoder_digest = load_grader(None, model, device)
                for name in specification["old"]:
                    if decoder_digest != old_manifests[name]["contract"]["parents"]["decoder"]:
                        raise ValueError("decoder lineage differs from old latent arms")
                ro = episode_rollout(model, decoder, episodes, slots=corpus.slots, max_answer=env.max_answer)
            else:
                ro = env.token_rollout(model, episodes)
        rewards = ro.rewards.cpu().tolist()
        rows = [{"module": episodes.modules[i], "question": episodes.questions[i],
                 "target": episodes.answers[i], "answer": ro.answers[i], "reward": float(rewards[i])}
                for i in range(len(episodes))]
        finals = [jsonl(root / name / "outcomes_dev.jsonl") for name in specification["old"]]
        for name in specification["old"]:
            accuracy = verify_reconstruction(rows, jsonl(root / name / "metrics.jsonl"), finals,
                                             prefix=specification["prefix"], expected=specification["expected"])
        outputs[arm] = "".join(json.dumps(row) + "\n" for row in rows)
        manifest["arms"][arm] = {
            "checkpoint": str(checkpoint), "checkpoint_sha256": pre.digest,
            "accuracy": accuracy, "n_prompts": len(rows), "module_counts": dict(Counter(episodes.modules)),
            "outcomes_sha256": hashlib.sha256(outputs[arm].encode()).hexdigest(),
            "prompt_keys_sha256": hashlib.sha256(json.dumps(prompt_keys(rows)).encode()).hexdigest(),
            "old_runs": {name: {filename: sha256(root / name / filename)
                         for filename in ("manifest.json", "metrics.jsonl", "outcomes_dev.jsonl")}
                         for name in specification["old"]},
            "corpus_contract": corpus.contract(), "matched_all_initial_task_accuracies": True,
            "matched_final_prompt_keys": True,
        }
        print(f"{arm}: reproduced initial accuracy={accuracy:.10f}, n={len(rows)}", flush=True)
        del model, pre, env, corpus, episodes, ro
        if arm == "latent":
            del decoder
    if manifest["arms"]["latent"]["prompt_keys_sha256"] != manifest["arms"]["token"]["prompt_keys_sha256"]:
        raise ValueError("latent and token initial prompt panels differ")
    output.mkdir(parents=True, exist_ok=False)
    for arm, contents in outputs.items():
        (output / f"{arm}_outcomes_dev.jsonl").write_text(contents)
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(output / "manifest.json", flush=True)


if __name__ == "__main__":
    main()
