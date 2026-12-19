"""Train one sim run and write canonical JSONL metrics.

    python -m sims.attention_credit.train --rule vanilla --context-len 128 --out logs/attention_credit/x

Every eval row reports, per task: loss in excess of the Bayes optimum, accuracy
against the noise-free answer, the best head's attention mass on the answer
keys, mean attention entropy and top-key mass, and the median ratio of soft
(``p_star``) to hard (sampled-label) score-gradient norms. Training rows report
the share of the rule's absolute score update that lands on answer keys.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import math
import os
import queue
import threading
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from .credit import PRESETS, CreditSpec
from .ensemble import by_member
from .guard import LevelSetGuard
from .optim import build_optimizer
from .natural import AttentionFisher
from .mixture import MixtureScout
from .model import CreditSim, ModelConfig, credit_loss, lock_loss, lock_loss_on
from .scout import Scout, scout_loss
from .sparse import SPARSE_PRESETS, SparseRouter, SparseSpec
from .task import TASKS, Batch, TaskConfig, TaskSampler, bayes_loss

EVAL_SEED_OFFSET = 10_000_019
CALIB_SEED_OFFSET = 20_000_003
PROBE_SEED = 7_777_777
CREDIT_TELEMETRY = ("answer_share_by_query", "answer_adv_by_query", "answer_adv_rank_by_query", "answer_lift_by_query")


@dataclasses.dataclass(frozen=True)
class TrainConfig:
    steps: int = 3000
    batch_size: int = 64
    lr: float = 3e-3
    weight_decay: float = 0.0
    warmup: int = 100
    min_lr_frac: float = 0.1
    eval_every: int = 50
    eval_batches: int = 8
    eval_batch_size: int = 128
    probe_size: int = 64
    seed: int = 0
    threads: int = 2
    # Ratchet test: for the first lock_steps, every head is trained with the
    # exact gradient plus a loss that holds retrieval attention on a worse key
    # (model.lock_loss, ``lock_target``), identically for every rule. After that
    # the rule under test runs alone, starting from a head that reads that key.
    lock_steps: int = 0
    lock_weight: float = 1.0
    lock_target: str = "decoy"
    lock_mass: float = 0.9  # per-row locked mass the lock holds; see model.lock_loss
    # "adamw" everywhere, or "muon": modded-nanogpt's split, Muon on the hidden
    # projection matrices and AdamW on the rest (optim.py).
    optimizer: str = "adamw"
    # First-moment decay of the optimizer on the hidden matrices (Adam's beta1,
    # or Muon's momentum); None keeps the optimizer's default (0.9 / 0.95). A long
    # window averages per-step noise out of a direction that is consistent
    # across steps; Muon's polar step then gives that direction a full-size
    # step, where Adam's per-element normaliser still divides by the raw noise.
    momentum: float | None = None
    # Attention-Fisher natural gradient on W_q and W_k (natural.py), with this
    # relative damping; 0 is off. Its factors are observed from the first step,
    # and it preconditions from the lock's release on, so a locked arm starts
    # from the same state as the plain optimizer's.
    attn_fisher_damping: float = 0.0
    # Natural commitment, the lock without a forced loss: for the first
    # shift_step steps the task's local_shortcut is early_local_shortcut (1.0:
    # the last position always holds the retrieval answer, an easy positional
    # read that is as good as the cue match), then the configured task. Eval is
    # always on the configured task. 0 is off.
    shift_step: int = 0
    early_local_shortcut: float = 1.0

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)


def source_digest() -> str:
    """SHA-256 over the sim's source files, so a run records the code that made it."""
    h = hashlib.sha256()
    for path in sorted(Path(__file__).parent.glob("*.py")):
        h.update(path.name.encode() + b"\0" + path.read_bytes())
    return h.hexdigest()


# Taken at import, so a long-lived sweep worker records the code it loaded,
# not whatever is on disk when a later run starts.
SOURCE_SHA256 = source_digest()


class Prefetcher:
    """Draws each step's folded training batch on a background thread, so the
    CPU sampler overlaps the device's work. Only this thread touches the
    generators, in step order, so the batches are exactly the ones a loop would
    draw. The sampler's tensor ops release the GIL."""

    def __init__(self, sampler: TaskSampler, batch_size: int, generators: list[torch.Generator], steps: int,
                 depth: int = 4, early: tuple[int, TaskSampler] | None = None):
        """``early``: (n, sampler) draws the first n steps' batches from another
        sampler (a task shift; see TrainConfig.shift_step)."""
        self._queue: queue.Queue = queue.Queue(maxsize=depth)
        self._stop = threading.Event()

        def produce() -> None:
            try:
                for step in range(steps):
                    source = early[1] if early is not None and step < early[0] else sampler
                    batch = Batch.fold([source.sample(batch_size, g) for g in generators])
                    while not self._stop.is_set():
                        try:
                            self._queue.put(batch, timeout=0.1)
                            break
                        except queue.Full:
                            continue
                    if self._stop.is_set():
                        return
            except BaseException as exc:  # surfaced by the consumer's next()
                self._queue.put(exc)

        self._thread = threading.Thread(target=produce, name="sim-prefetch", daemon=True)
        self._thread.start()

    def next(self) -> Batch:
        item = self._queue.get()
        if isinstance(item, BaseException):
            raise item
        return item

    def close(self) -> None:
        self._stop.set()
        self._thread.join()


def lr_at(step: int, cfg: TrainConfig) -> float:
    if step < cfg.warmup:
        return cfg.lr * (step + 1) / cfg.warmup
    progress = (step - cfg.warmup) / max(1, cfg.steps - cfg.warmup)
    cosine = 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))
    return cfg.lr * (cfg.min_lr_frac + (1 - cfg.min_lr_frac) * cosine)


def score_grad_norms(fwd, batch: Batch) -> tuple[torch.Tensor, torch.Tensor]:
    """Norm over (heads, keys) of each query token's exact score gradient under
    the soft (``p_star``) and the hard (sampled-label) loss, (B, Q) each. ``fwd``
    must come from a forward with gradients enabled."""
    logp = torch.log_softmax(fwd.logits, -1)
    soft = -(batch.p_star * logp).sum()
    hard = -logp.gather(-1, batch.targets[..., None]).sum()
    (g_soft,) = torch.autograd.grad(soft, fwd.scores, retain_graph=True)
    (g_hard,) = torch.autograd.grad(hard, fwd.scores)
    return tuple(g.square().sum(dim=(1, 3)).sqrt() for g in (g_soft, g_hard))


def evaluate(model: CreditSim, batches: list[Batch]) -> list[dict]:
    """One eval row per member, from folded eval batches. One forward per batch
    serves the metrics and both score-gradient norms."""
    E = model.members
    sums: dict[str, list[torch.Tensor]] = {}

    def add(key: str, value: torch.Tensor) -> None:
        sums.setdefault(key, []).append(by_member(value, E))

    for batch in batches:
        with torch.enable_grad():
            fwd = model(batch)
            soft, hard = score_grad_norms(fwd, batch)
        with torch.no_grad():
            add_metrics(add, fwd, batch, soft, hard)

    # (E, rows, ...) per key, moved once: the aggregation below is many small reductions.
    cat = {k: torch.cat(v, 1).cpu() for k, v in sums.items()}
    task = batches[0].task.cpu()
    return [summarise_eval({k: v[e] for k, v in cat.items()}, task) for e in range(E)]


def add_metrics(add, fwd, batch: Batch, soft: torch.Tensor, hard: torch.Tensor) -> None:
    """Per-row eval metrics of one batch, passed to ``add(key, value)``."""
    logp = torch.log_softmax(fwd.logits, -1)
    loss = -logp.gather(-1, batch.targets[..., None])[..., 0]
    expected = -(batch.p_star * logp).sum(-1)  # (B, Q), noise-free estimate of loss
    add("expected_loss", expected)
    add("sampled_loss", loss)
    add("bayes", bayes_loss(batch))
    add("correct", (fwd.logits.argmax(-1) == batch.clean).to(logp.dtype))
    a = fwd.attn  # (B, H, Q, T)
    answer = (a * batch.relevant[:, None]).sum(-1).permute(0, 2, 1)  # (B, Q, H)
    add("answer_mass", answer)
    # Per query, the head that reads it best: heads may split the cues.
    add("answer_routed", answer.max(-1).values)
    add("decoy_routed", (a * batch.decoy[:, None]).sum(-1).max(1).values)
    add("entropy", -(a * a.clamp_min(1e-30).log()).sum(-1).mean(1))
    add("top_mass", a.max(-1).values.mean(1))
    add("soft_hard_ratio", soft / hard.clamp_min(1e-30))
    if fwd.routing is not None:
        add("answer_selected", fwd.routing.answer_selected)


def summarise_eval(cat: dict[str, torch.Tensor], task: torch.Tensor) -> dict:
    out: dict = {}
    for t, name in enumerate(TASKS):
        cols = (task == t).nonzero()[:, 0]
        if cols.numel() == 0:
            continue
        excess = (cat["expected_loss"][:, cols] - cat["bayes"][:, cols]).mean()
        per_head = cat["answer_mass"][:, cols].mean(dim=(0, 1))  # (H,)
        out[name] = {
            "excess": excess.item(),
            "sampled_loss": cat["sampled_loss"][:, cols].mean().item(),
            "bayes": cat["bayes"][:, cols].mean().item(),
            "acc": cat["correct"][:, cols].mean().item(),
            "answer_mass_best_head": per_head.max().item(),
            "answer_mass_by_head": per_head.tolist(),
            "answer_mass_routed": cat["answer_routed"][:, cols].mean().item(),
            "decoy_mass_routed": cat["decoy_routed"][:, cols].mean().item(),
            "entropy": cat["entropy"][:, cols].mean().item(),
            "top_mass": cat["top_mass"][:, cols].mean().item(),
            "soft_hard_ratio_median": cat["soft_hard_ratio"][:, cols].median().item(),
        }
        if "answer_selected" in cat:  # sparse runs: fraction of answer keys the router let in
            out[name]["answer_selected"] = cat["answer_selected"][:, cols].mean().item()
    out["total_excess"] = sum(out[n]["excess"] for n in TASKS if n in out) / len(TASKS)
    return out


def run(
    task_cfg: TaskConfig,
    model_cfg: ModelConfig,
    train_cfg: TrainConfig,
    spec: CreditSpec,
    out_dir: Path,
    rule_name: str = "custom",
    sparse: SparseSpec | None = None,
    device: str = "cpu",
) -> dict:
    """One run: an ensemble of one. Raises if it diverged."""
    (result,) = run_ensemble(task_cfg, model_cfg, train_cfg, spec, {train_cfg.seed: out_dir}, rule_name, sparse, device)
    if isinstance(result, Exception):
        raise result
    return result


def run_ensemble(
    task_cfg: TaskConfig,
    model_cfg: ModelConfig,
    train_cfg: TrainConfig,
    spec: CreditSpec,
    out_dirs: dict[int, Path],
    rule_name: str = "custom",
    sparse: SparseSpec | None = None,
    device: str = "cpu",
) -> list[dict | Exception]:
    """Runs that differ only in seed, trained as one ensemble (model.py,
    "Ensembles"). ``out_dirs`` maps each seed to its run directory, which gets
    the same files a solo run writes; ``train_cfg.seed`` is ignored. Returns,
    per seed, its final eval row, or the exception that stopped it: a member
    whose gradient goes non-finite is frozen and reported, and the rest go on.

    ``device`` "cuda" is for jobs submitted through mlq. Batches and every
    random draw come from per-member CPU generators, so a member's data,
    init and draws depend only on its seed, never on the device or ensemble;
    only float rounding does.
    """
    if device == "cpu" and torch.cuda.is_initialized():
        raise RuntimeError("a CPU run found CUDA initialised; GPU work must go through mlq")
    torch.set_num_threads(train_cfg.threads)
    if train_cfg.lock_steps % train_cfg.eval_every:
        raise ValueError("lock_steps must be a multiple of eval_every, so an eval marks the release")
    seeds = tuple(out_dirs)
    E = len(seeds)
    metrics_paths = [out_dirs[s] / "metrics.jsonl" for s in seeds]
    for path in metrics_paths:
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            raise FileExistsError(f"{path} exists; runs are immutable")

    sampler = TaskSampler(task_cfg)
    model = CreditSim(
        sampler.vocab.size, task_cfg.n_content, task_cfg.context_len, model_cfg, sampler.vocab.sibling_pairs(), seeds
    )
    if spec.eval_weight and model_cfg.train_embeddings:
        # Trainable embeddings feed keys and queries as well as values, so the
        # evaluator's single-read loss would move the scores.
        raise ValueError("the evaluator needs frozen embeddings (train_embeddings=False)")
    if spec.eval_weight and spec.eval_top + spec.eval_sample > task_cfg.context_len:
        raise ValueError("the evaluator's candidates exceed the context")
    if sparse is not None:
        # Rules that act on every key (natq's Fisher, uniform_natural's mean,
        # the scout, marg's single-key reads) would include the masked ones.
        # Posterior rules spread credit over the read keys only (credit.posterior).
        # credit_orth's centred scores, the guard's departure and the
        # evaluator's candidates would include masked keys too.
        if (
            spec.score_rule not in ("vanilla", "posterior") or spec.natq or spec.marg_weight or spec.attn_supervision
            or spec.credit_orth or spec.credit_guard or spec.eval_weight
        ):
            raise ValueError("sparse attention runs with the vanilla or a posterior credit rule only")
        if model_cfg.qk_norm or model_cfg.head_gate:
            # sparse.py computes its own scores and reads without either.
            raise ValueError("sparse attention runs with the plain attention only")
        model.router = SparseRouter(sparse, model)
    if spec.score_rule == "scout":
        if sparse is not None:
            raise ValueError("the scout rule is for dense attention")
        model.scout = Scout(model_cfg.d_model, model_cfg.n_heads, model_cfg.d_head, seeds)
    if spec.mix_distill > 0:
        if sparse is not None:
            raise ValueError("the mixture scout is for dense attention")
        model.mixture = MixtureScout(model, task_cfg.n_content)
    model.to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = build_optimizer(model, train_cfg.optimizer, train_cfg.lr, train_cfg.weight_decay, train_cfg.momentum)
    guard = LevelSetGuard(model, betas=(0.9, 0.95)) if spec.credit_guard else None
    fisher = AttentionFisher(model, damping=train_cfg.attn_fisher_damping) if train_cfg.attn_fisher_damping else None

    train_gens = [torch.Generator().manual_seed(s) for s in seeds]
    # Calibration draws get their own stream so every rule sees the same batches.
    calib_gens = [torch.Generator().manual_seed(s + CALIB_SEED_OFFSET) for s in seeds]
    eval_gens = [torch.Generator().manual_seed(s + EVAL_SEED_OFFSET) for s in seeds]
    eval_batches = [
        Batch.fold([sampler.sample(train_cfg.eval_batch_size, g) for g in eval_gens]).to(device)
        for _ in range(train_cfg.eval_batches)
    ]
    # The probe set is shared by every seed and rule, so attention patterns
    # can be compared across runs.
    probe_one = sampler.sample(train_cfg.probe_size, torch.Generator().manual_seed(PROBE_SEED))
    probe = Batch.fold([probe_one] * E).to(device)
    probe_steps = sorted({0, train_cfg.steps // 10, train_cfg.steps // 4, train_cfg.steps // 2, train_cfg.steps, train_cfg.lock_steps})
    probes: list[dict[int, torch.Tensor]] = [{} for _ in seeds]

    files = [path.open("w") for path in metrics_paths]
    for seed, f in zip(seeds, files):
        header = {
            "kind": "header",
            "rule": rule_name,
            "spec": spec.to_dict(),
            "task": task_cfg.to_dict(),
            "model": model_cfg.to_dict(),
            "train": dataclasses.replace(train_cfg, seed=seed).to_dict(),
            "params": sum(p.numel() for p in model.parameters()) // E,
            "source_sha256": SOURCE_SHA256,
            "device": device,
            "ensemble_seeds": list(seeds),
        }
        if sparse is not None:  # dense headers keep their original keys
            header["sparse"] = sparse.to_dict()
        f.write(json.dumps(header) + "\n")

    # Telemetry is summed on the device and read at evals, so steps never wait on the host.
    window: dict[str, torch.Tensor] = {}
    window_steps = 0
    alive = torch.ones(E, dtype=torch.bool, device=device)
    results: list[dict | Exception | None] = [None] * E
    started = time.perf_counter()
    early = None
    if train_cfg.shift_step:
        if train_cfg.lock_steps:
            raise ValueError("a task shift and a forced lock are two ways to commit a head; use one")
        early = (train_cfg.shift_step, TaskSampler(dataclasses.replace(task_cfg, local_shortcut=train_cfg.early_local_shortcut)))
    batches = Prefetcher(sampler, train_cfg.batch_size, train_gens, train_cfg.steps, early=early)
    try:
        for step in range(train_cfg.steps + 1):
            if step % train_cfg.eval_every == 0 or step == train_cfg.steps:
                live = alive.tolist()
                for e, ok in enumerate(live):
                    if not ok and results[e] is None:
                        results[e] = FloatingPointError(f"non-finite gradient before step {step}")
                        files[e].close()
                model.eval()
                rows = evaluate(model, eval_batches)
                means = {k: (v / max(window_steps, 1)).cpu() for k, v in window.items()}
                for e, row in enumerate(rows):
                    if results[e] is not None:
                        continue
                    row = {"kind": "eval", "step": step, **row}
                    if model.qk_log_scale is not None:
                        row["qk_scale"] = (model.qk_cap * model.qk_log_scale[e].detach().exp()).tolist()
                    for key, mean in means.items():
                        row["train_" + key.removesuffix("_by_query")] = {
                            name: mean[e, sampler.task == t].mean().item() for t, name in enumerate(TASKS)
                        }
                    row["elapsed_s"] = time.perf_counter() - started
                    files[e].write(json.dumps(row) + "\n")
                    files[e].flush()
                    if step == train_cfg.steps:
                        results[e] = row
                window.clear()
                window_steps = 0
            if step in probe_steps:
                # In eval mode, as the eval rows: an exploring router reads its top-k.
                model.eval()
                with torch.no_grad():
                    attn = by_member(model(probe).attn, E).half().cpu()
                for e in range(E):
                    probes[e][step] = attn[e]
            model.train()
            if step == train_cfg.steps:
                break

            for group in opt.param_groups:
                group["lr"] = lr_at(step, train_cfg)
            batch = batches.next().to(device)
            model.split_credit = step >= train_cfg.lock_steps
            if step < train_cfg.lock_steps:
                # The lock trains under the exact rule, but keeps the spec's
                # mixture fields so the mixture scout trains (and, with
                # mix_lock, is locked) through it.
                # Modules that never move attention train through the lock: the
                # mixture scout, and the evaluator (values and readout). Credit on
                # attention (the rule, distillation, eval_mix) waits for release.
                lock_spec = dataclasses.replace(
                    PRESETS["vanilla"], mix_distill=spec.mix_distill, mix_target=spec.mix_target, mix_lock=spec.mix_lock,
                    eval_weight=spec.eval_weight, eval_top=spec.eval_top, eval_sample=spec.eval_sample,
                    eval_mix=spec.eval_mix,
                )
                loss, fwd, state = credit_loss(model, batch, lock_spec, calib_gens, aux_credit=False)
                if spec.mix_lock:
                    loss = loss + train_cfg.lock_weight * lock_loss_on(
                        state.mix_log_prior[:, None], batch, train_cfg.lock_target, train_cfg.lock_mass, E
                    )
                loss = loss + train_cfg.lock_weight * lock_loss(fwd, batch, train_cfg.lock_target, train_cfg.lock_mass)
            else:
                loss, fwd, state = credit_loss(model, batch, spec, calib_gens)
            opt.zero_grad(set_to_none=True)
            guarded = guard is not None and state.spec.credit_guard
            loss.backward(retain_graph=guarded)
            departure = guard.departure_grads(fwd.scores, state.departure) if guarded else None
            if model.scout is not None:
                # Fitted in the lock phase too: it never changes the read, so the
                # lock trajectory stays the same for every rule.
                fit = scout_loss(state.scout_pred, state.advantage, members=E)
                fit.sum().backward()
                state.telemetry["scout_fit_by_query"] = fit.detach()[:, None].expand(E, batch.queries.shape[1])
            # A member whose gradient is non-finite stops for good: its gradients
            # are zeroed from then on (members share no parameters, so it cannot
            # touch the others) and it is reported at the next eval.
            if fisher is not None:
                fisher.observe(fwd)
                if step >= train_cfg.lock_steps:
                    fisher.precondition()
            grads = [p.grad for p in params if p.grad is not None]
            for g in grads:
                alive &= torch.isfinite(g).flatten(1).all(1)
            for g in grads:
                g.masked_fill_(~alive.view(E, *[1] * (g.dim() - 1)), 0.0)
            # The credit keys always, then whatever else the step recorded (sparse routing).
            keys = CREDIT_TELEMETRY + tuple(k for k in state.telemetry if k not in CREDIT_TELEMETRY)
            for key in keys:
                value = state.telemetry[key].detach()
                window[key] = window[key] + value if key in window else value.clone()
            window_steps += 1
            opt.step()
            if guarded:
                removed = guard.step(departure, opt, opt.param_groups[0]["lr"], alive)
                key = "guard_removed_by_query"
                value = removed[:, None].expand(E, batch.queries.shape[1])
                window[key] = window[key] + value if key in window else value.clone()
    finally:
        batches.close()
        for f in files:
            f.close()

    if device == "cpu" and torch.cuda.is_initialized():
        raise RuntimeError("a CPU run initialised CUDA; GPU work must go through mlq")
    for e, seed in enumerate(seeds):
        if isinstance(results[e], dict):
            torch.save({"probe_attn": probes[e], "probe_relevant": probe_one.relevant, "task": probe_one.task},
                       out_dirs[seed] / "probes.pt")
    return results


def parse_bool(text: str) -> bool:
    if text.lower() in ("1", "true", "yes"):
        return True
    if text.lower() in ("0", "false", "no"):
        return False
    raise argparse.ArgumentTypeError(f"not a boolean: {text!r}")


def add_dataclass_args(p: argparse.ArgumentParser, cls) -> None:
    for f in dataclasses.fields(cls):
        kind = parse_bool if isinstance(f.default, bool) else type(f.default)
        p.add_argument("--" + f.name.replace("_", "-"), type=kind, default=f.default)


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--rule", default="vanilla", choices=sorted(PRESETS) + sorted(SPARSE_PRESETS))
    p.add_argument("--beta", type=float, default=None, help="override the posterior rule's (or sparse router's) beta")
    p.add_argument("--marg-weight", type=float, default=None)
    p.add_argument("--credit", default=None, choices=sorted(PRESETS),
                   help="a sparse arm's credit rule inside its read set (vanilla or a posterior rule)")
    p.add_argument("--credit-beta", type=float, default=None, help="override --credit's beta")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu", help="cuda only inside an mlq job")
    for cls in (TaskConfig, ModelConfig, TrainConfig):
        add_dataclass_args(p, cls)
    return p


def spec_from_args(
    rule: str, beta: float | None, marg_weight: float | None,
    credit: str | None = None, credit_beta: float | None = None,
) -> CreditSpec:
    if rule in SPARSE_PRESETS:
        # A sparse arm's beta belongs to its router (sparse_from_args); its
        # credit rule inside the read set is ``credit``, the exact gradient
        # unless given, with its own beta.
        if marg_weight is not None:
            raise ValueError("sparse rules take no marg_weight")
        spec = PRESETS[credit or "vanilla"]
        return spec if credit_beta is None else dataclasses.replace(spec, beta=credit_beta)
    if credit is not None or credit_beta is not None:
        raise ValueError("credit and credit_beta are for sparse rules; a dense rule is its own credit rule")
    spec = PRESETS[rule]
    if beta is not None:
        spec = dataclasses.replace(spec, beta=beta)
    if marg_weight is not None:
        spec = dataclasses.replace(spec, marg_weight=marg_weight)
    return spec


def sparse_from_args(rule: str, beta: float | None) -> SparseSpec | None:
    if rule not in SPARSE_PRESETS:
        return None
    sparse = SPARSE_PRESETS[rule]
    return sparse if beta is None else dataclasses.replace(sparse, beta=beta)


def pick(cls, args: argparse.Namespace):
    return cls(**{f.name: getattr(args, f.name) for f in dataclasses.fields(cls)})


def hide_gpu() -> None:
    """The sim runs on CPU. AdamW probes CUDA when it is visible, which opens a
    context on the shared GPU outside the queue, so hide it before any CUDA call."""
    os.environ["CUDA_VISIBLE_DEVICES"] = ""


def main() -> None:
    args = build_arg_parser().parse_args()
    if args.device == "cpu":
        hide_gpu()
    spec = spec_from_args(args.rule, args.beta, args.marg_weight, args.credit, args.credit_beta)
    sparse = sparse_from_args(args.rule, args.beta)
    final = run(
        pick(TaskConfig, args), pick(ModelConfig, args), pick(TrainConfig, args), spec, args.out, args.rule, sparse,
        args.device,
    )
    print(json.dumps({k: final[k] for k in ("step", "total_excess")}))


if __name__ == "__main__":
    main()
