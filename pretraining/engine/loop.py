"""The training loop and speedrun protocol every family is compared under.

Outputs: ``ablation_results/<name>/{manifest.json,metrics.jsonl,source/,
final_model.pt,result.json}`` and TensorBoard events in ``tb_logs/<name>``.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import shutil
import time
from pathlib import Path

import torch

from pretraining.engine.family import PretrainFamily
from pretraining.engine.host import prioritize_step_threads
from pretraining.engine.optim import OptimizerConfig, build_optimizers, set_schedule
from pretraining.engine.telemetry import MetricLog, component_grad_norms, git_revision, gpu_neighbors

LN2 = math.log(2)
REPO = Path(__file__).resolve().parents[2]
# Summed into every run's copied source, with the family's package.
ENGINE_SOURCE = (REPO / "pretraining" / "engine", REPO / "families")


def add_protocol_arguments(p: argparse.ArgumentParser) -> None:
    p.add_argument("--name", required=True)
    p.add_argument("--steps", type=int, default=1000)
    p.add_argument("--schedule-steps", type=int, default=2000)
    p.add_argument(
        "--time-budget",
        type=float,
        default=None,
        help="train seconds (eval excluded): replaces --steps, and the schedule follows elapsed/budget",
    )
    p.add_argument(
        "--step-budget",
        type=int,
        default=None,
        help="train exactly this many steps, on the schedule a time budget would follow. A time budget also "
        "measures whatever else the machine runs, so derive this from the step's cost on a quiet machine",
    )
    p.add_argument("--warmup-fraction", type=float, default=0.01, help="linear LR warmup, as a fraction of the schedule")
    p.add_argument("--seq-len", type=int, default=None, help="atoms per row")
    p.add_argument("--rows-per-step", type=int, default=None)
    p.add_argument("--microbatch", type=int, default=None)
    p.add_argument("--eval-microbatch", type=int, default=None)
    p.add_argument("--val-every", type=int, default=100)
    p.add_argument("--diag-every", type=int, default=500)
    p.add_argument("--log-every", type=int, default=10)
    p.add_argument("--seed", type=int, default=1337)
    p.add_argument("--embed-lr", type=float, default=0.7)
    p.add_argument("--head-lr", type=float, default=0.004)
    p.add_argument("--scalar-lr", type=float, default=0.015)
    p.add_argument("--conv-lr", type=float, default=0.004)
    p.add_argument("--muon-lr", type=float, default=0.025)
    p.add_argument("--adam-wd", type=float, default=0.001)
    p.add_argument("--muon-wd", type=float, default=0.05)
    p.add_argument("--cull", action="append", default=[], help="STEP:MAX_VAL_BPB; stop when exceeded")
    p.add_argument(
        "--target-bpb",
        type=float,
        default=None,
        help="speedrun score: stop at the first val bpb at or below this and log the train seconds to reach it",
    )
    p.add_argument("--target-margin", type=float, default=0.03, help="validate densely once val is within this of the target")
    p.add_argument("--target-val-every", type=int, default=20)
    p.add_argument("--time-components", action="store_true")
    p.add_argument("--results-root", type=Path, default=REPO, help="parent of ablation_results/ and tb_logs/")


def finalize_protocol_arguments(args: argparse.Namespace) -> None:
    args.eval_microbatch = args.eval_microbatch or args.microbatch
    if args.rows_per_step % args.microbatch:
        raise SystemExit("rows-per-step must be a multiple of microbatch")
    if args.step_budget is not None:
        if args.time_budget is not None:
            raise SystemExit("--time-budget and --step-budget are alternatives")
        args.steps = args.step_budget
    if not 0 < args.steps <= args.schedule_steps:
        raise SystemExit("need 0 < steps <= schedule-steps")
    args.cull = [tuple(float(v) for v in c.split(":")) for c in args.cull]
    if args.target_bpb is not None and (args.val_every % args.log_every or args.target_val_every % args.log_every):
        # Validation then lands on a synchronized log step, so its train
        # seconds are exact rather than the previous window's.
        raise SystemExit("--target-bpb needs val cadences that are multiples of --log-every")


def source_identity() -> dict:
    """Where this code came from: the content-addressed snapshot the queue
    ran, or, for a run from a checkout, its git revision."""
    snapshot = REPO / "SNAPSHOT.json"
    if snapshot.exists():
        return {"snapshot": json.loads(snapshot.read_text())}
    return {"git_revision": git_revision()}


def copy_source(run_dir: Path, family_module: str) -> None:
    family_dir = Path(__import__(family_module, fromlist=["__file__"]).__file__).parent
    for src in (family_dir, *ENGINE_SOURCE):
        shutil.copytree(src, run_dir / "source" / src.name, ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copy2(REPO / "pretraining" / "train.py", run_dir / "source" / "train.py")


def run(family: PretrainFamily, args: argparse.Namespace) -> dict:
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    run_dir = args.results_root / "ablation_results" / args.name
    if run_dir.exists():
        raise SystemExit(f"{run_dir} exists; run names are immutable")
    run_dir.mkdir(parents=True)
    copy_source(run_dir, type(family).__module__)

    config = family.config(args)
    model = family.build(config).cuda()
    family.initialize(model, args.seed)
    panels = family.prepare_eval(model, args)
    partition = family.partition(model, args)
    optimizer_config = OptimizerConfig(
        **{field.name: getattr(args, field.name) for field in dataclasses.fields(OptimizerConfig)}
    )
    optimizers = build_optimizers(model, partition.lookup, partition.head, optimizer_config, partition.lr_scale)
    compiled = family.compile(model)
    plan = family.data(args)
    header = {
        "key": family.key,
        "version": family.version,
        "variant": getattr(args, "variant", None),
        "config": dataclasses.asdict(config),
    }
    manifest = {
        "name": args.name,
        "family": header,
        "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "parameters": family.parameter_report(model),
        "train_flops_per_atom": family.flops_per_atom(model, config),
        "validation": plan.validation,
        "data": plan.identity,
        "source": source_identity(),
        "torch": torch.__version__,
    }
    (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest["parameters"]), json.dumps(manifest["train_flops_per_atom"]), flush=True)
    log = MetricLog(run_dir, args.results_root / "tb_logs" / args.name)

    def run_eval(step: int, diagnostics: bool, final: bool = False, kind: str = "val") -> float:
        compiled.eval()
        t0 = time.perf_counter()
        result = family.evaluate(compiled, model, panels, args, diagnostics, final)
        result["eval_seconds"] = time.perf_counter() - t0
        result.update(gpu_neighbors())
        compiled.train()
        log.write(kind, step, result)
        print(f"step {step} {kind}_bpb {result['bpb']:.4f}", flush=True)
        return result["bpb"]

    accum = args.rows_per_step // args.microbatch
    train_nll = torch.zeros((), device="cuda")
    train_aux = torch.zeros((), device="cuda")
    step_stats: dict = {}
    train_bytes = torch.zeros((), device="cuda")
    train_atoms = 0
    step_time = train_seconds = 0.0
    window_steps = 0
    untimed_steps = charged_steps = 0
    val_bpb = run_eval(0, diagnostics=False)
    previous_val = (0, 0.0, val_bpb)
    target = args.target_bpb
    if target is not None and val_bpb <= target:
        raise SystemExit(f"target {target} is at or above the initial val bpb {val_bpb:.4f}")
    target_record: dict = {}
    budget = args.time_budget
    step = 0
    # A family with dynamic shapes counts the graphs it has compiled. A step that
    # compiled one (and the first, which compiles everything) still trains, so
    # compilation is off the clock but the step is not: it costs the mean timed
    # step of its window, and dynamic shapes buy no free training.
    graphs = getattr(model, "graphs_compiled", lambda: 0)
    known_graphs = graphs()
    while True:
        t0 = time.perf_counter()
        if budget is None and args.step_budget is None:
            eta = set_schedule(optimizers, step, args.schedule_steps, args.warmup_fraction)
        else:
            # The --schedule-steps schedule indexed by the elapsed fraction of
            # the budget, so every budgeted run ends fully annealed.
            elapsed = step / args.step_budget if budget is None else (train_seconds + step_time) / budget
            virtual = min(int(elapsed * args.schedule_steps), args.schedule_steps - 1)
            eta = set_schedule(optimizers, virtual, args.schedule_steps, args.warmup_fraction)
        inputs, targets = plan.stream.next_batch()
        # A window logs the stats of its last step, and they cost eager ops. A
        # budgeted run's final partial window has none; its validation does.
        model.collect_stats = (step + 1) % args.log_every == 0
        arranged_inputs, arranged_targets, call_args = family.arrange_step(model, inputs, targets, args.microbatch)
        for micro in range(accum):
            rows = slice(micro * args.microbatch, (micro + 1) * args.microbatch)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                nll, aux = compiled(arranged_inputs[rows], arranged_targets[rows], **call_args[micro])
            # Summed CE, as in the reference trainer.
            loss = nll.sum()
            if aux is not None:
                loss = loss + model.aux_scale * aux.sum()
                train_aux += aux.detach().sum()
            loss.backward()
            train_nll += nll.detach().sum()
            for key, value in getattr(model, "last_stats", {}).items():
                step_stats[key] = step_stats.get(key, 0) + value / accum
        train_bytes += plan.byte_lut[targets].sum() if plan.byte_lut is not None else targets.numel()
        train_atoms += targets.numel()
        done = step + 1
        if done % 50 == 0:
            log.write("grad", done, component_grad_norms(model))
        for opt in optimizers:
            opt.step()
        model.zero_grad(set_to_none=True)
        # Without a budget, the step count ends the run. With one, the
        # unsynchronized wall time (it lags the GPU by at most the queued
        # work) triggers the stop, and the synchronized final window counts.
        if done == 1 or graphs() != known_graphs:
            # Compiling every part: the step trains, but is not timed.
            torch.cuda.synchronize()
            known_graphs = graphs()
            untimed_steps += 1
            charged_steps += 1
            log.write("compile", done, {"first_step_seconds" if done == 1 else "step_seconds": time.perf_counter() - t0})
            if done == 1:
                log.write("host", done, prioritize_step_threads())
            t0 = time.perf_counter()
        else:
            window_steps += 1
        last = done == args.steps if budget is None else train_seconds + step_time + time.perf_counter() - t0 >= budget
        near = target is not None and val_bpb <= target + args.target_margin
        val_due = done % (args.target_val_every if near else args.val_every) == 0 or last
        log_step = (done % args.log_every == 0 or last) and window_steps > 0
        if log_step:
            torch.cuda.synchronize()
        step_time += time.perf_counter() - t0
        if log_step:
            step_ms = 1000 * step_time / window_steps
            step_time += charged_steps * step_time / window_steps
            charged_steps = 0
            nats = train_nll.item()
            aux_report = getattr(model, "aux_report", None)
            log.write(
                "train",
                done,
                {
                    "loss": nats / train_atoms,
                    "bpb": nats / LN2 / train_bytes.item(),
                    "lr_scale": eta,
                    "step_ms": step_ms,
                    "steps_per_second": 1000 / step_ms,
                    "train_seconds": (train_seconds := train_seconds + step_time),
                    "untimed_steps": untimed_steps,
                    "peak_mem_gib": torch.cuda.max_memory_allocated() / 2**30,
                    **({aux_report: train_aux.item() / LN2 / train_bytes.item()} if aux_report else {}),
                    # Stats of the last step in the window.
                    **{k: float(v) for k, v in step_stats.items()},
                },
            )
            train_nll.zero_(), train_bytes.zero_(), train_aux.zero_()
            train_atoms, step_time, window_steps = 0, 0.0, 0
        if step == 20 and args.time_components:
            log.write("timing", step, family.component_timing(model, inputs[: args.microbatch], targets[: args.microbatch]))
        step_stats = {}
        step = done
        if val_due:
            # In a target run the diagnostics run once, at the end.
            val_bpb = run_eval(done, diagnostics=last or (done % args.diag_every == 0 and target is None), final=last)
            known_graphs = graphs()  # evaluation's own graphs are not this clock's
            if target is not None and val_bpb <= target:
                # Linear in bpb between the bracketing evaluations.
                step0, seconds0, bpb0 = previous_val
                frac = (bpb0 - target) / (bpb0 - val_bpb) if bpb0 > val_bpb else 1.0
                target_record = {
                    "target_bpb": target,
                    "val_bpb": val_bpb,
                    "train_seconds": train_seconds,
                    "interp_seconds": seconds0 + frac * (train_seconds - seconds0),
                    "interp_step": step0 + frac * (done - step0),
                }
                log.write("target", done, target_record)
                print(f"target {target} reached at step {done}, {train_seconds:.1f} train s", flush=True)
                if not last:  # the last val already ran them
                    run_eval(done, diagnostics=True, final=True, kind="diag")
                break
            previous_val = (done, train_seconds, val_bpb)
            if not math.isfinite(val_bpb) or any(done >= s and val_bpb > m for s, m in args.cull):
                log.write("stop", done, {"reason_val_bpb": val_bpb})
                print(f"culled at step {done}: val_bpb {val_bpb:.4f}", flush=True)
                break
        if last:
            break
    torch.save(
        {
            "model": model.state_dict(),
            "family": header,
            "config": header["config"],
            "step": done,
            "manifest": manifest,
        },
        run_dir / "final_model.pt",
    )
    result = {"name": args.name, "family": family.key, "final_step": done, "final_val_bpb": val_bpb}
    if target is not None:
        result["target_reached"] = bool(target_record)
        result |= {f"target_{k}": v for k, v in target_record.items() if k != "target_bpb"}
    (run_dir / "result.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result), flush=True)
    return result


