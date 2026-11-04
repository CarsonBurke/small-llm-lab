# Agent Instructions

`CLAUDE.md` is the canonical description of this repository's objective, model
lineage, post-training methods, data rules and research workflow. Read it first;
it applies to every agent. The historical Parameter Golf targets (16 MB,
10 minutes, BPB SOTA) and their fixed-step ablation rules no longer govern work
here. `NOTES.md` keeps them as lineage.

Do not create git worktrees or long-lived experiment branches. New work is a
family or a variant on `main`, as `docs/families.md` describes.

## Run Queue

- Submit every model workload through `mlq`; never launch one directly, even when the GPU appears idle.
- This includes training, ablations, evaluations, smoke runs, benchmarks, and sweeps.
- User-directed work in this repository gets priority: use `--priority 1` unless the user specifies another value. This advances queued work without preempting a running job.
- Queueing a job starts the requested workload and therefore still requires any permission that a direct run would require.
- Read-only analysis, formatting, static checks, and unit tests that do not execute GPU/model workloads may run directly.
- Standard form: `.venv/bin/python scripts/snapshot_submit.py --name <job_name> --priority 1 -- <command> [args...]`. It requests `--max-parallel-runs 1`, because experiments share one RTX 5090, and runs from a read-only copy of the source.

## Key Files

- `families/catalog.py`: every model family, its stages and its checkpoints
- `pretraining/train.py`: pretraining entry point, `--family <key>`
- `scripts/snapshot_submit.py`: queue a job from a source snapshot
- `train_gpt.py`: upstream baseline; do not modify it, fork it for experiments
- `NOTES.md`: working notes, reference numbers, and negative results

## Conventions

- Operational entry points go in `scripts/`
- Pretraining families go in `pretraining/<key>/` with a `FAMILY.md`
- Pretraining metrics go in `ablation_results/<run_name>/metrics.jsonl`; summaries in `ablation_results/<run_name>/result.json`
- `parameter-golf` TensorBoard (port 6101) is **pretraining only**, reading `tb_logs/<run_name>/`
- Post-training runs go in `postraining/runs/<run_name>/`, except MiniCPM5 runs, which go in `postraining/minicpm5_runs/<run_name>/`; each includes metrics, summaries, checkpoints, and `tensorboard/` events
- `parameter-golf-postraining` TensorBoard (port 6106) is **post-training only**, reading `postraining/runs/`; never link post-training events into `tb_logs/`
- `parameter-golf-minicpm5` TensorBoard (port 6110) is **MiniCPM5 only**, starts on demand, and reads `postraining/minicpm5_runs/`
- Before submitting a post-training job, choose its canonical output directory; MiniCPM trainer, observer wrapper, and resume preflight reject destinations outside `postraining/minicpm5_runs/`
- Historical post-training runs outside that tree may remain linked under `postraining/runs/` for viewing; do not move files being written by an active job
