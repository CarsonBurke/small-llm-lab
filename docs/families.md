# Model families

Parallel lines of research live together on `main` as families and variants. They
do not need branches or worktrees.

```bash
.venv/bin/python -m families                 # list families, status and stages
.venv/bin/python -m pretraining.train --family hnet --help
```

## The three mechanisms

**The catalog** (`families/catalog.py`) has one record per family: its key,
status, docs, atom, stage entry points and legacy architecture prefixes. It
imports nothing heavy. `resolve_checkpoint` identifies a payload by its family
header, or for older checkpoints by the catalog's architecture rules. A
stage the family does not declare raises `UnsupportedStage`, so nothing runs by
assuming a token action space or a particular trunk.

**Pretraining** (`pretraining/engine/`) is one loop with one protocol: clocks,
culling, checkpoints, manifests and telemetry. A family implements the
`PretrainFamily` protocol in `pretraining/engine/family.py`, which covers flags,
config, model, optimizer partition, compile, data, evaluation and reports. Shared
blocks live in `engine/layers.py`, and `engine/optim.py` builds the optimizers.
Checkpoints and manifests carry `{key, version, variant, config}`.

**Post-training** goes through a family adapter in `postraining/vapo/model/`,
which answers the questions the trainers would otherwise read off a concrete
model: its layers, widths, readout, caches and optimizer partition. Byte families
declare no adapter, because post-training's rollout, reward parsing and tokenizer
contract assume one action per token. Byte support needs a real action-unit
design rather than a shim, and until then those checkpoints fail closed.

## Running experiments without worktrees

A queued job can start hours after submission and read modules lazily while the
checkout moves on. `scripts/snapshot_submit.py` handles that:

```bash
.venv/bin/python scripts/snapshot_submit.py --name NAME [mlq options] -- COMMAND...
```

It copies tracked and untracked-not-ignored source to a read-only directory,
`.snapshots/<digest>/`, and links the artifact directories (`postraining/runs`,
`data`, `logs`, `.venv` and others) back to the checkout. The job runs with that
directory as its working directory. The digest covers source only, so identical
code reuses one snapshot and a new checkpoint does not change code identity. The
engine records the snapshot in each run's manifest. `SHA256SUMS` and
`SNAPSHOT.json` travel with the snapshot, and the source is copied again into the
run directory.

Snapshots accumulate, so delete old ones with `chmod -R u+w` and `rm -rf` once no
queued job and no run you still need to re-read depends on them.

## Adding a family

1. Pick a key and a directory: `pretraining/<key>/` with `family.py`, `model.py`
   and `FAMILY.md`. Keys are checkpoint invariants and are never renamed.
2. Implement `PretrainFamily`, reusing `engine/layers.py`.
3. Register a `Family` in `families/catalog.py`. `tests/test_families.py` checks
   that its entries and docs exist.
4. Add CPU contract tests in `pretraining/tests/`, and GPU tests that run through
   `mlq`.
5. Record the variants and what each one reads from its source. Record results,
   including negative ones, in `NOTES.md`.

A variant is a named config in `variants.py` when it reads a source or fixes a
protocol arm, and a flag when it is a continuous knob. Either way the identity
travels in the checkpoint header. Change a family's semantics by bumping its
`version`, so that old checkpoints are not read under the new meaning.

## Why not `cleanrl`'s one-file-per-variant layout

`cleanrl` copies a whole trainer per variant and never retrofits frozen files.
That keeps old experiments readable, and this repository's standalone trainers
under `pretraining/nanogpt_mini/` work that way. For new families it would copy
one protocol many times over, so comparisons would drift apart: a matched clock
is the point of the 600 s protocol, and it should have one implementation. Work
outside the queue also slows a time budget, because a step's host threads wait for
a CPU while the GPU idles. `pretraining/engine/host.py` moves those threads to
real-time priority, and attempts to discount the delay from the timings failed, so
on a busy machine use `--step-budget` as well, with the count derived from the
step's quiet cost. Reproducing old code is the snapshot's job.

## The worktree era

Until 2026-11-04, research ran in per-experiment worktrees. `NOTES.md` under
"Worktree consolidation" maps old paths to where they went.
