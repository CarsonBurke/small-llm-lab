# `hbyte`: hierarchical byte models around KDA8

BLT-style byte models: a local encoder groups bytes into patches, the KDA8 trunk
runs over patches, and a local decoder predicts bytes. The matched GPT-2 control
(`--atom gpt2`) shares the trunk, data pipeline and clock, which is what makes
the comparison meaningful.

```bash
.venv/bin/python scripts/snapshot_submit.py --name hbyte_space6 -- \
  .venv/bin/python -m pretraining.train --family hbyte --name hbyte_space6 \
  --patcher space --target-patch 6 --time-budget 600
```

Options are flags rather than named variants: `--patcher {static,space,entropy,
learned}`, `--decoder {attention,nextlat}`, the prefix-memory flags and the mixer
layouts. `pretraining/hbyte/family.py` holds the flags, evaluation and
counterfactuals, and `pretraining/hbyte/model.py` the model.

## Measured (600 s protocol, FineWeb validation BPB)

Noise between repeats is about 0.004; treat a difference of 0.01 or more as
signal.

| Arm | Val BPB |
| --- | --- |
| GPT-2 token control | 1.4179 (395 s to 1.45) |
| space6 + prefix18 | 1.4358 |
| learned p6 + prefix18 | 1.4877 |
| space6 | 1.4994 |
| learned p6, fixed budget | 1.5365 |
| learned p6, rate loss | 1.5572 |
| static 4 | 1.5762 to 1.5802 |

The fastest arm to 1.45 took 378 s, with window 1024 and one decoder layer.

## Lessons other byte families should inherit

- A KDA-only byte decoder costs about 0.08 BPB. Keep attention near the bytes.
- A ratio loss has no gradient at exactly the target rate, so it steers less
  than its weight suggests.
- A shared microbatch budget leaks information across rows, so budgets are per
  row and causal.
- The attention window's range matters.

`NOTES.md` under "Hierarchical byte models" has the runs behind these.
