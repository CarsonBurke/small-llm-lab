# `fresh_lejepa`: Fresh LeJEPA token architectures

This directory holds the historical Fresh LeJEPA pretraining lineage and its
checkpoint/hyperparameter contracts. Its trainers predate `pretraining/engine`
and remain frozen.

- `fresh_lejepa` (`historical`): token-level JEPA architectures and their
  paired readout heads in `energy_readout/`.
- Trainers: `pretraining/fresh_lejepa/fresh_lejepa_train.py` (and sibling
  frozen variants in this directory).
- Identification: `families.resolve_checkpoint` claims legacy architecture
  strings starting with `fresh_lejepa` or `energy_readout_lejepa`.
- Cross-package coupling: several modules in `postraining/` still import
  `FreshHyperparameters` and model loaders from here, and `postraining/model_io.py`
  dynamically loads four `energy_readout` modules by string.

Do not start new runs from this family. See `docs/archive/notes_2026_04_to_09.md`
and `pretraining/README.md` for historical results.
