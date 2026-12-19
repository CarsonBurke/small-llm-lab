# `kda` and `nano`: the mini nanoGPT lineage

This directory holds the token backbones. Its trainers predate the shared engine
and stay runnable as standalone files. They are frozen records of the
experiments that produced them, so they are not migrated to `pretraining/engine`.
Copy one to change it, or start a new family on the engine.

- `kda` (active): GPT-2 padded vocabulary with Kimi Delta Attention mixers. The
  historical base checkpoint path is
  `logs/nanogpt_gpt2_kda8_kkkdkkkd_triton_mbs32_optimized_2k_final_model.pt`
  (deleted locally in the 2026-11-29 disk cleanup; see
  `archive/cleanup_logs/disk_cleanup_20261129.log`), with architecture string
  `nanogpt_mini_gpt2vocab_kda_kkkdkkkd_mixers_v3`. `CLAUDE.md` records the
  current post-training base (`kda8_sft_omi2_drills_e1/sft_final_model.pt`).
- `nano` (historical): dense and tied-dot backbones. Post-training reads these
  through `postraining.vapo.model.nano`.

A checkpoint written here has no family header. `families.resolve_checkpoint`
identifies it by the catalog's architecture rules, so a `nanogpt_mini` string
containing `_kda_` is `kda` rather than `nano`. The post-training adapters are in
`postraining/vapo/model/`.

The other files here are experiments on the same backbone. `pretraining/README.md`
and `NOTES.md` record each one. Their presence is not evidence that they help.
