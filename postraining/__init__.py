"""VAPO post-training for the fresh LeJEPA language model."""

import os

# Variable-shape rollout batches fragment the caching allocator: job 143 died
# with 12 GiB reserved-but-unallocated.  Expandable segments let reserved
# blocks grow instead of stranding, and the allocator reads this at first
# CUDA allocation, so the package import is early enough for every
# `python3 -m postraining.*` entry point.  setdefault keeps an explicit
# environment override in charge.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

# GPU jobs do no heavy host math, yet on this workstation numpy alone starts one
# BLAS thread per logical core at import and torch adds more; job 16117 reached
# 96 threads and 1511% CPU on the shared desktop. The pools read these when their
# libraries load, so this too must precede numpy. setdefault keeps an explicit
# environment override in charge.
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_name, "2")
del _name
