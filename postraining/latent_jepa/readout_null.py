"""Does a generic nonlinear code of (a, b) reach the frozen state's holdout reads on the same split? No model; queue through mlq like any ML work."""

import numpy as np
import torch

from .build_step_bank import is_table_holdout
from .primitive_readout import cells, ridge_reads
from .telemetry import host_budget, host_stage


def code(a: np.ndarray, b: np.ndarray, seed: int, tokens: bool) -> np.ndarray:
    r = np.random.default_rng(seed)
    if tokens:
        e = r.normal(size=(19, 32))
        x = np.c_[e[a + 9], e[b + 9]]
    else:
        x = np.c_[a / 9, b / 9]
    for _ in range(2):
        x = np.maximum(x @ r.normal(size=(x.shape[1], 128)) / np.sqrt(x.shape[1]) + r.normal(size=128) * .5, 0)
    return x


def main():
    table = cells()
    host = {"budget": host_budget()}
    with host_stage(host, "controls"):
        for tokens in (False, True):
            for o in "+-*":
                rows = [c for c in table if c[1] == o]
                a, b = (np.array([c[i] for c in rows]) for i in (2, 3))
                fit = torch.tensor([not is_table_holdout(c[0]) for c in rows])
                reads = []
                for seed in range(20):
                    x, rng = torch.as_tensor(code(a, b, seed, tokens)), np.random.default_rng(seed)
                    y = torch.tensor([[float(c[2]), float(c[4])] for c in rows])
                    reads.append([read[k] for read in ridge_reads(x, y, fit, rng) for k in ("r2", "rounded")])
                r = np.array(reads)
                print("tokens" if tokens else "numeric", o, "a r2 %.3f rd %.3f | result r2 %.3f rd %.3f" % tuple(r.mean(0)), flush=True)
    print(host)


if __name__ == "__main__":
    main()
