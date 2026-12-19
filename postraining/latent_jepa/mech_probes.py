"""Linear and reduced-rank probes of the exact intermediates on captured states
(docs/latent_jepa/latent_jepa_thought_mechanism_plan_20261029.md §5.2). CPU only, on
``mech_capture`` arrays. No model runs here.

For every checkpoint, focus module, target variable (``TARGETS``), split
(``SPLITS``), and feature cell, a multinomial logistic probe is fit. A feature
cell is a (column, layer) residual of the capture, or a thought latent z_s.
Every probe is reported with:

- its held-out accuracy, a bootstrap 95% CI over test prompts, and the train
  and test N;
- the majority-class baseline;
- the control task (Hewitt & Liang): labels reassigned by a fixed random map of
  a nuisance key (template x first-digit bucket), with the label marginal kept.
  Selectivity = accuracy - control accuracy;
- the shuffled-label null (the train labels permuted);
- the rank-r curve: the probe refit on the inputs projected onto the top-r left
  singular vectors of its own weights. It uses the same train and test rows;
- the surface baseline: the same probe on a bag of question tokens (digits,
  words, symbols). A variable this baseline reads is input-explicit.

The probes are batched over cells. Each cell's problem is independent and
convex, so one L-BFGS over their sum reaches each optimum. Convergence is
checked per cell (the gradient norm) and recorded. The L2 strength is chosen
per cell on an inner 20% split of the train rows.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from fractions import Fraction
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from . import mech_variables as MV
from .mech_variables import Unparsed

SCHEMA = "latent_jepa_mech_probes/v1"
L2_GRID = (1e-3, 1e-2, 1e-1)
RANKS = (1, 2, 4, 8)
BOOTSTRAP = 1000
TEST_FRACTION = 0.3
EXPLICIT = "input_explicit"
COMPUTED = "computed"


def _mod10(x) -> int:
    v = Fraction(x)
    return int(v.numerator % 10) if v.denominator == 1 else -1  # -1: not an integer (dropped)


def _sign(x) -> int:
    v = Fraction(x)
    return (v > 0) - (v < 0) + 1


EXPONENT_OFFSET = 16  # rounding exponents (10^-places .. 10^4) as non-negative class ids


def targets(p: MV.Problem) -> dict[str, int | None]:
    """The probed variables of a problem, as class ids (None: undefined here)."""
    v = p.variables
    m = p.module
    if m == "numbers__place_value":
        return {"place": v["place"], "length": v["length"], "left_index": v["left_index"], "digit": v["digit"]}
    if m == "numbers__round_number":
        return {"exponent": v["exponent"] + EXPONENT_OFFSET, "round_up": int(v["round_up"]), "deciding_digit": v["deciding_digit"],
                "sign": v["sign"] + 1}
    if m == "numbers__div_remainder":
        return {"remainder_mod10": v["remainder"] % 10, "quotient_mod10": v["quotient"] % 10,
                "divisor_mod10": v["divisor"] % 10}
    if m == "numbers__gcd":
        return {"gcd_mod10": v["gcd"] % 10, "smaller_divides": int(v["smaller_divides"])}
    if m == "comparison__sort":
        return {"descending": int(v["descending"]), "n": v["n"], "first_index": v["order"][0],
                "rank_of_first_listed": v["ranks"][0]}
    if m == "comparison__kth_biggest":
        return {"k": v["k"], "biggest": int(v["biggest"]), "answer_index": v["answer_index"],
                "extreme_index": v["order"][0]}
    if m == "comparison__closest":
        return {"answer_index": v["answer_index"], "n_below_target": sum(v["below_target"])}
    if m == "comparison__pair":
        which = v["relation"].startswith("which")
        return {"relation": ["which_smaller", "which_bigger", ">", "<", ">=", "<=", "==", "!="].index(v["relation"]),
                "cmp": v["cmp"] + 1, "answer_code": int(v["answer_first"]) if which else 2 + (p.answer == "True")}
    if m == "arithmetic__div":
        return {"negative": int(v["negative"]), "divisible": int(v["divisible"]), "reducible": int(v["gcd"] > 1)}
    if m == "arithmetic__add_or_sub":
        c = v["carries"]
        return {"negative": int(v["negative"]), "effective_add": int(v["effective_add"]),
                "bigger_is_a": int(v["bigger_operand"] == "a"), "carry0": c[0], "carry1": c[1], "carry2": c[2],
                "result_digit0": v["result_digits"][0]}
    if m == "arithmetic__add_sub_multiple":
        pre, sub, read = v["prefix_subtotals"], v["subexpression_values"], v["reading_subtotals"]
        return {"value_mod10": v["value"] % 10, "value_sign": _sign(v["value"]),
                "prefix1_mod10": pre[1] % 10 if len(pre) > 2 else None,
                "tree0_mod10": sub[0] % 10 if len(sub) > 1 else None,
                "reading1_mod10": read[1] % 10 if len(read) > 2 else None}
    if m == "algebra__linear_1d":
        return {"solution_mod10": _mod10(v["solution"]), "solution_sign": _sign(v["solution"]),
                "coefficient_mod10": _mod10(v["coefficient"]), "constant_mod10": _mod10(v["constant"])}
    if m == "algebra__linear_2d":
        return {"solution_mod10": _mod10(v["solution"]), "other_mod10": _mod10(v["other_solution"]),
                "determinant_mod10": _mod10(v["determinant"])}
    raise Unparsed(m)


# Variables literally stated in the question (decodability alone is uninformative).
EXPLICIT_TARGETS = {"place", "length", "exponent", "sign", "divisor_mod10", "descending", "n", "k", "biggest",
                    "relation", "effective_add"}


def _to_float(x: str) -> float:
    if "/" in x:
        a, b = x.split("/")
        return float(a) / float(b)
    return float(x)


def _hash_unit(key: str) -> float:
    return int(hashlib.sha256(key.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF


def split_masks(problems: list[MV.Problem], questions: list[str]) -> dict[str, np.ndarray]:
    """Test masks: ``iid`` (hashed question), ``template`` (hashed template:
    whole phrasings held out), ``range`` (the top 30% of ``range_key``)."""
    iid = np.array([_hash_unit("iid:" + q) < TEST_FRACTION for q in questions])
    template = np.array([_hash_unit("template:" + p.template) < TEST_FRACTION for p in problems])
    keys = np.array([range_key(p, q) for p, q in zip(problems, questions)])
    cut = np.quantile(keys, 1 - TEST_FRACTION)
    rng = keys > cut if (keys > cut).any() else keys >= cut
    return {"iid": iid, "template": template, "range": rng}


def range_key(p: MV.Problem, question: str) -> float:
    v, m = p.variables, p.module
    if m == "numbers__place_value":
        return v["length"]
    if m in ("comparison__sort", "comparison__kth_biggest", "comparison__closest"):
        return v["n"]
    if m == "arithmetic__add_sub_multiple":
        return v["terms"]
    return max((abs(_to_float(x)) for x in MV.operands(question)), default=0.0)


def nuisance_keys(problems: list[MV.Problem], questions: list[str]) -> list[str]:
    """The control task's key: template x the first operand's leading digit."""
    out = []
    for p, q in zip(problems, questions):
        ops = MV.operands(q)
        lead = re.sub(r"[^0-9]", "", ops[0])[:1] if ops else ""
        out.append(f"{p.template}|{lead}")
    return out


def control_labels(y: np.ndarray, keys: list[str], seed: int) -> np.ndarray:
    """Each nuisance key mapped to a class drawn from y's marginal (fixed map)."""
    rng = np.random.default_rng(seed)
    classes, counts = np.unique(y, return_counts=True)
    mapping = {k: rng.choice(classes, p=counts / counts.sum()) for k in sorted(set(keys))}
    return np.array([mapping[k] for k in keys])


def surface_features(questions: list[str]) -> np.ndarray:
    """Bag of question tokens: single digits, words, and other symbols."""
    tokens = [re.findall(r"\d|[A-Za-z]+|\S", q) for q in questions]
    vocab = sorted({t for ts in tokens for t in ts})
    index = {t: i for i, t in enumerate(vocab)}
    out = np.zeros((len(questions), len(vocab)), dtype=np.float32)
    for i, ts in enumerate(tokens):
        for t in ts:
            out[i, index[t]] += 1
    return out


def fit_logistic(x: torch.Tensor, y: torch.Tensor, classes: int, l2: torch.Tensor, iters: int = 200):
    """Independent multinomial logistic probes, batched: x (P, N, D)
    standardized, y (N,) shared, l2 (P,). Returns weights (P, D + 1, C) and
    the final per-probe gradient norm."""
    p, n, d = x.shape
    xb = torch.cat([x, torch.ones(p, n, 1)], -1)
    w = torch.zeros(p, d + 1, classes, requires_grad=True)
    reg = torch.ones(d + 1)
    reg[-1] = 0  # no penalty on the bias
    opt = torch.optim.LBFGS([w], lr=1, max_iter=iters, history_size=20, tolerance_grad=1e-7,
                            tolerance_change=1e-10, line_search_fn="strong_wolfe")

    def objective():
        opt.zero_grad()
        logits = xb @ w
        ce = F.cross_entropy(logits.reshape(-1, classes), y.repeat(p), reduction="none").view(p, n).mean(1)
        loss = (ce + 0.5 * l2 * (w.square() * reg[None, :, None]).sum((1, 2))).sum()
        loss.backward()
        return loss

    opt.step(objective)
    objective()
    return w.detach(), w.grad.flatten(1).norm(dim=1)


def standardize(train: torch.Tensor, *others: torch.Tensor):
    mu, sd = train.mean(1, keepdim=True), train.std(1, keepdim=True).clamp(min=1e-6)
    return [(t - mu) / sd for t in (train, *others)]


def predict(w: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    return (torch.cat([x, torch.ones(*x.shape[:2], 1)], -1) @ w).argmax(-1)


def probe_cells(x: torch.Tensor, y: np.ndarray, train: np.ndarray, test: np.ndarray, classes: int,
                rng: np.random.Generator, ranks=RANKS) -> dict[str, np.ndarray]:
    """Fit every cell of x (P, N, D) on ``train`` rows, scored on ``test``.
    Returns per-cell arrays (accuracy, lo, hi, l2, gradient norm, rank-r accuracy)."""
    yt = torch.as_tensor(y, dtype=torch.long)
    tr, te = np.flatnonzero(train), np.flatnonzero(test)
    # Inner split for the L2 strength.
    inner = rng.permutation(tr)
    cut = max(1, int(0.2 * len(inner)))
    fit_rows, val_rows = inner[cut:], inner[:cut]
    xf, xv = standardize(x[:, fit_rows], x[:, val_rows])
    best = np.full(x.shape[0], -1.0)
    chosen = np.zeros(x.shape[0])
    for l2 in L2_GRID:
        w, _ = fit_logistic(xf, yt[fit_rows], classes, torch.full((x.shape[0],), l2))
        acc = (predict(w, xv) == yt[val_rows]).float().mean(1).numpy()
        better = acc > best
        best[better], chosen[better] = acc[better], l2
    xtr, xte = standardize(x[:, tr], x[:, te])
    l2 = torch.as_tensor(chosen, dtype=torch.float32)
    w, gnorm = fit_logistic(xtr, yt[tr], classes, l2)
    correct = (predict(w, xte) == yt[te]).float().numpy()  # (P, Nte)
    boots = rng.integers(0, len(te), (BOOTSTRAP, len(te)))
    dist = correct[:, boots].mean(2)
    out = {"accuracy": correct.mean(1), "lo": np.percentile(dist, 2.5, 1), "hi": np.percentile(dist, 97.5, 1),
           "l2": chosen, "grad_norm": gnorm.numpy()}
    # Reduced rank: inputs projected onto the top-r left singular vectors of the probe's weights.
    wd = w[:, :-1]
    u, _, _ = torch.linalg.svd(wd - wd.mean(-1, keepdim=True), full_matrices=False)
    for r in ranks:
        if r > u.shape[-1]:
            out[f"rank{r}"] = np.full(x.shape[0], np.nan)
            continue
        basis = u[:, :, :r]
        ptr, pte = xtr @ basis, xte @ basis
        wr, _ = fit_logistic(ptr, yt[tr], classes, l2)
        out[f"rank{r}"] = (predict(wr, pte) == yt[te]).float().mean(1).numpy()
    return out


def feature_cells(store: Path, rows: np.ndarray, columns: list[str], layers: list[str]):
    """(names, (P, N, D) float32) of every (column, layer) residual cell and
    every thought latent z_s of the captured rows."""
    resid = np.load(store / "resid.npy", mmap_mode="r")[rows].astype(np.float32)  # (N, Q, L, D)
    thoughts = np.load(store / "thoughts.npy", mmap_mode="r")[rows].astype(np.float32)  # (N, S, k)
    names, cells = [], []
    for qi, c in enumerate(columns):
        for li, layer in enumerate(layers):
            names.append((c, layer))
            cells.append(resid[:, qi, li])
    big = torch.as_tensor(np.stack(cells))
    znames = [(f"slot{s}", "z") for s in range(thoughts.shape[1])]
    z = torch.as_tensor(np.ascontiguousarray(thoughts.transpose(1, 0, 2)))
    return names, big, znames, z


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--capture", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--labels", nargs="*", help="checkpoint labels (default: all in the capture)")
    ap.add_argument("--modules", nargs="*", default=list(MV.FOCUS_MODULES))
    ap.add_argument("--min-class", type=int, default=5, help="classes with fewer train rows are dropped")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=16)
    args = ap.parse_args(argv)
    torch.set_num_threads(args.threads)
    args.out_dir.mkdir(parents=True, exist_ok=False)
    manifest = json.loads((args.capture / "manifest.json").read_text())
    prompts = pd.read_parquet(args.capture / "prompts.parquet")
    labels = args.labels or list(manifest["checkpoints"])
    columns, layers = manifest["columns"], manifest["layers"]
    records = []
    for module in args.modules:
        rows = np.flatnonzero(prompts.module.to_numpy() == module)
        questions = prompts.question.to_numpy()[rows].tolist()
        problems = [MV.parse(module, q) for q in questions]
        if any(p.answer != t for p, t in zip(problems, prompts.target.to_numpy()[rows])):
            raise SystemExit(f"{module}: a parse disagrees with the gold answer")
        tdicts = [targets(p) for p in problems]
        masks = split_masks(problems, questions)
        keys = nuisance_keys(problems, questions)
        surface = torch.as_tensor(surface_features(questions))[None]
        cells = {label: feature_cells(args.capture / label, rows, columns, layers) for label in labels}
        for target in tdicts[0]:
            y_all = np.array([-1 if d[target] is None or d[target] < 0 else d[target] for d in tdicts])
            for split, test_mask in masks.items():
                keep = y_all >= 0
                train = keep & ~test_mask
                classes, counts = np.unique(y_all[train], return_counts=True)
                ok = classes[counts >= args.min_class]
                train &= np.isin(y_all, ok)
                test = keep & test_mask & np.isin(y_all, ok)
                if len(ok) < 2 or test.sum() < 20:
                    records.append({"module": module, "target": target, "split": split, "skipped": True,
                                    "n_train": int(train.sum()), "n_test": int(test.sum()), "classes": len(ok)})
                    continue
                remap = {c: i for i, c in enumerate(ok)}
                y = np.array([remap.get(c, 0) for c in y_all])
                ctrl = control_labels(y[train | test], [k for k, t in zip(keys, train | test) if t], args.seed)
                y_ctrl = y.copy()
                y_ctrl[train | test] = ctrl
                rng = np.random.default_rng(args.seed)
                y_shuf = y.copy()
                y_shuf[np.flatnonzero(train)] = rng.permutation(y[train])
                majority = np.bincount(y[train], minlength=len(ok)).argmax()
                base = {"module": module, "target": target, "split": split, "skipped": False,
                        "kind": EXPLICIT if target in EXPLICIT_TARGETS else COMPUTED,
                        "n_train": int(train.sum()), "n_test": int(test.sum()), "classes": len(ok),
                        "majority_accuracy": float((y[test] == majority).mean())}
                srf = probe_cells(surface, y, train, test, len(ok), np.random.default_rng(args.seed), ranks=())
                base["surface_accuracy"] = float(srf["accuracy"][0])
                for label in labels:
                    names, big, znames, z = cells[label]
                    for nm, x in ((names, big), (znames, z)):
                        res = probe_cells(x, y, train, test, len(ok), np.random.default_rng(args.seed))
                        ctl = probe_cells(x, y_ctrl, train, test, len(ok), np.random.default_rng(args.seed), ranks=())
                        shf = probe_cells(x, y_shuf, train, test, len(ok), np.random.default_rng(args.seed), ranks=())
                        for i, (column, layer) in enumerate(nm):
                            records.append({**base, "checkpoint": label, "column": column, "layer": layer,
                                            **{k: float(v[i]) for k, v in res.items()},
                                            "control_accuracy": float(ctl["accuracy"][i]),
                                            "shuffled_accuracy": float(shf["accuracy"][i]),
                                            "selectivity": float(res["accuracy"][i] - ctl["accuracy"][i])})
                print(f"{module} {target} {split}: n_train {base['n_train']} n_test {base['n_test']} "
                      f"classes {len(ok)}", flush=True)
    frame = pd.DataFrame(records)
    frame.to_parquet(args.out_dir / "probes.parquet")
    (args.out_dir / "manifest.json").write_text(json.dumps(
        {"schema": SCHEMA, "capture": str(args.capture), "capture_manifest_sha256": _sha(args.capture / "manifest.json"),
         "labels": labels, "modules": args.modules, "l2_grid": L2_GRID, "ranks": RANKS, "bootstrap": BOOTSTRAP,
         "test_fraction": TEST_FRACTION, "seed": args.seed, "min_class": args.min_class,
         "explicit_targets": sorted(EXPLICIT_TARGETS)}, indent=2))


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


if __name__ == "__main__":
    main()
