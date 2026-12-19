"""Downstream tasks for models trained on different atoms: what the blog calls soft
accuracy, the bits per byte a model gives the correct answer, and choice accuracy.

"From Tokens to Bytes" reports this over OLMES and Paloma. These are OLMES's easier
multiple-choice tasks in its plain question-answer format, with a few-shot and a
zero-shot prompt, and a small generated set a model of this size can have learned:
facts, one-digit sums, and repeats within the prompt.

A token model is scored on the canonical tokenization of prompt and answer together.
Every answer here starts at a natural boundary, so no token crosses into it on these sets; any
that did would count whole and show as ``straddling``. The blog's prompt-boundary
correction is not needed. Both models read an end-of-text first, as validation rows
do at a document's start.

    python -m pretraining.task_benchmark --runs hbyte_gpt2_ctrl_h1743 hnet_m1t1_matched_ceiling_v7
"""

from __future__ import annotations

import argparse
import ast
import json
import math
import random
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import torch

from pretraining.engine.data import BYTE_EOT, GPT2_BYTE_LUT, GPT2_EOT

ROOT = Path("data/task_benchmark")
RESULTS = Path("ablation_results")
BYTE_LENGTHS = (1024, 4096, 8192)
TOKEN_LENGTHS = (512, 2048)
BYTE_ROW_BYTES = 12 * 8192
TOKEN_ROW_TOKENS = 16 * 2048
BOOTSTRAP = 2000


@dataclass(frozen=True)
class Item:
    """One question. ``prompts[c] + answers[c]`` is what choice ``c`` scores."""

    prompts: tuple[str, ...]
    answers: tuple[str, ...]
    label: int

    def __post_init__(self) -> None:
        if len(self.prompts) != len(self.answers) or not 0 <= self.label < len(self.answers):
            raise ValueError("an item needs a prompt per answer and a label among them")
        if not all(self.answers):
            raise ValueError("an empty answer has no bits per byte")


def read_jsonl(path: Path) -> list[dict]:
    with path.open() as rows:
        return [json.loads(row) for row in rows]


def listing(value: object) -> list[str]:
    """Nested columns came through JSON as Python reprs when pyarrow held them as arrays."""
    return ast.literal_eval(value) if isinstance(value, str) else list(value)


def qa(question: str, choices: Iterable[str], label: int) -> Item:
    prompt = f"Question: {question.strip()}\nAnswer:"
    answers = tuple(f" {choice.strip()}" for choice in choices)
    return Item((prompt,) * len(answers), answers, label)


def keyed(row: dict, question: str) -> Item:
    choices = row["choices"] if isinstance(row["choices"], dict) else ast.literal_eval(row["choices"])
    # Some ARC rows letter their answers and some number them.
    labels = listing(choices["label"])
    return qa(question, listing(choices["text"]), labels.index(str(row["answerKey"])))


def sciq(row: dict) -> Item:
    # The answer's place is fixed by the row's order; the loaders shuffle items, not choices.
    choices = [row["distractor1"], row["distractor2"], row["distractor3"], row["correct_answer"]]
    order = random.Random(row["question"]).sample(range(4), 4)
    return qa(row["question"], [choices[i] for i in order], order.index(3))


def boolq(row: dict) -> Item:
    prompt = f"{row['passage'].strip()}\nQuestion: {row['question'].strip()}?\nAnswer:"
    return Item((prompt, prompt), (" no", " yes"), int(str(row["answer"]) == "True"))


def hellaswag(row: dict) -> Item:
    prompt = f"{row['activity_label']}: {row['ctx_a']} {row['ctx_b'].capitalize()}".rstrip()
    answers = tuple(f" {ending.strip()}" for ending in listing(row["endings"]))
    return Item((prompt,) * len(answers), answers, int(row["label"]))


def winogrande(row: dict) -> Item:
    """Same answer after each option, which only the prompt differs by: partial scoring."""
    before, after = row["sentence"].split("_")
    return Item((before + row["option1"], before + row["option2"]), (after.rstrip(), after.rstrip()), int(row["answer"]) - 1)


def piqa(row: dict) -> Item:
    return qa(row["goal"], [row["sol1"], row["sol2"]], int(row["label"]))


SOURCES: dict[str, tuple[str, str, Callable[[dict], Item]]] = {
    "arc_easy": ("allenai__ai2_arc/ARC-Easy", "{}-00000-of-00001", lambda r: keyed(r, r["question"])),
    "arc_challenge": ("allenai__ai2_arc/ARC-Challenge", "{}-00000-of-00001", lambda r: keyed(r, r["question"])),
    "openbookqa": ("allenai__openbookqa/main", "{}-00000-of-00001", lambda r: keyed(r, r["question_stem"])),
    "commonsenseqa": ("tau__commonsense_qa/data", "{}-00000-of-00001", lambda r: keyed(r, r["question"])),
    "sciq": ("allenai__sciq/data", "{}-00000-of-00001", sciq),
    "boolq": ("google__boolq/data", "{}-00000-of-00001", boolq),
    "hellaswag": ("Rowan__hellaswag/data", "{}-00000-of-00001", hellaswag),
    "winogrande": ("allenai__winogrande/winogrande_l", "{}-00000-of-00001", winogrande),
    "piqa": ("baber__piqa", "piqa_{}", piqa),
}

CAPITALS = {
    "France": "Paris", "Japan": "Tokyo", "Italy": "Rome", "Spain": "Madrid", "Germany": "Berlin",
    "Russia": "Moscow", "China": "Beijing", "Egypt": "Cairo", "Greece": "Athens", "Canada": "Ottawa",
    "Portugal": "Lisbon", "Austria": "Vienna", "Norway": "Oslo", "Sweden": "Stockholm", "Poland": "Warsaw",
    "Ireland": "Dublin", "Thailand": "Bangkok", "Kenya": "Nairobi", "Peru": "Lima", "Cuba": "Havana",
    "India": "New Delhi", "Argentina": "Buenos Aires", "Turkey": "Ankara", "Finland": "Helsinki",
}


def capitals(rng: random.Random) -> list[Item]:
    items = []
    for country, capital in CAPITALS.items():
        others = rng.sample([c for c in CAPITALS.values() if c != capital], 3)
        label = rng.randrange(4)
        choices = others[:label] + [capital] + others[label:]
        prompt = f"The capital of {country} is"
        items.append(Item((prompt,) * 4, tuple(f" {c}" for c in choices), label))
    return items


def addition(rng: random.Random) -> list[Item]:
    items = []
    for a in range(1, 10):
        for b in range(1, 10):
            truth = a + b
            others = rng.sample([n for n in range(max(0, truth - 5), truth + 6) if n != truth], 3)
            label = rng.randrange(4)
            choices = others[:label] + [truth] + others[label:]
            prompt = f"{a} + {b} ="
            items.append(Item((prompt,) * 4, tuple(f" {n}" for n in choices), label))
    return items


def made_up_word(rng: random.Random) -> str:
    return "".join(rng.choice("bcdfglmnprstv") + rng.choice("aeiou") for _ in range(rng.randint(3, 4)))


def repeated_word(rng: random.Random, count: int = 100) -> list[Item]:
    """Blog Figure 11's new concept: a word only this text has, already seen three times."""
    items = []
    for _ in range(count):
        word = made_up_word(rng)
        others = [made_up_word(rng) for _ in range(3)]
        label = rng.randrange(4)
        choices = others[:label] + [word] + others[label:]
        prompt = f"Here is the {word}. I found a {word} near the door. The {word} was blue. I had never seen a"
        items.append(Item((prompt,) * 4, tuple(f" {c}" for c in choices), label))
    return items


def repeated_blocks(rng: random.Random, alphabet: str, length: int, count: int = 100) -> list[Item]:
    """Blog Figure 11's blocks: motifs that recur in a run, and the one that comes next."""
    items = []
    for _ in range(count):
        block = lambda: "".join(rng.choice(alphabet) for _ in range(length))
        motifs = [block() for _ in range(3)]
        others = [block() for _ in range(2)]
        label = rng.randrange(3)
        choices = others[:label] + [motifs[2]] + others[label:]
        prompt = " ".join(motifs * 4 + motifs[:2])
        items.append(Item((prompt,) * 3, tuple(f" {c}" for c in choices), label))
    return items


def generated_tasks(seed: int) -> dict[str, list[Item]]:
    rng = random.Random(seed)
    upper = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    return {
        "basic_capitals": capitals(rng),
        "basic_addition": addition(rng),
        "basic_repeated_word": repeated_word(rng),
        "basic_digit_blocks": repeated_blocks(rng, "0123456789", 4),
        "basic_letter_blocks": repeated_blocks(rng, upper, 4),
    }


def correct_shot(item: Item) -> str:
    return item.prompts[item.label] + item.answers[item.label]


def with_shots(item: Item, shots: list[Item]) -> Item:
    head = "".join(f"{correct_shot(shot)}\n\n" for shot in shots)
    return replace(item, prompts=tuple(head + prompt for prompt in item.prompts))


def load_tasks(root: Path, shots: int, limit: int, seed: int) -> dict[str, list[Item]]:
    """Validation items in a fixed order, with shots from the same task's train split.
    The generated tasks have no splits, and take their shots from their own tail."""
    tasks = {}
    for name, (folder, stem, parse) in SOURCES.items():
        rng = random.Random(f"{seed}/{name}")
        items = [parse(row) for row in read_jsonl(root / folder / f"{stem.format('validation')}.jsonl")]
        rng.shuffle(items)
        if shots:
            pool = read_jsonl(root / folder / f"{stem.format('train')}.jsonl")
            chosen = [parse(row) for row in rng.sample(pool, shots)]
            items = [with_shots(item, chosen) for item in items]
        tasks[name] = items[:limit]
    for name, items in generated_tasks(seed).items():
        rng = random.Random(f"{seed}/{name}")
        rng.shuffle(items)
        if shots:
            chosen, items = items[:shots], items[shots:]
            items = [with_shots(item, chosen) for item in items]
        tasks[name] = items[:limit]
    return tasks


# -- atoms ------------------------------------------------------------------


@dataclass(frozen=True)
class Row:
    """A choice's atoms, with the ones that score its answer. ``question`` and
    ``choice`` say where its bits go."""

    atoms: tuple[int, ...]
    first_scored: int  # index into ``atoms``; the prediction of it is at first_scored - 1
    answer_bytes: int
    question: int
    choice: int
    straddling: bool


def byte_atoms(prompt: str, answer: str) -> tuple[tuple[int, ...], int, bool]:
    head = prompt.encode()
    return (BYTE_EOT, *head, *answer.encode()), 1 + len(head), False


def token_atoms(encode: Callable[[str], list[int]], token_length: Callable[[int], int], prompt: str, answer: str) -> tuple[tuple[int, ...], int, bool]:
    """The canonical tokens of both together, scored from the first that reaches the answer."""
    ids = encode(prompt + answer)
    boundary = len(prompt.encode())
    end = 0
    for index, token in enumerate(ids):
        start, end = end, end + token_length(token)
        if end > boundary:
            return (GPT2_EOT, *ids), 1 + index, start < boundary
    raise ValueError("the answer produced no token")


def rows_of(items: list[Item], atoms: Callable[[str, str], tuple[tuple[int, ...], int, bool]]) -> list[Row]:
    rows = []
    for q, item in enumerate(items):
        for c, (prompt, answer) in enumerate(zip(item.prompts, item.answers)):
            ids, first, straddling = atoms(prompt, answer)
            rows.append(Row(ids, first, len(answer.encode()), q, c, straddling))
    return rows


def batches(rows: list[Row], lengths: tuple[int, ...], row_atoms: int) -> Iterator[tuple[list[Row], np.ndarray, np.ndarray]]:
    """(rows, inputs, targets) at a few static lengths, longest last, with the
    answer's atoms alone scored. The short batch is topped up with unscored rows."""
    by_length: dict[int, list[Row]] = {length: [] for length in lengths}
    for row in rows:
        fit = next((length for length in lengths if len(row.atoms) - 1 <= length), None)
        if fit is None:
            raise ValueError(f"a row of {len(row.atoms)} atoms exceeds the longest length, {lengths[-1]}")
        by_length[fit].append(row)
    for length, members in by_length.items():
        members.sort(key=lambda row: len(row.atoms))
        size = max(1, row_atoms // length)
        for start in range(0, len(members), size):
            part = members[start : start + size]
            pad = part[0].atoms[0]
            inputs = np.full((size, length), pad, dtype=np.int64)
            targets = np.full((size, length), -100, dtype=np.int64)
            for r, row in enumerate(part):
                n = len(row.atoms) - 1
                inputs[r, :n] = row.atoms[:-1]
                targets[r, row.first_scored - 1 : n] = row.atoms[row.first_scored :]
            yield part, inputs, targets


# -- metrics ----------------------------------------------------------------


@dataclass
class Scores:
    """Per question: every choice's bits and bytes, padded to the task's widest."""

    bits: np.ndarray  # (Q, C), nan where a question has fewer choices
    answer_bytes: np.ndarray  # (Q, C)
    label: np.ndarray  # (Q,)
    straddling: int
    rows: int

    @property
    def correct(self) -> np.ndarray:
        return (np.nan_to_num(self.bits, nan=np.inf).argmin(1) == self.label).astype(float)

    @property
    def correct_per_byte(self) -> np.ndarray:
        return (np.nan_to_num(self.bits / self.answer_bytes, nan=np.inf).argmin(1) == self.label).astype(float)

    def label_values(self, values: np.ndarray) -> np.ndarray:
        return values[np.arange(len(self.label)), self.label]

    @property
    def answer_bits(self) -> np.ndarray:
        return self.label_values(self.bits)

    @property
    def label_bytes(self) -> np.ndarray:
        return self.label_values(self.answer_bytes)

    @property
    def posterior_bits(self) -> np.ndarray:
        """Bits on the correct choice given the choices, which a long answer doesn't pay for."""
        logp = -np.nan_to_num(self.bits, nan=np.inf) * math.log(2)
        shifted = logp - logp.max(1, keepdims=True)
        return (self.label_values(-shifted) + np.log(np.exp(shifted).sum(1))) / math.log(2)


def collect(items: list[Item], rows: list[Row], nll: dict[tuple[int, int], float]) -> Scores:
    width = max(len(item.answers) for item in items)
    bits = np.full((len(items), width), np.nan)
    size = np.full((len(items), width), np.nan)
    for row in rows:
        bits[row.question, row.choice] = nll[row.question, row.choice]
        size[row.question, row.choice] = row.answer_bytes
    label = np.array([item.label for item in items])
    return Scores(bits, size, label, sum(row.straddling for row in rows), len(rows))


def soft_bpb(bits: np.ndarray, size: np.ndarray) -> float:
    return float(bits.sum() / size.sum())


def paired_interval(a: np.ndarray, b: np.ndarray, statistic: Callable[[np.ndarray], float], seed: int) -> list[float]:
    """95% bootstrap interval of ``statistic(a) - statistic(b)``, resampling questions together.
    ``a`` and ``b`` are per-question columns; ``statistic`` reads a row-indexed array."""
    rng = np.random.default_rng(seed)
    picks = rng.integers(len(a), size=(BOOTSTRAP, len(a)))
    deltas = [statistic(a[pick]) - statistic(b[pick]) for pick in picks]
    return [round(float(x), 4) for x in np.percentile(deltas, (2.5, 97.5))]


def summarize(score: Scores) -> dict:
    return {
        "questions": len(score.label),
        "chance": round(float(np.mean(1 / (~np.isnan(score.bits)).sum(1))), 4),
        "accuracy": round(float(score.correct.mean()), 4),
        "accuracy_per_byte": round(float(score.correct_per_byte.mean()), 4),
        "soft_bpb": round(soft_bpb(score.answer_bits, score.label_bytes), 4),
        "bits_given_choices": round(float(score.posterior_bits.mean()), 4),
        "straddling_rows": score.straddling,
        "rows": score.rows,
    }


def compare(a: Scores, b: Scores, seed: int) -> dict:
    """``a`` minus ``b``."""
    both = lambda x: x[:, 0].sum() / x[:, 1].sum()
    return {
        "accuracy": round(float(a.correct.mean() - b.correct.mean()), 4),
        "accuracy_ci": paired_interval(a.correct, b.correct, np.mean, seed),
        "soft_bpb": round(soft_bpb(a.answer_bits, a.label_bytes) - soft_bpb(b.answer_bits, b.label_bytes), 4),
        "soft_bpb_ci": paired_interval(
            np.stack((a.answer_bits, a.label_bytes), 1), np.stack((b.answer_bits, b.label_bytes), 1), both, seed
        ),
        "bits_given_choices": round(float(a.posterior_bits.mean() - b.posterior_bits.mean()), 4),
        "bits_given_choices_ci": paired_interval(a.posterior_bits, b.posterior_bits, np.mean, seed),
    }


def average(scores: dict[str, Scores]) -> dict:
    """Over tasks, each counted once, as the blog's suite averages are."""
    rows = [summarize(score) for score in scores.values()]
    return {key: round(float(np.mean([row[key] for row in rows])), 4) for key in ("chance", "accuracy", "soft_bpb", "bits_given_choices")}


# -- models -----------------------------------------------------------------


@dataclass
class Loaded:
    model: torch.nn.Module
    compiled: Callable
    atoms: Callable[[str, str], tuple[tuple[int, ...], int, bool]]
    lengths: tuple[int, ...]
    row_atoms: int


def gpt2_atoms() -> Callable[[str, str], tuple[tuple[int, ...], int, bool]]:
    from transformers import GPT2TokenizerFast

    tokenizer = GPT2TokenizerFast.from_pretrained("gpt2", local_files_only=True)
    lengths = torch.load(GPT2_BYTE_LUT).tolist()
    encode = lambda text: tokenizer.encode(text, add_special_tokens=False)
    return lambda prompt, answer: token_atoms(encode, lengths.__getitem__, prompt, answer)


def load_run(name: str) -> Loaded:
    payload = torch.load(RESULTS / name / "final_model.pt", map_location="cuda", weights_only=False)
    family = payload["family"]
    if family["key"] == "hnet":
        from pretraining.hnet.model import build_model
        from pretraining.hnet.variants import VARIANTS

        model = build_model(replace(VARIANTS[family["variant"]], seq_len=8192)).cuda()
        model.load_state_dict(payload["model"])
        model.eval()
        model.compile_parts()
        model.prepare("cuda", lengths=BYTE_LENGTHS)
        return Loaded(model, model, lambda prompt, answer: byte_atoms(prompt, answer), BYTE_LENGTHS, BYTE_ROW_BYTES)
    if family["key"] == "hnet3":
        from pretraining.hnet3.model import build_model
        from pretraining.hnet3.variants import VARIANTS

        model = build_model(replace(VARIANTS[family["variant"]], seq_len=8192)).cuda()
        model.load_state_dict(payload["model"])
        model.eval()
        model.compile_parts()
        model.prepare("cuda", lengths=BYTE_LENGTHS)
        return Loaded(model, model, lambda prompt, answer: byte_atoms(prompt, answer), BYTE_LENGTHS, BYTE_ROW_BYTES)
    if family["key"] == "hbyte" and family["config"]["atom"] == "gpt2":
        from pretraining.hbyte.model import HashConfig, LocalConfig, ModelConfig, TrunkConfig, build_model

        config = dict(family["config"])
        config |= {
            "trunk": TrunkConfig(**config["trunk"]),
            "local": LocalConfig(**config["local"]),
            "hashing": HashConfig(**config["hashing"]),
        }
        model = build_model(ModelConfig(**config)).cuda()
        model.load_state_dict(payload["model"])
        model.eval()
        return Loaded(model, torch.compile(model, dynamic=False), gpt2_atoms(), TOKEN_LENGTHS, TOKEN_ROW_TOKENS)
    raise ValueError(f"{name}: no task benchmark for family {family['key']}")


@torch.no_grad()
def score_task(loaded: Loaded, items: list[Item]) -> Scores:
    rows = rows_of(items, loaded.atoms)
    nll: dict[tuple[int, int], float] = {}
    for part, inputs, targets in batches(rows, loaded.lengths, loaded.row_atoms):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss, _ = loaded.compiled(torch.from_numpy(inputs).cuda(), torch.from_numpy(targets).cuda())
        summed = (loss.double() * (torch.from_numpy(targets).cuda() >= 0)).sum(1).cpu().numpy() / math.log(2)
        for r, row in enumerate(part):
            nll[row.question, row.choice] = float(summed[r])
    return collect(items, rows, nll)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", nargs=2, required=True, help="the reference first: differences are second minus first")
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--shots", type=int, nargs="+", default=[0, 5])
    parser.add_argument("--limit", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_float32_matmul_precision("high")
    report: dict = {"runs": args.runs, "limit": args.limit, "seed": args.seed}
    for shots in args.shots:
        tasks = load_tasks(args.root, shots, args.limit, args.seed)
        scores: list[dict[str, Scores]] = []
        for name in args.runs:
            loaded = load_run(name)
            scores.append({task: score_task(loaded, items) for task, items in tasks.items()})
            del loaded
            torch.cuda.empty_cache()
        section = {
            task: {
                args.runs[0]: summarize(scores[0][task]),
                args.runs[1]: summarize(scores[1][task]),
                "second_minus_first": compare(scores[1][task], scores[0][task], args.seed),
            }
            for task in tasks
        }
        section["average"] = {name: average(score) for name, score in zip(args.runs, scores)}
        report[f"shots_{shots}"] = section
        print(json.dumps({f"shots_{shots}": section["average"]}), flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
