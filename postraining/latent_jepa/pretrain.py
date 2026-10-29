"""Stage 2: pretrain the proxy latent model (MotionJEPA objective) or the
matched token-LM control on the same corpus, steps, and schedule.

The latent arm also trains two detached probes (the stage-3 decoder's
two-layer form; no gradient reaches the model):

- the monitor readout, encoder latent e_t -> token t (``readout_ce``), so
  free-run accuracy can be benched mid-run (a linear readout read <think> at
  0% in the Gaussianized latent space, which made those benches
  meaningless); the stage-3 decoder replaces it;
- the next-token probe, teacher-forced prediction mu_t -> token t+1. Its
  cross-entropy in bits is the latent arm's bpb: how much of the next token
  is decodable from what the predictor emits, on the same footing as the
  token LM's bpb. bpb is bits per UTF-8 byte of the targets (a special
  counts as one byte; ``Vocabulary.byte_lengths``), so byte and BPE runs
  compare on the same text; on SumTask a token counts as one byte.

Logs follow the repository's pretraining dashboard: ``train/*`` and ``val/*``
against step, ``time/train_bpb`` and ``time/val_bpb`` against training seconds
(evaluation excluded), ``perf/*``. ``val/*`` is a fixed held-out panel split
into completion, prompt and general-language positions.

Optimization (``--optimizer normuon``, the default): Polar Express NorMuon
(``optim.py``) on the hidden matrices with the repository's Muon momentum
warmup, AdamW on embeddings, positional tables, vectors and the input and
output layers (``LatentModel.interface_layers``); one warmup-cosine schedule scales both. ``adamw`` is the earlier
all-AdamW recipe.

Determinism (``--deterministic``, the default): the embedding backward
accumulates with atomics, so otherwise identical runs drift apart from the
first steps, and the units-digit transition makes that drift decide whether
a run learns the task at all (0.06-0.87 greedy accuracy on one recipe).
Deterministic algorithms make a run a function of its seeds; spread across
seeds is then measured, not incidental.

Data (``--data``): ``sum``, the synthetic running-sum task (``task.py``), or
``text``, a corpus of math web text and DeepMind Mathematics episodes in
bytes or a small BPE (``text.py``; built by ``build_corpus.py`` and
``build_token_corpus.py``; ``--vocab``/``--pad-id`` must match the corpus's
vocabulary). Text rows are packed segments; val/bpb is split by the
target's region (web, DeepMind prompt, slot, answer) and the bench free-runs
a fixed DeepMind dev panel.

Continuous thought (``--thought carry``, token arm, ``--think-slots`` K > 0):
each thinking slot reads the hidden state before it (``TokenLM``), and the
loss backpropagates through the whole K-slot chain (``carry_detached``: the
same chain with the gradient cut at every carried state). ``--slot-sampling
mixed`` gives half the training episodes K slots and the rest 0..K-1, so
every count up to K is in distribution; held-out episodes hold K. ``--init`` continues a
finished token checkpoint on the same corpus (any slot count, slot sampling
and draw order) with fresh optimizers and schedule; the carry starts at zero,
so the continued model starts as exactly its parent with pause slots. Its
matched controls are the same continuation with ``--thought none``, with and
without slots.

    python -m postraining.latent_jepa.pretrain --run-dir postraining/runs/<name> --arm latent
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, fields
from pathlib import Path

import torch
import torch.nn.functional as F

from .bench import latent_bench, token_bench
from .model import (THOUGHTS, Decoder, LatentConfig, LatentModel, PrototypeDecoder, TokenLM, param_count,
                    segment_layout)
from .optim import SCHEMA as NORMUON_SCHEMA
from .optim import NorMuon, split_parameters
from .runs import Run, load_parent, rng_state, set_rng_state, warmup_cosine
from .task import Corpus, SumTask
from .text import ANSWER_REGION, REGIONS, SLOT_REGION, SLOT_SAMPLING, TextCorpus, text_latent_bench, text_token_bench

LN2 = math.log(2)


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--tensorboard", type=Path, help="TensorBoard directory (default: <run dir>/tensorboard)")
    ap.add_argument("--arm", choices=("latent", "token"), required=True)
    ap.add_argument("--steps", type=int, default=30_000)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--optimizer", choices=("normuon", "adamw"), default="normuon")
    ap.add_argument("--lr", type=float, default=1e-3, help="AdamW learning rate")
    ap.add_argument("--adam-beta1", type=float, default=0.9)
    ap.add_argument("--adam-beta2", type=float, default=0.999)
    ap.add_argument("--matrix-lr", type=float, default=0.01, help="NorMuon learning rate")
    ap.add_argument("--matrix-weight-decay", type=float, default=1.2,
                    help="NorMuon cautious weight decay (modded-nanogpt: 1.2)")
    ap.add_argument("--muon-momentum", type=float, default=0.95)
    ap.add_argument("--muon-momentum-start", type=float, default=0.85)
    ap.add_argument("--muon-momentum-warmup", type=int, default=300)
    ap.add_argument("--normuon-beta2", type=float, default=0.95)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--weight-decay", type=float, default=1e-3)
    ap.add_argument("--readout-lr", type=float, default=1e-3)
    ap.add_argument("--readout-hidden", type=int, default=256)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--deterministic", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--cuda-graphs", action=argparse.BooleanOptionalAction, default=False,
                    help="replay the compiled forward and backward as CUDA graphs")
    ap.add_argument("--corpus-seed", type=int, default=0)
    ap.add_argument("--trace-fraction", type=float, default=0.5)
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--val-every", type=int, default=500)
    ap.add_argument("--val-rows", type=int, default=1024)
    ap.add_argument("--bench-every", type=int, default=2500)
    ap.add_argument("--data-chunk", type=int, default=50, help="batches generated per refill")
    ap.add_argument("--terms", type=int, default=12)
    ap.add_argument("--write-every", type=int, default=4)
    ap.add_argument("--token-layers", type=int, default=6)
    ap.add_argument("--data", choices=("sum", "text"), default="sum")
    ap.add_argument("--corpus-dir", type=Path, help="text corpus, bytes or BPE (--data text)")
    ap.add_argument("--dm-fraction", type=float, default=0.4, help="DeepMind episode rows per batch (--data text)")
    ap.add_argument("--gradable-weight", type=float, default=2.0,
                    help="sampling weight of the exact-gradable DeepMind modules (--data text)")
    ap.add_argument("--think-slots", type=int, default=0, help="thinking slots per episode (--data text)")
    ap.add_argument("--slot-sampling", choices=SLOT_SAMPLING, default="fixed",
                    help="a training episode's slot count: --think-slots, or mixed (half --think-slots, half "
                         "uniform below it)")
    ap.add_argument("--row-episodes", type=int,
                    help="at most this many DeepMind episodes per packed row (matches exposure across slot counts)")
    ap.add_argument("--score", choices=("all", "answer"), default="all",
                    help="text: the next-token targets trained and validated (thinking slots are never scored)")
    ap.add_argument("--thought", choices=THOUGHTS, default="none",
                    help="token arm: what a thinking slot reads (carry: the hidden state before it)")
    ap.add_argument("--init", type=Path, help="token arm: continue this finished token pretraining checkpoint")
    for f in fields(LatentConfig):
        flag = "--" + f.name.replace("_", "-")
        if f.type in ("bool", bool):
            ap.add_argument(flag, action=argparse.BooleanOptionalAction, default=f.default)
        else:
            ap.add_argument(flag, type=type(f.default), default=f.default)
    return ap.parse_args(argv)


def regions(task: SumTask, valid, is_trace) -> dict[str, torch.Tensor]:
    """Masks over next-token targets (positions 1..T-1): the trace
    completion, the trace prompt (random terms), and general-language rows."""
    target = valid[:, 1:]
    j = torch.arange(1, valid.shape[1], device=valid.device)
    trace = is_trace[:, None] & target
    return {"completion": trace & (j >= task.prompt_length), "prompt": trace & (j < task.prompt_length),
            "general": ~is_trace[:, None] & target}


def next_token_ce(logits, tokens) -> torch.Tensor:
    """(B, T-1) cross-entropy in nats of token t+1 from logits at t."""
    return F.cross_entropy(logits.float().transpose(1, 2), tokens[:, 1:], reduction="none")


def main(argv=None):
    args = parse_args(argv)
    if args.deterministic:
        # Before the first cuBLAS handle exists.
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        if os.environ["CUBLAS_WORKSPACE_CONFIG"] not in (":4096:8", ":16:8"):
            raise SystemExit("deterministic runs need CUBLAS_WORKSPACE_CONFIG :4096:8 or :16:8")
        torch.use_deterministic_algorithms(True)
    if (args.bench_every % args.data_chunk or args.steps % args.data_chunk or args.val_every % args.log_every
            or args.bench_every % args.log_every or args.steps % args.log_every):
        raise SystemExit("bench and total steps must be multiples of --data-chunk (exact resume), and val and "
                         "bench and total steps multiples of --log-every (time/ charts)")
    if args.arm == "latent" and (args.thought != "none" or args.init is not None):
        raise SystemExit("--thought and --init are token-arm options")
    if args.thought != "none" and not args.think_slots:
        raise SystemExit(f"--thought {args.thought} needs thinking slots to carry through")
    if not torch.cuda.is_available():
        raise SystemExit("pretraining runs on CUDA")
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    cfg = LatentConfig(**{f.name: getattr(args, f.name) for f in fields(LatentConfig)})
    text = args.data == "text"
    if text:
        if args.corpus_dir is None:
            raise SystemExit("--data text needs --corpus-dir")
        if args.arm == "latent" and cfg.encoder_window == 0:
            raise SystemExit("the text episode rollouts encode windows; --encoder-window 0 is not supported")
        task = None
        text_corpus = TextCorpus(args.corpus_dir, seq_len=cfg.max_len, dm_fraction=args.dm_fraction,
                                 gradable_weight=args.gradable_weight, slots=args.think_slots, seed=args.seed + 1,
                                 slot_sampling=args.slot_sampling, row_episodes=args.row_episodes, resident=True)
        if (cfg.vocab, cfg.pad_id) != (text_corpus.vocab.size, text_corpus.vocab.pad):
            raise SystemExit(f"{args.corpus_dir} needs --vocab {text_corpus.vocab.size} "
                             f"and --pad-id {text_corpus.vocab.pad}")
    else:
        if args.think_slots:
            raise SystemExit("--think-slots is for --data text episodes")
        task = SumTask(terms=args.terms, write_every=args.write_every)
        if task.seq_len > cfg.max_len:
            raise SystemExit(f"task sequences ({task.seq_len}) exceed max_len ({cfg.max_len})")
    optimization = {k: getattr(args, k) for k in ("optimizer", "steps", "batch", "lr", "adam_beta1", "adam_beta2", "warmup",
                                                  "weight_decay", "readout_lr", "readout_hidden", "seed", "data_chunk",
                                                  "val_rows")}
    if text and args.score != "all":
        optimization["score"] = args.score
    if not text:
        optimization.update(corpus_seed=args.corpus_seed, trace_fraction=args.trace_fraction)
    if args.optimizer == "normuon":
        optimization.update({k: getattr(args, k) for k in ("matrix_lr", "matrix_weight_decay", "muon_momentum",
                                                           "muon_momentum_start", "muon_momentum_warmup",
                                                           "normuon_beta2")})
        optimization["normuon_schema"] = NORMUON_SCHEMA
        optimization["normuon_routing"] = "hidden_linears_interface_adamw/v2"
    data_contract = {"data": text_corpus.contract()} if text else {"task": task.contract()}
    # UTF-8 bytes per target id (bits per byte); SumTask tokens count one.
    byte_lengths = torch.tensor(text_corpus.vocab.byte_lengths if text else [1] * cfg.vocab, device=device)
    contract = {"stage": "pretrain", "arm": args.arm, **data_contract, "optimization": optimization,
                "execution": {"deterministic": args.deterministic, "cuda_graphs": args.cuda_graphs,
                              "cublas_workspace": os.environ.get("CUBLAS_WORKSPACE_CONFIG")}}
    if args.arm == "latent":
        contract["config"] = asdict(cfg)
    else:
        contract["token"] = {"vocab": cfg.vocab, "dim": cfg.dim, "heads": cfg.heads, "layers": args.token_layers,
                             "max_len": cfg.max_len}
        if args.think_slots:
            contract["token"]["slot_id"] = text_corpus.vocab.slot
        if args.thought != "none":
            contract["token"]["thought"] = args.thought
    parent = None
    if args.init is not None:
        parent, digest = load_parent(args.init)
        pc = parent["contract"]
        if pc["stage"] != "pretrain" or pc["arm"] != "token":
            raise SystemExit(f"{args.init} is not a finished token pretraining checkpoint")
        if {k: v for k, v in pc["token"].items() if k not in ("thought", "slot_id")} != \
                {k: v for k, v in contract["token"].items() if k not in ("thought", "slot_id")}:
            raise SystemExit(f"{args.init}: its token model differs from this run's")
        # The same corpus and mixture; the slots and the draw order may change.
        free = ("slots", "slot_sampling", "seed")
        if not text or {k: v for k, v in pc["data"].items() if k not in free} != \
                {k: v for k, v in contract["data"].items() if k not in free}:
            raise SystemExit(f"{args.init}: its corpus differs from this run's (only {', '.join(free)} may change)")
        contract["parent"] = {"path": str(args.init.resolve()), "sha256": digest, "token": pc["token"],
                              "slots": pc["data"]["slots"]}
    run = Run(args.run_dir, contract, args.tensorboard)

    torch.manual_seed(args.seed)
    corpus = None if text else Corpus(task, args.corpus_seed, args.trace_fraction, device)
    data = torch.Generator(device=device).manual_seed(args.seed + 1)
    latent = args.arm == "latent"
    if latent:
        model = LatentModel(cfg).to(device)
        probes = torch.nn.ModuleDict({
            "readout": Decoder(cfg.latent_dim, cfg.vocab, args.readout_hidden),
            "next": Decoder(cfg.latent_dim, cfg.vocab, args.readout_hidden)}).to(device)
        probe_opt = torch.optim.AdamW(probes.parameters(), lr=args.readout_lr, fused=True)
    else:
        model = TokenLM(**contract["token"]).to(device)
        if parent is not None:
            # Everything but a new carry, which keeps its zero initialization.
            missing, unexpected = model.load_state_dict(parent["model"], strict=False)
            if unexpected or set(missing) - {"carry.weight"}:
                raise SystemExit(f"{args.init}: state does not fit ({missing}, {unexpected})")
        probes = probe_opt = None
    betas = (args.adam_beta1, args.adam_beta2)
    if args.optimizer == "normuon":
        matrices, splits, rest = split_parameters(model, model.interface_layers() if latent else ())
        muon = NorMuon(matrices, lr=args.matrix_lr, momentum=args.muon_momentum_start, beta2=args.normuon_beta2,
                       weight_decay=args.matrix_weight_decay, splits=splits)
        optimizers = [torch.optim.AdamW(rest, lr=args.lr, betas=betas, weight_decay=args.weight_decay, fused=True),
                      muon]
    else:
        muon = None
        optimizers = [torch.optim.AdamW(model.parameters(), lr=args.lr, betas=betas, weight_decay=args.weight_decay,
                                        fused=True)]
    schedulers = [torch.optim.lr_scheduler.LambdaLR(o, lambda s: warmup_cosine(s, args.steps, args.warmup))
                  for o in optimizers]
    def scored_targets(valid, regions):
        """Text rows' scored positions: every valid one but the thinking
        slots (None when there are none), or only the answer spans."""
        if args.score == "answer":
            return valid & (regions == ANSWER_REGION)
        return valid & (regions != SLOT_REGION) if args.think_slots else None

    def text_panel(batch: dict) -> dict:
        """A text val batch's model inputs, scored next-token targets, and
        their split by region; ``batch["paired"]`` (if present) restricts
        the targets to the vocabulary-independent paired text."""
        valid = batch["valid"]
        scored = scored_targets(valid, batch["regions"])
        targets = (valid if scored is None else scored)[:, 1:]
        if "paired" in batch:
            targets = targets & batch["paired"][:, 1:]
        return {"tokens": batch["tokens"], "valid": valid, "segments": batch["segments"], "scored": scored,
                "targets": targets,
                "regions": {name: (batch["regions"][:, 1:] == region) & targets for name, region in REGIONS.items()
                            if region != SLOT_REGION}}

    # Fixed held-out panels: val/* (packed rows like training) and, on text,
    # paired/* (the same text under any vocabulary; TextCorpus.paired_validation).
    if text:
        val = text_corpus.validation(args.val_rows, device)
        panels = {"val": text_panel(val), "paired": text_panel(text_corpus.paired_validation(args.val_rows, device))}
    else:
        val_tokens, val_valid, val_is_trace = corpus.batch(args.val_rows,
                                                           torch.Generator(device=device).manual_seed(9), heldout=True)
        panels = {"val": {"tokens": val_tokens, "valid": val_valid, "segments": None, "scored": None,
                          "targets": val_valid[:, 1:], "regions": regions(task, val_valid, val_is_trace)}}

    step, train_seconds = 0, 0.0
    draws: dict = {}  # text: the chunk being packed and the corpus state before it
    state = run.resume()
    if state is not None:
        model.load_state_dict(state["model"])
        for o, saved in zip(optimizers, state["opt"], strict=True):
            o.load_state_dict(saved)
        for sc, saved in zip(schedulers, state["sched"], strict=True):
            sc.load_state_dict(saved)
        if latent:
            probes.load_state_dict(state["probes"])
            probe_opt.load_state_dict(state["probe_opt"])
        set_rng_state(state["rng"], data)
        if text:
            text_corpus.set_state(state["corpus_rng"])
        step, train_seconds = state["step"], state["train_seconds"]
        print(f"resumed at step {step}", flush=True)
    else:
        params = {"model": param_count(model)}
        if latent:
            params["actor"] = sum(param_count(m) for m in (model.embed, model.encoder, model.encoder_proj,
                                                           model.predictor_in, model.predictor, model.mu_proj))
        run.log(0, params, "params")
        print(json.dumps(params), flush=True)

    # A carry chain of K slots resolves in K extra passes.
    passes = {"passes": args.think_slots} if args.thought != "none" else {}

    def objective(tokens, valid, segments, scored):
        target = (valid if scored is None else scored & valid)[:, 1:]
        tokens_per_byte = target.sum() / (byte_lengths[tokens[:, 1:]] * target).sum()
        with torch.autocast("cuda", torch.bfloat16):
            out = model.loss(tokens, valid, segments, scored, **passes)
            if latent:
                # The probes' matmuls run in bf16 as in validation (and as
                # the token arm's head); their cross-entropies in fp32.
                e, mu = out.pop("latents"), out.pop("predicted")
                read = F.cross_entropy(probes["readout"](e).float().transpose(1, 2), tokens, reduction="none")
                nxt = next_token_ce(probes["next"](mu[:, :-1]), tokens)
        if latent:
            out["readout_ce"] = (read * valid).sum() / valid.sum()
            out["next_ce"] = (nxt * target).sum() / target.sum()
            out["bpb"] = out["next_ce"].detach() * tokens_per_byte / LN2
        else:
            out["bpb"] = out["ce"].detach() * tokens_per_byte / LN2
        return out

    compiled = torch.compile(objective, dynamic=False, mode="reduce-overhead" if args.cuda_graphs else None)

    def save():
        run.save({"model": model.state_dict(), "opt": [o.state_dict() for o in optimizers],
                  "sched": [sc.state_dict() for sc in schedulers],
                  "probes": probes.state_dict() if latent else None,
                  "probe_opt": probe_opt.state_dict() if latent else None,
                  "rng": rng_state(data), "corpus_rng": draws["state"] if text else None,
                  "step": step, "train_seconds": train_seconds})

    @torch.no_grad()
    def validate() -> dict[str, dict[str, float]]:
        """``{panel: values}``. loss and the objective's terms are the arm's
        own (as train/*); ce is per token (comparable across arms on one
        vocabulary); bpb is bits per UTF-8 byte of the scored targets
        (comparable across vocabularies on the paired panel)."""
        model.eval()
        results = {}
        for name, panel in panels.items():
            tokens, valid, segments, targets = panel["tokens"], panel["valid"], panel["segments"], panel["targets"]
            values = {}
            with torch.autocast("cuda", torch.bfloat16):
                if latent:
                    probes.eval()
                    out = model.loss(tokens, valid, segments, panel["scored"])
                    values.update({k: float(v) for k, v in out.items() if v.dim() == 0})
                    ce = next_token_ce(probes["next"](out["predicted"][:, :-1].float()), tokens)
                    read = probes["readout"](out["latents"].float()).argmax(-1)
                    values["readout_accuracy"] = float((read == tokens)[valid].float().mean())
                    probes.train()
                else:
                    layout = {} if segments is None else dict(zip(("positions", "mask"),
                                                                  segment_layout(segments[:, :-1])))
                    ce = next_token_ce(model(tokens[:, :-1], **layout, **passes), tokens)
            lengths = byte_lengths[tokens[:, 1:]]
            values["ce"] = float(ce[targets].mean())
            values.setdefault("loss", values["ce"])
            values["bpb"] = float(ce[targets].sum() / lengths[targets].sum()) / LN2
            values["scored_bytes"] = float(lengths[targets].sum())
            for region, m in panel["regions"].items():
                values[f"bpb_{region}"] = float(ce[m].sum() / lengths[m].sum()) / LN2
            results[name] = values
        model.train()
        return results

    def evaluate(bench: bool):
        """Val (and the free-run bench) off the training clock, on a forked
        RNG so the evaluation cadence never changes training randomness."""
        start = time.perf_counter()
        with torch.random.fork_rng(devices=[device]):
            results = validate()
            if bench:
                if text and latent:
                    decoders = {"": probes["readout"]}
                    if cfg.anchor == "prototype":
                        decoders["proto_"] = PrototypeDecoder(model.prototypes)
                    rows_out = text_latent_bench(model, decoders, text_corpus)
                elif text:
                    rows_out = text_token_bench(model, text_corpus)
                else:
                    rows_out = (latent_bench(model, probes["readout"], task, corpus) if latent
                                else token_bench(model, task, corpus))
                model.train()
                if latent:
                    probes.train()
        for name, values in results.items():
            run.log(step, values, name)
            print(f"{name} {step}: " + json.dumps({k: round(v, 4) for k, v in values.items()
                                                  if k.startswith(("bpb", "loss", "readout_acc"))}), flush=True)
        run.log(step, {"eval_seconds": time.perf_counter() - start}, "perf")
        for name, values in results.items():
            run.log_time(name, values["bpb"], train_seconds)
        if bench:
            bench_values, rows = rows_out
            run.log(step, bench_values, "bench")
            run.log_samples(step, rows)
            print(f"bench {step}: " + json.dumps({k: round(v, 4) for k, v in bench_values.items()
                                                 if "/" in k and ("accuracy" in k or "mixed" in k)}), flush=True)

    model.train()
    if step == 0:
        evaluate(bench=False)
    sums: dict[str, torch.Tensor] = {}
    if text:
        # The next chunk of batches is packed on a worker thread while this
        # one trains (packing is Python, milliseconds per batch). The worker
        # is the corpus generator's only user; draws["state"] is its state
        # before the chunk in flight, which is where a resume draws next.
        worker = ThreadPoolExecutor(max_workers=1)

        def draw_next():
            draws["state"] = text_corpus.state()
            draws["chunk"] = worker.submit(text_corpus.batches, args.batch, args.data_chunk, "cpu")

        draw_next()
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    tick = time.perf_counter()
    while step < args.steps:
        if step % args.data_chunk == 0:
            if text:
                pool = {k: v.to(device) for k, v in draws["chunk"].result().items()}
                draw_next()
                scored = scored_targets(pool["valid"], pool["regions"])
                pool = (pool["tokens"], pool["valid"], pool["segments"], scored)
            else:
                pool = corpus.batches(args.batch, args.data_chunk, data)[:2] + (None, None)
        i = step % args.data_chunk
        if args.cuda_graphs:
            # The previous step's graph outputs are consumed; replay over them.
            torch.compiler.cudagraph_mark_step_begin()
        out = compiled(*(None if x is None else x[i] for x in pool))
        loss = out["loss"] + (out["readout_ce"] + out["next_ce"] if latent else 0.0)
        for o in optimizers:
            o.zero_grad(set_to_none=True)
        if latent:
            probe_opt.zero_grad(set_to_none=True)
        loss.backward()
        out["grad_norm"] = torch.nn.utils.clip_grad_norm_(model.parameters(), float("inf"))
        if args.thought != "none":
            # The carry's own gradient (its step is NorMuon's fixed norm; a
            # gradient that stays near zero is the chain teaching it nothing).
            out["carry_grad_norm"] = model.carry.weight.grad.norm()
        if muon is not None:
            warm = min(1.0, step / max(1, args.muon_momentum_warmup))
            for group in muon.param_groups:
                group["momentum"] = (1 - warm) * args.muon_momentum_start + warm * args.muon_momentum
        for o, sc in zip(optimizers, schedulers):
            o.step()
            sc.step()
        if latent:
            probe_opt.step()
        step += 1
        for k, v in out.items():
            sums[k] = sums.get(k, 0.0) + v.detach().float()
        if step % args.log_every == 0:
            keys = list(sums)
            values = dict(zip(keys, torch.stack([sums[k] for k in keys]).div(args.log_every).tolist()))  # syncs
            elapsed = time.perf_counter() - tick
            train_seconds += elapsed
            values["lr"] = schedulers[0].get_last_lr()[0]
            if muon is not None:
                values["matrix_lr"] = schedulers[-1].get_last_lr()[0]
                values["muon_momentum"] = muon.param_groups[0]["momentum"]
            values["train_seconds"] = train_seconds
            run.log(step, values, "train")
            run.log(step, {"step_avg_ms": 1000 * elapsed / args.log_every,
                           "peak_vram_allocated_mib": torch.cuda.max_memory_allocated() / 2 ** 20}, "perf")
            run.log_time("train", values["bpb"], train_seconds)
            sums = {}
            if step % (10 * args.log_every) == 0:
                print(f"step {step}: " + json.dumps({k: round(v, 4) for k, v in values.items()}), flush=True)
            bench = step % args.bench_every == 0 or step == args.steps
            if step % args.val_every == 0 or bench:
                evaluate(bench)
            if bench:
                save()
            torch.cuda.synchronize()
            tick = time.perf_counter()
    if text:
        worker.shutdown(cancel_futures=True)
    final = {"model": model.state_dict(), "probes": probes.state_dict() if latent else None, "step": step,
             "arm": args.arm}
    digest = run.save(final, "final.pt")
    print(f"final.pt sha256 {digest}", flush=True)
    run.close()


if __name__ == "__main__":
    main()
