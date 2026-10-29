"""Frozen held-out benches shared by every stage. All panels draw from the
held-out problem bucket with fixed seeds, so numbers are comparable across
checkpoints and arms."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .model import Decoder, LatentModel, PrototypeDecoder, TokenLM, rollout, token_rollout
from .task import DIGITS, END_ANSWER, END_THINK, EQ, PAD, PLUS, SEMI, Corpus, SumTask, corrupt, render


def panel(task: SumTask, size: int, seed: int, device) -> Tensor:
    return task.sample(size, torch.Generator(device=device).manual_seed(seed), heldout=True)


def _parse_stats(task: SumTask, tokens: Tensor, numbers: Tensor) -> dict[str, float]:
    rows = tokens.cpu().tolist()
    answers = [task.parse_answer(r) for r in rows]
    partial = task.partial_accuracy(tokens.cpu(), numbers.cpu())
    out = {"valid": sum(a is not None for a in answers) / len(rows),
           "accuracy": float(task.grade(tokens.cpu(), numbers.cpu()).mean())}
    for i in range(partial.shape[1]):
        out[f"partial_{i}"] = float(partial[:, i].mean())
    return out


def mixed_groups(task: SumTask, rewards: Tensor, group: int) -> dict[str, float]:
    r = rewards.view(-1, group)
    mean = r.mean(1)
    return {"accuracy": float(r.mean()), "mixed": float(((mean > 0) & (mean < 1)).float().mean()),
            "any": float((mean > 0).float().mean())}


def effective_rank(x: Tensor) -> float:
    with torch.autocast(x.device.type, enabled=False):
        x = x.float() - x.float().mean(0)
        eig = torch.linalg.eigvalsh(x.T @ x / len(x)).clamp(min=0)
    p = eig / eig.sum()
    return float(torch.exp(-(p * p.clamp(min=1e-12).log()).sum()))


def _ridge_accuracy(x: Tensor, y: Tensor, classes: int, ridge: float = 1e-2) -> float:
    """Held-out accuracy of a closed-form ridge one-vs-all linear probe
    (fit on the first half, scored on the second)."""
    x = torch.cat([x.float(), torch.ones(len(x), 1, device=x.device)], 1)
    half = len(x) // 2
    target = F.one_hot(y, classes).float()
    a = x[:half]
    w = torch.linalg.solve(a.T @ a + ridge * len(a) * torch.eye(a.shape[1], device=x.device), a.T @ target[:half])
    return float(((x[half:] @ w).argmax(-1) == y[half:]).float().mean())


def digit_targets(task: SumTask, tokens: Tensor, valid: Tensor) -> dict[str, Tensor]:
    """Masks over next-token targets (positions 1..T-1) for the written
    numbers of the completion: every digit of a written partial sum, the
    partial's units digit (the token before ``;``), and the answer's units
    digit (the token before ``</answer>``). The units digit is the one that
    needs the whole modular sum rather than a carry."""
    target, following = tokens[:, 1:], torch.cat([tokens[:, 2:], torch.full_like(tokens[:, :1], PAD)], 1)
    completion = valid[:, 1:].clone()
    completion[:, : task.prompt_length - 1] = False
    eq, semi = (target == EQ) & completion, (target == SEMI) & completion
    inside = (eq.long().cumsum(1) - semi.long().cumsum(1)) > 0
    digit = completion & (target < 10)
    return {"partial_digits": digit & inside, "partial_units": digit & (following == SEMI),
            "answer_units": digit & (following == END_ANSWER)}


def teacher_forced_digits(task: SumTask, predicted: Tensor, tokens: Tensor, valid: Tensor) -> dict[str, float]:
    """Accuracy of ``predicted`` (B, T-1) next tokens on ``digit_targets``."""
    hit = predicted == tokens[:, 1:]
    return {k: float(hit[m].float().mean()) for k, m in digit_targets(task, tokens, valid).items()}


def digit_geometry(x: Tensor, digits: Tensor) -> dict[str, float]:
    """Is ``x`` (N, k), one row per written units digit, laid out by value?
    Centroid per digit 0-9: correlation of centroid distances with |i - j|
    and with the circular (mod 10) distance, and separation = mean centroid
    distance / mean within-digit spread. A simplex has correlation ~0."""
    x = x.float()
    present = torch.stack([(digits == d).any() for d in range(10)])
    if not present.all():
        return {"numeric_corr": float("nan"), "circular_corr": float("nan"), "separation": float("nan")}
    cent = torch.stack([x[digits == d].mean(0) for d in range(10)])
    spread = torch.stack([(x[digits == d] - cent[d]).norm(dim=-1).mean() for d in range(10)]).mean()
    i = torch.arange(10, device=x.device)
    lin = (i[:, None] - i[None]).abs().float()
    off = ~torch.eye(10, dtype=torch.bool, device=x.device)
    dist = torch.cdist(cent, cent)[off]

    def corr(a: Tensor) -> float:
        return float(torch.corrcoef(torch.stack([dist, a[off]]))[0, 1])

    return {"numeric_corr": corr(lin), "circular_corr": corr(torch.minimum(lin, 10 - lin)),
            "separation": float(dist.mean() / spread.clamp(min=1e-12))}


def units_geometry(task: SumTask, tokens: Tensor, valid: Tensor, **streams: Tensor) -> dict[str, float]:
    """``digit_geometry`` at the written partials' units-digit targets for
    each named (B, T-1, k) stream aligned with next-token targets."""
    mask = digit_targets(task, tokens, valid)["partial_units"]
    digits = tokens[:, 1:][mask]
    return {f"geometry_{name}/{k}": v for name, x in streams.items()
            for k, v in digit_geometry(x[mask], digits).items()}


def noisy_digit_readout(decoder: Decoder, task: SumTask, tokens: Tensor, valid: Tensor, scales,
                        generator: torch.Generator, **streams: Tensor) -> dict[str, float]:
    """Decoding of the written partials' digits under exploration noise,
    z + s * eps, from each named (B, T-1, k) stream aligned with next-token
    targets: ``exact``, ``neighbour`` (off by one, the ordinal neighbour; a
    random wrong digit is a neighbour 20% of the time) and ``digit`` (still a
    digit). Whether noise in the action space moves the decoded number
    gradually is what makes latent exploration graded."""
    mask = digit_targets(task, tokens, valid)["partial_digits"]
    digits = tokens[:, 1:][mask]
    out = {}
    for name, x in streams.items():
        x = x[mask].float()
        for scale in scales:
            read = decoder(x + scale * torch.randn(x.shape, generator=generator, device=x.device)).argmax(-1)
            is_digit = read < DIGITS
            key = f"noisy_{name}_s{scale:g}"
            out[f"{key}/exact"] = float((read == digits).float().mean())
            out[f"{key}/neighbour"] = float((is_digit & ((read - digits).abs() == 1)).float().mean())
            out[f"{key}/digit"] = float(is_digit.float().mean())
    return out


@torch.no_grad()
def running_sum_probe(model: LatentModel, task: SumTask, numbers: Tensor) -> dict[str, float]:
    """Does the latent stream carry the silent running sum? Linear probes for
    the running sum's units digit at think-span positions where it is not
    written, from the predictor's teacher-forced next latents mu_t (what the
    actor would emit) against the encoder latents e_t (token identity only)
    and the hidden state (what P computes internally)."""
    with torch.autocast(numbers.device.type, enabled=False):
        tokens, valid = task.build(numbers)
        e = model.encode(tokens)
        mu, h = model.predict(e)
        sums = numbers.long().cumsum(-1)
        # Terms opened so far at each position: count PLUS tokens after the
        # prompt (the first segment's leading a1 counts as term 0).
        plen = task.prompt_length
        completion = torch.zeros_like(valid)
        completion[:, plen:] = valid[:, plen:]
        opened = ((tokens == PLUS) & completion).long().cumsum(1).clamp(max=task.terms - 1)
        running = sums.gather(1, opened) % 10
        after_eq = torch.zeros_like(valid)
        eq = (tokens == EQ) & completion
        for shift in range(1, 5):  # the written partial's digits follow EQ
            after_eq[:, shift:] |= eq[:, :-shift]
        think_end = (tokens == END_THINK).long().cumsum(1) > 0
        silent = completion & ~after_eq & ~think_end
        out = {}
        for name, x in (("encoder", e), ("predicted", mu), ("hidden", h)):
            out[f"probe_running_units/{name}"] = _ridge_accuracy(x[silent], running[silent], 10)
        return out


@torch.no_grad()
def readout_accuracy(model: LatentModel, decoder: Decoder, task: SumTask, numbers: Tensor,
                     corrupt_rate: float, seed: int) -> dict[str, float]:
    """Decoder fidelity on encoder latents of (optionally corrupted) traces,
    and on teacher-forced predictions mu_t against token_{t+1} over the
    completion."""
    tokens, valid = task.build(numbers)
    if corrupt_rate:
        tokens = corrupt(tokens, valid, corrupt_rate, torch.Generator(device=tokens.device).manual_seed(seed))
    e = model.encode(tokens)
    read = decoder(e.float()).argmax(-1)
    mu, _ = model.predict(e)
    nxt = decoder(mu[:, :-1].float()).argmax(-1)
    completion = valid.clone()
    completion[:, : task.prompt_length] = False
    return {"encoder": float((read == tokens)[valid].float().mean()),
            "encoder_completion": float((read == tokens)[completion].float().mean()),
            "predicted_next": float((nxt == tokens[:, 1:])[completion[:, 1:]].float().mean()),
            **{f"predicted_{k}": v for k, v in teacher_forced_digits(task, nxt, tokens, valid).items()}}


def decoded_panels(model: LatentModel, decoder: nn.Module, task: SumTask, numbers: Tensor, out: dict[str, float], *,
                   e_tr: Tensor, mu_tr: Tensor, scales, seed: int, group: int, group_prompts: int, samples: int,
                   prefix: str = "") -> list[dict]:
    """Every bench panel that goes through a decoder, written into ``out``
    under ``prefix``: noisy digit readout, readout fidelity, mean free run
    with re-encode consistency, and noisy free runs. Returns sample rows."""
    device = numbers.device
    traces, trace_valid = task.build(numbers)
    metrics = noisy_digit_readout(decoder, task, traces, trace_valid, (0.1, 0.2, 0.4, 0.8),
                                  torch.Generator(device=device).manual_seed(seed + 4),
                                  encoder=e_tr[:, 1:], predicted=mu_tr[:, :-1])
    for name, rate in (("clean", 0.0), ("corrupt", 0.1)):
        for k, v in readout_accuracy(model, decoder, task, numbers, rate, seed + 2).items():
            metrics[f"readout_{name}/{k}"] = v

    mean = rollout(model, decoder, task, numbers)
    for k, v in _parse_stats(task, mean.tokens, numbers).items():
        metrics[f"free_mean/{k}"] = v
    metrics["free_mean/length"] = float(mean.valid.sum(1).float().mean())
    # Re-encode consistency: is the latent stream the encoding of the
    # text it decodes to?
    text = torch.cat([traces[:, : task.prompt_length], mean.tokens], 1)
    again = model.encode(text)[:, task.prompt_length :].float()
    m = mean.valid
    metrics["reencode/relative_mse"] = float((mean.latents - again).square().sum(-1)[m].mean()
                                             / again.square().sum(-1)[m].mean())
    metrics["reencode/token_agreement"] = float((decoder(again).argmax(-1) == mean.tokens)[m].float().mean())
    rows = [{"panel": f"{prefix}free_mean", "target": int(numbers[i].sum()), "reward": float(mean.rewards[i]),
             "text": render(mean.tokens[i].tolist())} for i in range(min(samples, len(numbers)))]
    # Token bottleneck: the same run fed the encoding of its decoded text.
    tight = rollout(model, decoder, task, numbers, bottleneck=True)
    for k, v in _parse_stats(task, tight.tokens, numbers).items():
        metrics[f"free_bottleneck/{k}"] = v
    metrics["free_bottleneck/gap"] = metrics["free_mean/accuracy"] - metrics["free_bottleneck/accuracy"]

    prompts = numbers[:group_prompts].repeat_interleave(group, 0)
    for scale in scales:
        run = rollout(model, decoder, task, prompts, noise_scale=scale,
                      generator=torch.Generator(device=device).manual_seed(seed + 3))
        for k, v in mixed_groups(task, run.rewards, group).items():
            metrics[f"free_s{scale:g}/{k}"] = v
        metrics[f"free_s{scale:g}/valid"] = _parse_stats(task, run.tokens, prompts)["valid"]
        rows.append({"panel": f"{prefix}free_s{scale:g}", "target": int(prompts[0].sum()),
                     "reward": float(run.rewards[0]), "text": render(run.tokens[0].tolist())})
    out.update({prefix + k: v for k, v in metrics.items()})
    return rows


@torch.no_grad()
def latent_bench(model: LatentModel, decoder: Decoder, task: SumTask, corpus: Corpus, *, size: int = 1024,
                 group: int = 8, group_prompts: int = 256, scales=(0.1, 0.2, 0.4), seed: int = 0,
                 samples: int = 4) -> tuple[dict[str, float], list[dict]]:
    """Every metric needs eval mode; BN parity briefly runs train mode on a
    snapshot of the running statistics and restores them."""
    device = next(model.parameters()).device
    model.eval()
    decoder.eval()
    out: dict[str, float] = {}
    gen = torch.Generator(device=device).manual_seed(seed)
    tokens, valid, is_trace = corpus.batch(size, gen, heldout=True)
    with torch.autocast("cuda", torch.bfloat16, enabled=device.type == "cuda"):
        held = model.loss(tokens, valid)
        for k, v in held.items():
            if v.dim() == 0:
                out[f"heldout/{k}"] = float(v)
        buffers = {k: b.clone() for k, b in model.named_buffers()}
        model.train()
        with torch.random.fork_rng(devices=[device] if device.type == "cuda" else []):
            torch.manual_seed(seed)
            train_mode = model.loss(tokens, valid)
        model.eval()
        for k, b in model.named_buffers():
            b.copy_(buffers[k])
        out["bn_parity/pred_train_mode"] = float(train_mode["pred_tf"])
        out["bn_parity/pred_eval_mode"] = float(held["pred_tf"])

        e = held["latents"]
        trace_valid = valid & is_trace[:, None]
        out["latent/effective_rank"] = effective_rank(e[trace_valid])
        out["latent/effective_rank_general"] = effective_rank(e[valid & ~is_trace[:, None]])

        numbers = panel(task, size, seed + 1, device)
        out.update(running_sum_probe(model, task, numbers))
        traces, trace_valid = task.build(numbers)
        e_tr = model.encode(traces)
        mu_tr, h_tr = model.predict(e_tr)
        out.update(units_geometry(task, traces, trace_valid, target=e_tr[:, 1:], predicted=mu_tr[:, :-1],
                                  hidden=h_tr[:, :-1]))
        rows = decoded_panels(model, decoder, task, numbers, out, e_tr=e_tr, mu_tr=mu_tr, scales=scales, seed=seed,
                              group=group, group_prompts=group_prompts, samples=samples)
        if model.cfg.anchor == "prototype":
            rows += decoded_panels(model, PrototypeDecoder(model.prototypes).eval(), task, numbers, out, e_tr=e_tr,
                                   mu_tr=mu_tr, scales=scales, seed=seed, group=group, group_prompts=group_prompts,
                                   samples=samples, prefix="proto_")
    return out, rows


@torch.no_grad()
def token_bench(lm: TokenLM, task: SumTask, corpus: Corpus, *, size: int = 1024, group: int = 8,
                group_prompts: int = 256, seed: int = 0, samples: int = 4) -> tuple[dict[str, float], list[dict]]:
    device = next(lm.parameters()).device
    lm.eval()
    out: dict[str, float] = {}
    gen = torch.Generator(device=device).manual_seed(seed)
    tokens, valid, is_trace = corpus.batch(size, gen, heldout=True)
    with torch.autocast("cuda", torch.bfloat16, enabled=device.type == "cuda"):
        out["heldout/ce"] = float(lm.loss(tokens, valid)["ce"])
        logits = lm(tokens[:, :-1]).float()
        ce = F.cross_entropy(logits.transpose(1, 2), tokens[:, 1:], reduction="none")
        completion = valid[:, 1:] & is_trace[:, None]
        completion[:, : task.prompt_length - 1] = False
        out["heldout/ce_completion"] = float(ce[completion].mean())
        numbers = panel(task, size, seed + 1, device)
        traces, trace_valid = task.build(numbers)
        hidden = lm.body(lm.embed(traces[:, :-1]))
        predicted = (hidden @ lm.embed.weight.T).argmax(-1)
        out.update(units_geometry(task, traces, trace_valid, hidden=hidden))
        for k, v in teacher_forced_digits(task, predicted, traces, trace_valid).items():
            out[f"teacher_forced/{k}"] = v
        greedy, rewards = token_rollout(lm, task, numbers, temperature=0)
        for k, v in _parse_stats(task, greedy, numbers).items():
            out[f"greedy/{k}"] = v
        rows = [{"panel": "greedy", "target": int(numbers[i].sum()), "reward": float(rewards[i]),
                 "text": render(greedy[i].tolist())}
                for i in range(min(samples, size))]
        prompts = numbers[:group_prompts].repeat_interleave(group, 0)
        sampled, rewards = token_rollout(lm, task, prompts, temperature=1.0,
                                         generator=torch.Generator(device=device).manual_seed(seed + 3))
        for k, v in mixed_groups(task, rewards, group).items():
            out[f"sampled_t1/{k}"] = v
        out["sampled_t1/valid"] = _parse_stats(task, sampled, prompts)["valid"]
    return out, rows

