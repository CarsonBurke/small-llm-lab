"""Predeclared paired interventions on a frozen actor and historical critic.

Only latent inputs receive derivatives. There are no optimizers or parameter
updates. Gaussian fields are materialized before interventions, so termination,
scenario order and batching cannot change common random numbers.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
import time
from contextlib import contextmanager
from pathlib import Path

import torch
from torch import nn

from .critic import CODECS, Critic, event_support_reason
from .env import TextEnv, load_pretrained
from .frozen_paths import recorded_path
from .gate import load_grader, own_wrong, select_wrong
from .model import padded_layout
from .runs import load_parent, main_checkout, sha256_file, source_hashes
from .sft_onepass import CompiledRolloutActor, question_id
from .text import parse_answer


@contextmanager
def critic_precision():
    """Use IEEE float32 for critic forward/VJP, restoring actor TF32 mode.

    Cache/full gradient parity must pass its original bounds. This context
    changes critic arithmetic rather than weakening that numerical check.
    """
    previous = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32 = previous


def stream_seed(seed: int, prefix_id: str, stream: str) -> int:
    payload = f"frozen_diagnostic/v1:{seed}:{prefix_id}:{stream}".encode()
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big") & ((1 << 63) - 1)


def tensor_digest(value: torch.Tensor) -> str:
    value = value.detach().cpu().contiguous()
    identity = f"{value.dtype}:{tuple(value.shape)}:".encode()
    return hashlib.sha256(identity + value.numpy().tobytes()).hexdigest()


def state_digest(module) -> str:
    digest = hashlib.sha256()
    for name, value in sorted(module.state_dict().items()):
        digest.update(name.encode())
        digest.update(tensor_digest(value).encode())
    return digest.hexdigest()


def make_noise(seed: int, prefix_id: str, stream: str, shape, device):
    identity = stream_seed(seed, prefix_id, stream)
    generator = torch.Generator(device=device).manual_seed(identity)
    noise = torch.randn(*shape, device=device, generator=generator)
    return noise, {"seed": identity, "stream": stream, "shape": list(shape),
                   "sha256": tensor_digest(noise)}


def conditions(radii, has_wrong=True):
    result = [{"direction": "baseline", "radius": 0.0, "sign": 0}]
    for direction in ("gold", "wrong", "random"):
        if direction == "wrong" and not has_wrong:
            continue
        for radius in radii:
            for sign in (-1, 1):
                result.append({"direction": direction, "radius": float(radius), "sign": sign})
    return result


def direction_summary(gradients):
    """Average raw gradients before normalization; split halves remain raw."""
    raw = gradients.mean(0)
    norm = float(raw.double().norm())
    unit = raw / norm if norm > 0 else torch.zeros_like(raw)
    split = gradients.shape[0] // 2
    first, second = gradients[:split].mean(0), gradients[split:].mean(0)
    return unit, {"vector": raw.cpu().tolist(), "norm": norm, "zero": norm == 0,
                  "split_half_norms": [float(first.double().norm()), float(second.double().norm())],
                  "split_half_cosine": cosine(first, second)}


def cosine(left, right):
    left, right = left.double(), right.double()
    denominator = float(left.norm() * right.norm())
    return float(left @ right) / denominator if denominator > 0 else None


def boundary_distances(actions, direction, prototypes):
    """Ideal linear-logit first crossing along a ray, as a geometric diagnostic.

    Observed decoder tokens are authoritative: TF32 matmul/reduction rounding
    means this mathematical boundary is not an implemented-crossing certificate.
    """
    logits = actions @ prototypes.T - 0.5 * prototypes.square().sum(-1)
    token = logits.argmax(-1)
    slope = direction @ prototypes.T
    slope = slope.expand(actions.shape[0], -1)
    own = logits.gather(1, token[:, None])
    delta_slope = slope - slope.gather(1, token[:, None])
    distances = torch.where(delta_slope > 0, (own - logits) / delta_slope,
                            torch.full_like(logits, float("inf")))
    return distances.min(-1).values


def repeat_caches(caches, rows):
    return [{name: value.expand(rows, *value.shape[1:]) for name, value in cache.items()}
            for cache in caches]


def pad_rows(value, rows):
    if not 0 < value.shape[0] <= rows:
        raise ValueError("real rows must fit the fixed neural batch")
    return torch.cat([value, value[:1].expand(rows-value.shape[0], *value.shape[1:])], 0)


def goal_gradients(probability, live, retained):
    """Two goal derivatives in one VJP, on independent copies of each action.

    Compiled donated buffers permit one backward per forward. The first
    retained rows query gold; the next retained rows query the wrong event.
    Each row has an independent input leaf, so their gradients cannot mix.
    """
    if probability.shape[-1] != 2 or 2*retained > len(live):
        raise ValueError("two independent goal copies must fit the fixed batch")
    objective = probability[:retained, 0].sum() + probability[retained:2*retained, 1].sum()
    derivative = torch.autograd.grad(objective, live, retain_graph=False)[0]
    return [derivative[:retained].detach(), derivative[retained:2*retained].detach()]


class CriticStep(nn.Module):
    def __init__(self, critic):
        super().__init__()
        self.critic = critic

    def forward(self, z, caches, positions, mask):
        return self.critic.trunk(self.critic.inp(z), caches=caches, positions=positions, mask=mask)


class CriticQuery(nn.Module):
    def __init__(self, critic):
        super().__init__()
        self.critic = critic

    def forward(self, action, caches, positions, mask, targets):
        h = self.critic.trunk(self.critic.inp(action[:, None]), caches=caches,
                              positions=positions, mask=mask)[:, 0]
        return self.critic.log_prob(h[:, None], targets[None])


class CriticFullQuery(nn.Module):
    def __init__(self, critic):
        super().__init__()
        self.critic = critic

    def forward(self, z, valid, targets):
        h = self.critic(z, valid)[:, -1]
        return self.critic.log_prob(h[:, None], targets[None])


class FrozenEngine:
    def __init__(self, actor, decoder, critic, env, scale, max_rows):
        self.actor, self.decoder, self.critic, self.env, self.scale = actor, decoder, critic, env, scale
        self.max_rows = max_rows
        self.rollout_actor = CompiledRolloutActor(actor, "latent")
        self.critic_step = torch.compile(CriticStep(critic), fullgraph=True, dynamic=True)
        self.critic_query = torch.compile(CriticQuery(critic), fullgraph=True, dynamic=True)
        self.critic_full = torch.compile(CriticFullQuery(critic), fullgraph=True, dynamic=True)
        self.decode = torch.compile(decoder, fullgraph=True, dynamic=True)
        self.device = next(actor.parameters()).device

    def prepare(self, prompt_latents, prompt_valid, past, past_tokens):
        history = torch.cat([prompt_latents, past], 1)
        valid = torch.cat([prompt_valid, torch.ones(past.shape[:2], device=self.device, dtype=torch.bool)], 1)
        positions, mask = padded_layout(valid, self.actor.cfg.max_len)
        caches = self.actor.new_caches()
        with torch.no_grad():
            mean = self.rollout_actor.predict(history, caches=caches, positions=positions, mask=mask)[0][:, -1]
        critic_caches = [{} for _ in self.critic.trunk.blocks]
        # All critic neural calls use grad mode and grad-enabled latent inputs.
        with critic_precision(), torch.enable_grad():
            features = self.critic_step(history.detach().requires_grad_(True), critic_caches, positions, mask)
        del features
        return {"history": history.detach(), "valid": valid, "mean": mean.detach()[0].float(),
                "actor_caches": [{k: v.detach() for k, v in c.items()} for c in caches],
                "critic_caches": [{k: v.detach() for k, v in c.items()} for c in critic_caches],
                "past_tokens": list(past_tokens), "t": past.shape[1],
                "prompt_length": int(prompt_valid.sum()), "width": history.shape[1]}

    def query(self, state, actions, targets, gradients=False):
        retained = actions.shape[0]
        if gradients:
            if 2*retained > self.max_rows:
                raise ValueError("two independent goal copies exceed the fixed neural batch")
            actions = torch.cat([actions, actions])
        actions = pad_rows(actions, self.max_rows)
        rows = actions.shape[0]
        positions = torch.full((rows, 1), state["prompt_length"] + state["t"],
                               device=self.device, dtype=torch.long)
        valid = torch.cat([state["valid"], torch.ones(1, 1, device=self.device, dtype=torch.bool)], 1)
        mask = valid.expand(rows, -1)[:, None, None]
        with critic_precision(), torch.enable_grad():
            live = actions.detach().requires_grad_(True)
            logp = self.critic_query(live, repeat_caches(state["critic_caches"], rows), positions, mask, targets)
            probability = logp.exp()
            derivatives = None
            if gradients:
                derivatives = goal_gradients(probability, live, retained)
        return probability[:retained].detach(), logp[:retained].detach(), derivatives

    def parity(self, state, actions, targets):
        """Check cached current-action values/gradients against a full causal call."""
        actions = actions[:4]
        cached, cached_logp, cached_gradient = self.query(state, actions, targets, gradients=True)
        retained = len(actions)
        actions = pad_rows(torch.cat([actions, actions]), self.max_rows)
        rows = len(actions)
        with critic_precision(), torch.enable_grad():
            live = actions.detach().requires_grad_(True)
            z = torch.cat([state["history"].expand(rows, -1, -1), live[:, None]], 1)
            valid = torch.cat([state["valid"], torch.ones(1, 1, device=self.device, dtype=torch.bool)], 1)
            logp = self.critic_full(z, valid.expand(rows, -1), targets)
            probability = logp.exp()
            gradient = goal_gradients(probability, live, retained)
        torch.testing.assert_close(cached_logp, logp[:retained].detach(), atol=2e-3, rtol=2e-3)
        goal_metrics = []
        for left, right in zip(cached_gradient, gradient):
            torch.testing.assert_close(left, right, atol=2e-5, rtol=2e-3)
            norm = float(right.double().norm())
            relative = float((left-right).double().norm()) / norm if norm > 0 else None
            agreement = cosine(left.flatten(), right.flatten())
            if norm > 1e-10 and (relative > 0.02 or agreement is None or agreement < 0.99):
                raise RuntimeError("cached critic gradient direction does not reproduce full conditioning")
            goal_metrics.append({"full_norm": norm, "cached_norm": float(left.double().norm()),
                                 "relative_error": relative, "cosine": agreement, "tiny": norm <= 1e-10})
        return {"max_log_probability_error": float((cached_logp - logp[:retained].detach()).abs().max()),
                "max_probability_error": float((cached - probability[:retained].detach()).abs().max()),
                "max_gradient_error": max(float((a-b).abs().max()) for a, b in zip(cached_gradient, gradient)),
                "gradient_goals": goal_metrics}

    @torch.no_grad()
    def continue_actions(self, state, current, noise, gold):
        retained = len(current)
        current, noise = pad_rows(current, self.max_rows), pad_rows(noise, self.max_rows)
        rows = len(current)
        t = state["t"]
        maximum = min(self.env.max_answer, self.actor.cfg.max_len - state["prompt_length"])
        if not 0 <= t < maximum:
            raise ValueError("current action is outside the rollout horizon")
        caches = repeat_caches(state["actor_caches"], rows)
        valid_keys = state["valid"].expand(rows, -1)
        output = torch.full((rows, maximum), self.env.vocab.pad, device=self.device, dtype=torch.long)
        if t:
            output[:, :t] = torch.tensor(state["past_tokens"], device=self.device)
        done = torch.zeros(rows, device=self.device, dtype=torch.bool)
        action = current
        for j in range(t, maximum):
            token = self.decode(action).argmax(-1)
            output[:, j] = torch.where(done, self.env.vocab.pad, token)
            done |= (token == self.env.vocab.end_answer)
            if j + 1 == maximum or bool(done.all()):
                break
            valid_keys = torch.cat([valid_keys, torch.ones(rows, 1, device=self.device, dtype=torch.bool)], 1)
            positions = torch.full((rows, 1), state["prompt_length"] + j,
                                   device=self.device, dtype=torch.long)
            mean = self.rollout_actor.predict(action[:, None], caches=caches, positions=positions,
                                               mask=valid_keys[:, None, None])[0][:, 0].float()
            action = mean + self.scale * noise[:, j + 1]
        answers = [parse_answer(self.env.vocab, tokens) for tokens in output[:retained].cpu().tolist()]
        return {"answers": answers, "outcomes_gold": [int(answer == gold) for answer in answers],
                "current_tokens": output[:retained, t].cpu().tolist()}


def json_write(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def validate_protocol(protocol):
    if protocol["schema"] != "latent_jepa_frozen_diagnostic/v1":
        raise ValueError("unknown protocol schema")
    if protocol["training"] != {"actor_updates": 0, "critic_updates": 0, "sft_updates": 0,
                                "training_data_passes": 0, "learned_v": False, "optimizer": None}:
        raise ValueError("diagnostic cannot contain training")
    if protocol["continuations"] != protocol["measurement_continuations"]:
        raise ValueError("ambiguous continuation count")
    if protocol["families"] != ["action", "mean"] or protocol["directions"] != ["gold", "wrong", "random"]:
        raise ValueError("unexpected families or directions")
    if (protocol["precision"] != "actor_fp32_tf32_critic_fp32_ieee" or protocol["max_batch_rows"] < 2*protocol["continuations"]
            or protocol["max_batch_rows"] < 2*protocol["selection_continuations"]
            or protocol["max_batch_rows"] < 4*protocol["direction_samples"]
            or protocol["max_batch_rows"] % protocol["continuations"]):
        raise ValueError("invalid precision/batching contract")
    if len(set(protocol["radii"])) != len(protocol["radii"]) or any(r <= 0 for r in protocol["radii"]):
        raise ValueError("radii must be distinct and positive")
    if protocol["primary_radius"] not in protocol["radii"]:
        raise ValueError("primary radius must be measured")
    if (protocol["measurement_continuations"] <= 0 or protocol["selection_continuations"] <= 0
            or protocol["direction_samples"] < 2 or protocol["direction_samples"] % 2
            or protocol["panel_prompts"] <= 0 or protocol["scale"] <= 0
            or not 0 < protocol["protocol_seconds"] <= 900):
        raise ValueError("invalid sample counts, scale or evaluation budget")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    args = parser.parse_args(argv)
    if sha256_file(args.protocol) != args.protocol_sha256:
        raise SystemExit("protocol digest mismatch")
    protocol = json.loads(args.protocol.read_text())
    validate_protocol(protocol)
    if "source_snapshot" not in protocol:
        raise SystemExit("protocol must bind a fixed source snapshot")
    snapshot_path = recorded_path(protocol["source_snapshot"]["path"])
    snapshot_manifest = snapshot_path / "snapshot.json" if snapshot_path.is_dir() else snapshot_path
    if sha256_file(snapshot_manifest) != protocol["source_snapshot"]["manifest_sha256"]:
        raise SystemExit("source snapshot manifest digest mismatch")
    snapshot_files = json.loads(snapshot_manifest.read_text())["sha256"]
    for relative, digest in snapshot_files.items():
        if sha256_file(snapshot_manifest.parent / relative) != digest:
            raise SystemExit(f"source snapshot file changed: {relative}")
    if not torch.cuda.is_available():
        raise SystemExit("diagnostic requires CUDA; no CPU fallback")
    started = time.monotonic()
    def budget():
        if time.monotonic() - started > protocol["protocol_seconds"]:
            raise RuntimeError("predeclared evaluation time budget exceeded; no complete result")
    directory = Path(protocol["run_dir"]).resolve()
    root = (main_checkout() / "postraining" / "runs").resolve()
    if not directory.is_relative_to(root) or directory.exists():
        raise SystemExit("output must be a fresh canonical run directory")
    original = protocol["original_gate"]
    if sha256_file(Path(original["path"])) != original["sha256"] or json.loads(Path(original["path"]).read_text())["pass"]:
        raise SystemExit("original failed gate identity changed")
    torch.manual_seed(protocol["seed"])
    torch.backends.cuda.matmul.allow_tf32 = True
    torch._dynamo.config.suppress_errors = False
    device = torch.device("cuda")
    pretrained = load_pretrained(Path(protocol["pretrain"]), device, arm="latent")
    saved, critic_sha = load_parent(Path(protocol["critic"]))
    if pretrained.digest != protocol["pretrain_sha256"] or critic_sha != protocol["critic_sha256"]:
        raise SystemExit("parent digest mismatch")
    actor, env = pretrained.model.eval().requires_grad_(False), pretrained.env
    if not isinstance(env, TextEnv) or env.max_answer != protocol["max_answer"]:
        raise SystemExit("diagnostic requires the recorded text environment")
    decoder, decoder_parent = load_grader(None, actor, device)
    if saved["contract"]["parents"] != {"pretrain": pretrained.digest, "decoder": decoder_parent} or saved["gate"]["pass"]:
        raise SystemExit("critic lineage or historical failed decision mismatch")
    critic = Critic(actor.cfg, saved["hidden"], CODECS[saved["codec"]]).to(device)
    critic.load_state_dict(saved["critic"])
    critic.eval().requires_grad_(False)
    before = {"actor": state_digest(actor), "critic": state_digest(critic), "decoder": state_digest(decoder)}
    directory.mkdir()
    (directory / "source").mkdir()
    (directory / "bank").mkdir()
    for source in Path(__file__).parent.glob("*.py"):
        shutil.copy2(source, directory / "source" / source.name)
    shutil.copy2(args.protocol, directory / "protocol.json")
    manifest = {"schema": protocol["schema"], "protocol": protocol, "protocol_sha256": args.protocol_sha256,
                "parents": {"pretrain": pretrained.digest, "critic": critic_sha}, "sources": source_hashes(),
                "torch": torch.__version__, "device": torch.cuda.get_device_name(),
                "completion_marker": "completion.json", "original_gate": original,
                "actual_grammar_sha256": tensor_digest(critic.grammar)}
    json_write(directory / "manifest.json", manifest)
    engine = FrozenEngine(actor, decoder, critic, env, protocol["scale"], protocol["max_batch_rows"])
    population = protocol["population"]
    panel = env.panel(protocol["panel_prompts"], population["panel_seed"])
    generator = torch.Generator(device=device).manual_seed(protocol["seed"] + 12)
    fallback = env.wrong(panel, generator)
    with torch.no_grad():
        base = env.rollout(engine.rollout_actor, engine.decode, panel, noise_scale=protocol["scale"],
                           generator=torch.Generator(device=device).manual_seed(population["base_seed"]))
    positions = env.role_positions(base, generator)
    base_tokens, base_valid = base.tokens.cpu().tolist(), base.valid.cpu().tolist()
    role_positions = {role: indices.cpu().tolist() for role, indices in positions.items()}
    with open(directory / "panel_base.jsonl", "w") as stream:
        for row in range(len(panel)):
            stream.write(json.dumps({"prompt": row, "id": question_id(panel.questions[row]),
                                    "question": panel.questions[row], "module": panel.modules[row],
                                    "gold": panel.answers[row], "base_tokens": base_tokens[row],
                                    "base_valid": base_valid[row],
                                    "role_positions": {role: values[row] for role, values in role_positions.items()}}) + "\n")
    torch.save({"prompt_latents": base.prompt_latents.cpu(), "prompt_valid": base.prompt_valid.cpu(),
                "latents": base.latents.cpu(), "means": base.means.cpu(), "noise": base.noise.cpu(),
                "tokens": base.tokens.cpu(), "valid": base.valid.cpu(),
                "role_positions": role_positions}, directory / "base_bank.pt")
    allowed = torch.isfinite(critic.grammar).cpu().tolist()
    json_write(directory / "grammar.json", {"allowed": allowed, "codec": critic.codec.name,
                                            "sha256": tensor_digest(critic.grammar)})
    c, s, d = (protocol[k] for k in ("measurement_continuations", "selection_continuations", "direction_samples"))
    k, maximum = actor.cfg.latent_dim, env.max_answer
    record_count, prefix_count = 0, 0
    parity = {}
    coupling = {"checks": 0, "maximum_critic_logp_difference": 0.0,
                "binary_and_token_and_answer_equality": True}
    with open(directory / "prefixes.jsonl", "w") as prefixes, open(directory / "records.jsonl", "w") as records:
        for role in env.roles:
            for prompt, current_slot in enumerate(positions[role].cpu().tolist()):
                if current_slot < 0:
                    continue
                budget()
                t = int(current_slot)
                prefix_id = f"p{prompt:03d}_{role}_t{t}"
                past_tokens = base.tokens[prompt, :t].cpu().tolist()
                state = engine.prepare(base.prompt_latents[prompt:prompt+1], base.prompt_valid[prompt:prompt+1],
                                       base.latents[prompt:prompt+1, :t], past_tokens)
                gold = panel.answers[prompt]
                remaining = env.remaining_steps(panel, prompt, past_tokens, actor.cfg.max_len)
                selection, selection_identity = make_noise(protocol["seed"], prefix_id, "selection", (s, maximum, k), device)
                measurement, measurement_identity = make_noise(protocol["seed"], prefix_id, "measurement", (c, maximum, k), device)
                direction_noise, direction_identity = make_noise(protocol["seed"], prefix_id, "direction", (d, k), device)
                random_noise, random_identity = make_noise(protocol["seed"], prefix_id, "random", (k,), device)
                z0 = base.latents[prompt, t].float()
                selection_mean = state["mean"][None] + protocol["scale"] * selection[:, t]
                selected = engine.continue_actions(state, torch.cat([selection_mean, z0[None].expand(s, -1)]),
                                                   selection.repeat(2, 1, 1), gold)
                selected_mean = {name: values[:s] for name, values in selected.items()}
                selected_action = {name: values[s:] for name, values in selected.items()}
                def reason(answer):
                    result = env.target_reason(answer, past_tokens, remaining)
                    return result or event_support_reason(env.encode([answer], "cpu")[0].tolist(), allowed)
                gold_symbols = env.encode([gold], "cpu")[0].tolist()
                if event_support_reason(gold_symbols, allowed):
                    raise RuntimeError("gold event unsupported by loaded historical grammar")
                chosen = select_wrong(selected_mean["answers"], gold, fallback[prompt], reason)
                wrong = chosen["answer"]
                legacy_wrong = own_wrong(selected_action["answers"], gold, fallback[prompt])
                legacy_has_own = any(a is not None and a != gold for a in selected_action["answers"])
                targets = env.encode([gold, wrong if wrong is not None else gold], device)
                gradient_actions = {"action": z0[None].expand(d, -1),
                                    "mean": state["mean"][None] + protocol["scale"] * direction_noise}
                units, summaries, gradient_values = {}, {}, {}
                probabilities, _, all_gradients = engine.query(state, torch.cat(list(gradient_actions.values())),
                                                               targets, gradients=True)
                direction_probabilities = {}
                for family_index, family in enumerate(gradient_actions):
                    sl = slice(family_index*d, (family_index+1)*d)
                    gradients = [values[sl] for values in all_gradients]
                    direction_probabilities[family] = {"gold": float(probabilities[sl, 0].mean()),
                                                       "wrong": float(probabilities[sl, 1].mean()) if wrong is not None else None}
                    units[family], summaries[family], gradient_values[family] = {}, {}, {}
                    for index, name in enumerate(("gold", "wrong")):
                        if name == "wrong" and wrong is None:
                            continue
                        unit, summary = direction_summary(gradients[index])
                        units[family][name], summaries[family][name] = unit, summary
                        gradient_values[family][name] = gradients[index].mean(0)
                    random_unit = random_noise / random_noise.norm()
                    units[family]["random"] = random_unit
                    summaries[family]["random"] = {"vector": random_unit.cpu().tolist(), "norm": 1.0, "zero": False}
                if role not in parity:
                    parity[role] = engine.parity(state, gradient_actions["mean"], targets)
                    first = next(iter(parity.values()))
                    json_write(directory / "critic_cache_parity.json", {**first, "by_role": parity})
                bank_path = f"bank/{prefix_id}.pt"
                torch.save({"history": state["history"].cpu(), "history_valid": state["valid"].cpu(),
                            "mean": state["mean"].cpu(), "original_mean": base.means[prompt, t].cpu(),
                            "z0": z0.cpu(), "selection": selection.cpu(), "measurement": measurement.cpu(),
                            "direction": direction_noise.cpu(), "past_tokens": past_tokens,
                            "identities": {"selection": selection_identity, "measurement": measurement_identity,
                                           "direction": direction_identity, "random": random_identity}}, directory / bank_path)
                prefix = {"prefix_id": prefix_id, "prompt": prompt, "role": role, "t": t,
                          "question": panel.questions[prompt], "gold": gold, "wrong": wrong,
                          "wrong_selection": chosen, "gold_codec_symbols": gold_symbols,
                          "wrong_codec_symbols": targets[1].cpu().tolist() if wrong is not None else None,
                          "legacy_action_own_wrong": legacy_wrong,
                          "legacy_action_wrong_source": "own" if legacy_has_own else "fallback" if legacy_wrong is not None else "abstain",
                          "legacy_action_own_wrong_support_reason": reason(legacy_wrong),
                          "fallback": {"answer": fallback[prompt], "support_reason": reason(fallback[prompt])},
                          "recoverable": env.target_reason(gold, past_tokens, remaining) is None,
                          "gold_support_reason": env.target_reason(gold, past_tokens, remaining),
                          "fixed_prefix_bytes_hex": env.prefix_bytes(past_tokens).hex() if env.prefix_bytes(past_tokens) is not None else None,
                          "remaining_answer_steps": remaining, "selection_action_gold": selected_action["outcomes_gold"],
                          "selection_mean_gold": selected_mean["outcomes_gold"],
                          "selection_action_answers": selected_action["answers"],
                          "selection_mean_answers": selected_mean["answers"],
                          "selection_action_wrong": [int(a == wrong) for a in selected_action["answers"]] if wrong is not None else None,
                          "selection_mean_wrong": [int(a == wrong) for a in selected_mean["answers"]] if wrong is not None else None,
                          "directions": summaries,
                          "direction_probability_means": direction_probabilities,
                          "gold_wrong_cosine": {family: cosine(values["gold"], values["wrong"])
                                                 if wrong is not None else None for family, values in gradient_values.items()},
                          "measurement_bank_sha256": measurement_identity["sha256"],
                          "selection_bank_sha256": selection_identity["sha256"],
                          "direction_bank_sha256": direction_identity["sha256"],
                          "noise_identities": {"selection": selection_identity, "measurement": measurement_identity,
                                               "direction": direction_identity, "random": random_identity},
                          "bank_path": bank_path, "bank_sha256": sha256_file(directory / bank_path),
                          "condition_plan": {"active_directions": ["gold", "wrong", "random"] if wrong is not None else ["gold", "random"],
                                             "unsupported_wrong": wrong is None,
                                             "skipped_wrong_conditions": 0 if wrong is not None else 4 * len(protocol["radii"]),
                                             "reason": chosen if wrong is None else None},
                          "mean_replay_error": float((state["mean"] - base.means[prompt, t]).norm())}
                boundary = {}
                prototype = decoder.prototypes.detach().float()
                for family in protocol["families"]:
                    origin = z0[None] if family == "action" else state["mean"][None] + protocol["scale"] * measurement[:, t]
                    boundary[family] = {}
                    for name, unit in units[family].items():
                        boundary[family][name] = {}
                        for sign in (-1, 1):
                            distances = boundary_distances(origin, sign * unit, prototype).cpu().tolist()
                            boundary[family][name][str(sign)] = [x if math.isfinite(x) else None for x in distances]
                prefix["decoder_boundary_distances"] = boundary
                prefixes.write(json.dumps(prefix, allow_nan=False) + "\n")
                prefixes.flush()
                for family in protocol["families"]:
                    grid = conditions(protocol["radii"], wrong is not None)
                    nonbaseline = grid[1:]
                    per_chunk = protocol["max_batch_rows"] // c - 1
                    baseline_reference = None
                    for start in range(0, len(nonbaseline), per_chunk):
                        budget()
                        chunk = [grid[0], *nonbaseline[start:start+per_chunk]]
                        origin = z0[None].expand(c, -1) if family == "action" else state["mean"][None] + protocol["scale"] * measurement[:, t]
                        actions = torch.cat([origin if item["direction"] == "baseline" else
                                             origin + item["sign"] * item["radius"] * units[family][item["direction"]]
                                             for item in chunk])
                        outcome = engine.continue_actions(state, actions, measurement.repeat(len(chunk), 1, 1), gold)
                        probability, logp, _ = engine.query(state, actions, targets)
                        probability, logp = probability.cpu(), logp.cpu()
                        anchor = {"answers": outcome["answers"][:c], "gold": outcome["outcomes_gold"][:c],
                                  "tokens": outcome["current_tokens"][:c], "logp": logp[:c]}
                        if baseline_reference is None:
                            baseline_reference = anchor
                        else:
                            for key in ("answers", "gold", "tokens"):
                                if anchor[key] != baseline_reference[key]:
                                    raise RuntimeError("common-noise baseline changed across scenario chunks")
                            difference = float((anchor["logp"] - baseline_reference["logp"]).abs().max())
                            coupling["maximum_critic_logp_difference"] = max(coupling["maximum_critic_logp_difference"], difference)
                            if difference > 1e-5:
                                raise RuntimeError("critic baseline changed across scenario chunks")
                            coupling["checks"] += 1
                        for index, item in enumerate(chunk):
                            if index == 0 and start > 0:
                                continue  # repeated anchor is a correctness check, not another outcome cell
                            sl = slice(index*c, (index+1)*c)
                            answers = outcome["answers"][sl]
                            name = item["direction"]
                            displacement = (actions[sl]-origin).double()
                            if name == "baseline":
                                signed_projection, orthogonal_error, step_error = 0.0, 0.0, 0.0
                            else:
                                unit = units[family][name].double()
                                projections = (displacement * unit).sum(-1)
                                signed_projection = float(projections.mean())
                                orthogonal_error = float((displacement-projections[:, None]*unit).norm(dim=-1).max())
                                step_error = float((displacement-item["sign"]*item["radius"]*unit).norm(dim=-1).max())
                                if step_error > 1e-5 or orthogonal_error > 1e-5:
                                    raise RuntimeError("actual action displacement violates signed intervention")
                            if not prefix["recoverable"] and any(outcome["outcomes_gold"][sl]):
                                raise RuntimeError("structurally unreachable gold answer was reached")
                            row = {"prefix_id": prefix_id, "prompt": prompt, "role": role, "t": t,
                                   "family": family, **item,
                                   "actual_step_norm": float(displacement.norm(dim=-1).mean()),
                                   "actual_signed_projection": signed_projection,
                                   "orthogonal_step_error": orthogonal_error,
                                   "requested_step_error": step_error,
                                   "zero_direction": summaries[family][name]["zero"] if name != "baseline" else True,
                                   "outcomes_gold": outcome["outcomes_gold"][sl],
                                   "outcomes_wrong": [int(a == wrong) for a in answers] if wrong is not None else None,
                                   "answers": answers, "current_tokens": outcome["current_tokens"][sl],
                                   "critic_gold": probability[sl, 0].tolist(),
                                   "critic_wrong": probability[sl, 1].tolist() if wrong is not None else None,
                                   "critic_other": (1-probability[sl].sum(1)).tolist() if wrong is not None else (1-probability[sl, 0]).tolist(),
                                   "logp_gold": logp[sl, 0].tolist(),
                                   "logp_wrong": logp[sl, 1].tolist() if wrong is not None else None,
                                   "measurement_bank_sha256": measurement_identity["sha256"]}
                            records.write(json.dumps(row, allow_nan=False) + "\n")
                            record_count += 1
                        records.flush()
                prefix_count += 1
                print(f"prefix {prefix_count} {prefix_id} records={record_count} elapsed={time.monotonic()-started:.1f}s", flush=True)
    after = {"actor": state_digest(actor), "critic": state_digest(critic), "decoder": state_digest(decoder)}
    if before != after or any(p.grad is not None for module in (actor, critic, decoder) for p in module.parameters()):
        raise RuntimeError("frozen model state or parameter gradients changed")
    if sha256_file(args.protocol) != args.protocol_sha256 or source_hashes() != manifest["sources"]:
        raise RuntimeError("protocol/source changed during evaluation")
    budget()
    json_write(directory / "coupling_checks.json", coupling)
    artifacts = {str(p.relative_to(directory)): sha256_file(p) for p in directory.rglob("*") if p.is_file()}
    json_write(directory / "completion.json", {"status": "complete", "prefix_count": prefix_count,
               "record_count": record_count, "optimizer_updates": 0, "model_before": before, "model_after": after,
               "elapsed_seconds": time.monotonic()-started, "artifacts": artifacts,
               "coupling_checks": coupling})
    print(f"complete prefixes={prefix_count} records={record_count}", flush=True)


if __name__ == "__main__":
    main()
