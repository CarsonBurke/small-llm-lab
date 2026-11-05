"""Deferred telemetry (``latent_jepa.telemetry``) reads bitwise what the
eager ``float(t)`` reads did, and the RL tag functions built on it equal
their eager originals (kept here as references) exactly."""

from __future__ import annotations

import math
import subprocess
import sys

import numpy as np
import pytest
import torch

from postraining.latent_jepa import vocab as V
from postraining.latent_jepa.rl import KL_QUANTILES, KL_SPIKE, adam_snrs, grad_norms, kl_spread_tags, masked_mean, rollout_tags
from postraining.latent_jepa.telemetry import HostReduce, read, resolve, to_device
from postraining.tests.test_latent_jepa_rl_policy import FakePrompts, fake_rollout


def test_resolve_reads_every_dtype_exactly_and_keeps_order():
    g = torch.Generator().manual_seed(0)
    x32, x64 = torch.randn(7, generator=g), torch.randn(7, generator=g, dtype=torch.float64)
    tags = {"plain": 0.25, "f32": x32.sum(), "f64": x64.mean(), "bf16": x32.bfloat16()[3], "bool": x32[0] > 0,
            "int": x32.argmax(), "count": 5,
            "reduce": HostReduce(tuple(x32.square()), lambda xs: math.sqrt(sum(xs))), "empty": HostReduce((), sum)}
    out = resolve(tags)
    assert list(out) == list(tags)
    assert out["plain"] == 0.25 and out["count"] == 5
    for k in ("f32", "f64", "bf16", "bool"):
        assert type(out[k]) is float and out[k] == float(tags[k])
    assert type(out["int"]) is int and out["int"] == int(tags["int"])
    assert out["reduce"] == math.sqrt(sum(float(v) for v in x32.square()))
    assert out["empty"] == 0


def test_read_rejects_non_scalars():
    with pytest.raises(ValueError, match="scalar"):
        read([torch.zeros(2)])


def test_to_device_is_identity_on_the_same_device():
    x = torch.arange(3)
    assert to_device(x, "cpu") is x


def eager_grad_norm(params):
    """``grad_norms``' original per-group read."""
    return math.sqrt(sum(float(p.grad.square().sum()) for p in params if p.grad is not None))


def eager_adam_snr(opt, params):
    """``rl.adam_snr`` as it was before deferral."""
    num, den = 0.0, 0
    b1, b2 = opt.param_groups[0]["betas"]
    for p in params:
        st = opt.state.get(p)
        if not st or "exp_avg" not in st:
            continue
        step = float(st["step"])
        m = st["exp_avg"] / (1 - b1 ** step)
        v = st["exp_avg_sq"] / (1 - b2 ** step)
        num += float((m.abs() / (v.sqrt() + 1e-12)).sum())
        den += p.numel()
    return num / max(den, 1)


def test_grad_norms_equal_and_adam_snrs_match_the_eager_reads():
    """grad_norms bitwise; adam_snrs (multi-tensor ops, float64 sums) within
    relative 1e-6, with parameters at different step counts and listed in
    several groups (or twice in one)."""
    from postraining.tests.test_latent_jepa_rl import latent_model

    model, _ = latent_model()
    params = list(model.predictor.parameters()) + list(model.mu_proj.parameters())
    unused = torch.nn.Parameter(torch.ones(3))  # never stepped: no Adam state, no gradient
    opt = torch.optim.AdamW([{"params": params}, {"params": [unused]}], lr=1e-3)
    g = torch.Generator().manual_seed(1)
    for step in range(3):
        for i, p in enumerate(params):
            p.grad = torch.randn(p.shape, generator=g) if step or i % 3 else None  # some miss the first step
        opt.step()
    assert {float(opt.state[p]["step"]) for p in params} == {2.0, 3.0}
    norms = resolve(grad_norms(model, None, "latent", {"extra": params[:3] + [unused]}))
    assert norms["grad/trunk"] == eager_grad_norm([p for m in ("predictor_in", "predictor")
                                                   for p in getattr(model, m).parameters()])
    assert norms["grad/extra"] == eager_grad_norm(params[:3] + [unused])
    lists = {"a": params, "b": params[:2] + [unused], "none": [unused], "twice": params[3:5] + params[3:4]}
    snr = resolve(adam_snrs(opt, lists))
    assert list(snr) == list(lists)
    for name, group in lists.items():
        assert snr[name] == pytest.approx(eager_adam_snr(opt, group), rel=1e-6, abs=0)
    assert snr["none"] == eager_adam_snr(opt, [unused]) == 0.0
    assert resolve(adam_snrs(opt, {"none": [unused]})) == {"none": 0.0}


def test_adam_snrs_chunks_give_each_parameter_the_same_sum(monkeypatch):
    """Bounding the temporaries (``SNR_CHUNK``) changes no value: each
    parameter's sum is its own reduction."""
    from postraining.latent_jepa import rl
    from postraining.tests.test_latent_jepa_rl import latent_model

    params = list(latent_model()[0].parameters())
    opt = torch.optim.AdamW(params, lr=1e-3)
    g = torch.Generator().manual_seed(3)
    for p in params:
        p.grad = torch.randn(p.shape, generator=g)
    opt.step()
    whole = resolve(adam_snrs(opt, {"all": params, "half": params[1::2]}))
    monkeypatch.setattr(rl, "SNR_CHUNK", 1000)
    assert len(rl._numel_chunks(params, 1000)) > 2
    assert resolve(adam_snrs(opt, {"all": params, "half": params[1::2]})) == whole


def eager_rollout_tags(ro, prompts, end_answer):
    """``rl.rollout_tags`` as it was before deferral."""
    group = ro.group
    rewards = ro.rewards.float()
    lengths = ro.valid.sum(1).float()
    ended = (ro.tokens == end_answer).any(1).float()
    parsed = torch.tensor([a is not None for a in ro.answers], dtype=torch.float32, device=rewards.device)

    def summary(rows):
        r, n = rewards[rows].view(-1, group), lengths[rows]
        mean = r.mean(1)
        return {"reward_mean": float(r.mean()), "exact_accuracy": float(r.mean()),
                "within_group_reward_std": float(r.std(1, unbiased=False).mean()),
                "mixed_group_fraction": float(((mean > 0) & (mean < 1)).float().mean()),
                "ended_fraction": float(ended[rows].mean()), "actions_per_trajectory": float(n.mean()),
                "length_reward_covariance": float(((n - n.mean()) * (rewards[rows] - rewards[rows].mean())).mean())}

    whole = summary(torch.arange(len(rewards), device=rewards.device))
    tags = {"reward/mean": whole["reward_mean"], "reward/exact_accuracy": whole["exact_accuracy"],
            "reward/within_group_std": whole["within_group_reward_std"],
            "reward/exact_within_group_std": whole["within_group_reward_std"],
            "reward/mixed_group_fraction": whole["mixed_group_fraction"],
            "reward/ended_fraction": whole["ended_fraction"],
            "reward/answer_format_fraction": float(parsed.mean()),
            "behavior/actions_per_trajectory": whole["actions_per_trajectory"],
            "behavior/length_reward_covariance": whole["length_reward_covariance"]}
    modules = np.repeat(np.array(prompts.modules), group)
    for module in sorted(set(prompts.modules)):
        rows = torch.from_numpy(np.flatnonzero(modules == module)).to(rewards.device)
        tags |= {f"source/{module}/{key}": value for key, value in summary(rows).items()}
    return tags


def assert_close_tags(new, eager, rel=1e-6, near_zero=1e-7):
    """Same keys in the same order; each value within ``rel`` of the eager
    read, or within ``near_zero`` absolute (a quantity near zero)."""
    assert list(new) == list(eager)
    for key, value in eager.items():
        assert type(new[key]) is float, key
        err = abs(new[key] - value)
        assert err <= rel * abs(value) or err <= near_zero, (key, new[key], value)


@pytest.mark.parametrize("prompts, group, scale", [
    (["c", "a", "b", "a", "c", "c"], 4, None),
    # The RL batch: 64 prompts x 16 over a dozen sources, slots to the 33-slot horizon, rewards E[R | z] with
    # exact 0 and 1 rows and whole groups of each (no-spread and solved groups).
    ([f"module_{i % 12:02d}" for i in (np.arange(64) * 7) % 64], 16, 33)])
def test_rollout_tags_match_the_eager_reads(prompts, group, scale):
    """The batched segment reductions (float64) against the eager per-source
    reads (float32): within relative 1e-6, or 1e-7 absolute near zero."""
    g = torch.Generator().manual_seed(2)
    prompts = FakePrompts(prompts)
    rows = group * len(prompts)
    hits = [int(x) for x in torch.randint(0, 2, (rows,), generator=g)]
    ro = fake_rollout(hits, [int(x) for x in torch.randint(1, scale or 6, (rows,), generator=g)], group=group)
    rewards = torch.rand(rows, generator=g)  # E[R | z]-like rewards
    if scale:
        rewards = torch.where(torch.rand(rows, generator=g) < 0.2, torch.randint(0, 2, (rows,), generator=g).float(),
                              rewards)
        rewards[:group], rewards[group:2 * group] = 0.0, 1.0
    ro.rewards = rewards
    assert_close_tags(resolve(rollout_tags(ro, prompts, V.END_ANSWER)), eager_rollout_tags(ro, prompts, V.END_ANSWER))


def test_horizon_stop_is_the_step_the_device_loop_reads_all_done():
    """``text.horizon_stop`` against the rollout loop's own recurrence:
    done |= (j + 1 >= horizon) | (last + j + 2 >= max_len), break at the
    last step or the first step with every row done."""
    from postraining.latent_jepa.text import horizon_stop

    rng = np.random.default_rng(3)
    for _ in range(500):
        rows, max_len = int(rng.integers(1, 9)), int(rng.integers(4, 40))
        last = rng.integers(0, max_len - 1, rows)  # room >= 1
        steps = min(int(rng.integers(1, 40)), int((max_len - 1 - last).max()))
        horizon = rng.integers(1, 45, rows)
        done = np.zeros(rows, dtype=bool)
        for j in range(steps):
            done |= (j + 1 >= horizon) | (last + j + 2 >= max_len)
            if j == steps - 1 or done.all():
                break
        assert horizon_stop(horizon.tolist(), last.tolist(), max_len, steps) == j


def eager_kl_spread_tags(terms):
    """``rl.kl_spread_tags`` as it was before its boolean indexes became one index read."""
    valid = terms["kl_valid"]
    if not valid.any():
        return {}
    parts = terms["kl_actions"]
    v = torch.stack([kl[valid].float() for kl in parts.values()])
    stats = torch.cat([torch.quantile(v, v.new_tensor(KL_QUANTILES), dim=1).T, v.amax(1, keepdim=True)], 1)
    out = {}
    for part, row in zip(parts, stats):
        out |= {f"kl/post_update_action{part}_p{round(100 * p)}": float(x) for p, x in zip(KL_QUANTILES, row)}
        out[f"kl/post_update_action{part}_max"] = float(row[-1])
    total = parts[""]
    out["kl/post_update_action_above_spike_fraction"] = float(masked_mean((total > KL_SPIKE).float(), valid))
    out["kl/post_update_action_max_column"] = int(total.masked_fill(~valid, -math.inf).amax(0).argmax())
    return out


@pytest.mark.parametrize("density", [0.0, 0.03, 0.6, 1.0])
def test_kl_spread_tags_equal_the_eager_reads_bitwise(density):
    g = torch.Generator().manual_seed(4)
    rows, cols = 37, 13
    valid = torch.rand(rows, cols, generator=g) < density
    # Non-contiguous parts, as the latent arm's padded decoder part and sliced KLs can be.
    parts = {"": torch.rand(cols, rows, generator=g).T * 0.06,
             "_mean_part": torch.rand(rows, cols, generator=g, dtype=torch.float64),
             "_decoder_part": torch.nn.functional.pad(torch.rand(rows, cols - 3, generator=g), (3, 0))}
    terms = {"kl_valid": valid, "kl_actions": parts}
    deferred, eager = resolve(kl_spread_tags(terms)), eager_kl_spread_tags(terms)
    assert list(deferred) == list(eager) and deferred == eager
    assert bool(eager) == bool(valid.any())


def test_answer_steps_rejects_a_rollout_without_steps():
    """The rollouts trim to the last step's width on the host, so zero steps fail up front."""
    from postraining.latent_jepa.text import _answer_steps

    assert _answer_steps([3, 5], 8, 10) == 5
    with pytest.raises(ValueError, match="at least one answer step"):
        _answer_steps([3, 5], 8, 0)


def in_fresh_process(body: str) -> subprocess.CompletedProcess:
    """Torch's inter-op size is process-wide and set once, so each case needs its own process."""
    code = "import torch\nfrom postraining.latent_jepa.telemetry import host_budget\n" + body
    return subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)


def test_host_budget_binds_the_pools_and_a_second_call_in_the_process_keeps_them():
    done = in_fresh_process("for _ in range(2):\n"
                            "    b = host_budget(3)\n"
                            "    assert (b['torch_intra'], b['torch_interop']) == (3, 3), b\n"
                            "assert torch.get_num_interop_threads() == 3\n")
    assert done.returncode == 0, done.stderr


@pytest.mark.parametrize("before", ["host_budget(3)", "torch.set_num_interop_threads(3)"], ids=["budget", "set"])
def test_host_budget_fails_on_a_pool_it_cannot_bind(before):
    """A process whose inter-op pool already has another size cannot run under this budget."""
    done = in_fresh_process(f"{before}\nassert torch.get_num_interop_threads() != 4\nhost_budget(4)\n")
    assert done.returncode != 0 and "cannot set number of interop threads" in done.stderr, done.stderr
