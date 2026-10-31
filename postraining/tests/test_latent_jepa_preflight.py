"""Preflight replaces only the run directory and length of the command it checks."""

from __future__ import annotations

from pathlib import Path

import pytest

from postraining.latent_jepa.preflight import UPDATES, projected_minutes, scratch_argv
from postraining.latent_jepa.rl import parse_args


COMMAND = ["--run-dir", "real", "--tensorboard", "real/tb", "--pretrain", "p", "--arm", "latent", "--estimator", "sft",
           "--no-kl-control", "--actor-lr", "1e-5", "--initial-std", "0.1", "--think-slots", "100", "--think-positions", "8",
           "--prompts", "64", "--group", "16", "--bench-every", "500", "--iters=1500", "--milestone-iters", "500,1000,1500",
           "--plateau-window", "0"]


def test_only_the_run_directory_and_length_change():
    science, full = scratch_argv(COMMAND, Path("s")), parse_args(COMMAND)
    args = parse_args(science)
    assert (args.run_dir, args.iters, args.bench_every, args.tensorboard, args.milestone_iters) == (Path("s"), UPDATES, UPDATES, None, ())
    for name in ("estimator", "think_slots", "think_positions", "prompts", "group", "actor_lr", "objective", "reward"):
        assert getattr(args, name) == getattr(full, name)


def test_a_command_the_parser_rejects_fails_preflight():
    with pytest.raises(SystemExit):
        parse_args(scratch_argv(COMMAND + ["--train-encoder"], Path("s")))


def test_resume_is_not_a_launch():
    with pytest.raises(SystemExit):
        scratch_argv(COMMAND + ["--resume"], Path("s"))


def test_projection_counts_iterations_and_benches_and_ignores_the_slow_first_update():
    clock = [20.0, 21.0, 22.0, 23.0]  # the first is compile-heavy and precedes every difference
    assert projected_minutes(clock, wall=83.0, iters=600, bench_every=300) == (600 + 60 * 3 / 2) / 60
