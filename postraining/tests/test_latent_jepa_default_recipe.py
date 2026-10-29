"""The latent arm's score estimator defaults to MLQ 15412's recipe (the
user's choice, protocol 2026-10-28): a bare invocation resolves to every
recipe value 15412 named (its data order and bench cadence are the run's),
each explicit ablation flag still overrides it, the answer-channel
ablations keep the contract they were measured on, and the other arms and
estimators keep the defaults they were measured with."""

from __future__ import annotations

import pytest

from postraining.latent_jepa.rl import DEFAULT_RECIPE, parse_args

PATHS = ["--run-dir", "r", "--pretrain", "p"]
LATENT = PATHS + ["--arm", "latent", "--estimator", "score"]
# MLQ 15412's recipe flags, verbatim from its queued command (its paths,
# --tensorboard, the --plan-prefix data order and the --bench-every cadence
# are the run's, not the recipe's).
RUN_15412 = ["--surrogate", "clipped", "--no-kl-control", "--actor-lr", "1e-5", "--initial-std", "0.1",
             "--prompts", "64", "--group", "16", "--plan-seed", "0", "--seed", "0", "--think-slots", "8",
             "--outcome-per-module", "256", "--plateau-window", "4000", "--plateau-delta", "0.005",
             "--train-encoder", "--train-decoder", "--reward", "marginal", "--objective", "maxrl",
             "--baseline", "q", "--value-lr", "1e-3", "--optimizer", "normuon", "--matrix-lr", "1e-4",
             "--matrix-momentum", "0.95", "--matrix-momentum-start", "0.85", "--matrix-momentum-warmup", "300"]


def test_the_bare_invocation_is_run_15412():
    assert vars(parse_args(LATENT)) == vars(parse_args(LATENT + RUN_15412))


def test_the_bare_invocation_resolves_every_recipe_value():
    args = vars(parse_args(LATENT))
    assert {k: args[k] for k in DEFAULT_RECIPE if k != "weight_decay"} == {
        k: v for k, v in DEFAULT_RECIPE.items() if k != "weight_decay"}
    assert DEFAULT_RECIPE == {"objective": "maxrl", "baseline": "q", "reward": "marginal", "train_encoder": True,
                              "train_decoder": True, "surrogate": "clipped", "kl_control": False, "actor_lr": 1e-5,
                              "optimizer": "normuon", "matrix_lr": 1e-4, "matrix_momentum": 0.95,
                              "matrix_momentum_start": 0.85, "matrix_momentum_warmup": 300, "value_lr": 1e-3,
                              "initial_std": 0.1, "think_slots": 8, "weight_decay": 0.0, "group": 16, "prompts": 64}


@pytest.mark.parametrize(("flags", "expected"), [
    (["--no-train-encoder"], {"train_encoder": False, "train_decoder": True}),
    (["--no-train-decoder"], {"train_encoder": True, "train_decoder": False}),
    # The argmax reward is piecewise constant in the prototypes: the decoder follows the reward.
    (["--reward", "exact"], {"reward": "exact", "train_decoder": False, "train_encoder": True}),
    (["--baseline", "group"], {"baseline": "group", "objective": "maxrl", "think_slots": 8}),
    (["--objective", "expected"], {"objective": "expected", "baseline": "q"}),
    (["--think-slots", "0"], {"think_slots": 0, "baseline": "q"}),
    (["--optimizer", "adamw"], {"optimizer": "adamw", "matrix_lr": None, "baseline": "q"}),
    (["--actor-lr", "2e-5"], {"actor_lr": 2e-5, "matrix_lr": 2e-4}),
    (["--initial-std", "0.05"], {"initial_std": 0.05}),
    (["--matrix-momentum-warmup", "0"], {"matrix_momentum_warmup": 0}),
    # The trust-region contract: the historical rate under AdamW alone.
    (["--kl-control", "--surrogate", "unclipped"], {"kl_control": True, "surrogate": "unclipped", "optimizer": "adamw", "actor_lr": 1e-4, "matrix_lr": None}),
    (["--baseline", "loo", "--objective", "expected"], {"baseline": "loo", "think_slots": 8}),
])
def test_each_ablation_flag_overrides_only_what_it_names(flags, expected):
    args = vars(parse_args(LATENT + flags))
    recipe = {k: v for k, v in DEFAULT_RECIPE.items() if k != "weight_decay"}
    assert {k: args[k] for k in expected} == expected
    # Everything the flags do not name or imply stays the recipe's.
    untouched = {k: v for k, v in recipe.items() if k not in expected and f"--{k.replace('_', '-')}" not in flags}
    assert {k: args[k] for k in untouched} == untouched


# Each answer-channel ablation alone: the frozen encoder, the expected objective on the argmax reward, the group
# baseline (or the named critic), no slots and AdamW alone, as they ran before the recipe.
ABLATED = {"objective": "expected", "reward": "exact", "train_encoder": False, "train_decoder": False,
           "optimizer": "adamw", "matrix_lr": None, "think_slots": 0}


@pytest.mark.parametrize(("flags", "baseline"), [(["--mask-score"], "group"), (["--credit-region", "think"], "group"),
                                                 (["--baseline", "critic", "--critic", "c"], "critic"),
                                                 (["--baseline", "loo_critic", "--critic", "c"], "loo_critic")])
def test_answer_channel_ablations_keep_their_measured_contract(flags, baseline):
    args = vars(parse_args(LATENT + flags))
    assert {k: args[k] for k in ABLATED} == ABLATED and args["baseline"] == baseline
    # The recipe values the ablations did not change stay the recipe's.
    assert (args["initial_std"], args["surrogate"], args["kl_control"], args["actor_lr"], args["group"]) == (
        0.1, "clipped", False, 1e-5, 16)
    # Their recipe parts are still explicit choices; the marginal reward remains incompatible with them.
    trained = vars(parse_args(LATENT + flags + ["--train-encoder", "--optimizer", "normuon"]))
    assert trained["train_encoder"] and trained["optimizer"] == "normuon" and trained["matrix_lr"] == 1e-4
    if "--credit-region" not in flags:
        with pytest.raises(SystemExit):
            parse_args(LATENT + flags + ["--reward", "marginal"])


def test_the_other_arms_and_estimators_keep_their_measured_defaults():
    token = vars(parse_args(PATHS + ["--arm", "token", "--estimator", "score", "--temperature", "1"]))
    assert {k: token[k] for k in ("baseline", "think_slots", "optimizer", "train_encoder", "train_decoder",
                                  "reward", "kl_control", "surrogate", "actor_lr", "initial_std")} == {
        "baseline": "group", "think_slots": 0, "optimizer": "adamw", "train_encoder": False,
        "train_decoder": False, "reward": "exact", "kl_control": True, "surrogate": "unclipped", "actor_lr": 1e-4,
        "initial_std": None}
    sft = vars(parse_args(PATHS + ["--arm", "latent", "--estimator", "sft"]))
    assert {k: sft[k] for k in ("objective", "baseline", "think_slots", "optimizer", "train_encoder",
                                "train_decoder", "reward", "kl_control", "initial_std")} == {
        "objective": "expected", "baseline": "group", "think_slots": 0, "optimizer": "adamw",
        "train_encoder": False, "train_decoder": False, "reward": "exact", "kl_control": True, "initial_std": 0.1}
    # The pathwise estimator's std is its critic gate's scale: it names it.
    pathwise = vars(parse_args(PATHS + ["--arm", "latent", "--estimator", "pathwise", "--critic", "c",
                                        "--initial-std", "0.2"]))
    assert {k: pathwise[k] for k in ("objective", "baseline", "think_slots", "optimizer", "train_encoder",
                                     "reward")} == {"objective": "expected", "baseline": "group", "think_slots": 0,
                                                    "optimizer": "adamw", "train_encoder": False, "reward": "exact"}
    # The recipe's training flags are the latent score estimator's.
    for bad in (["--arm", "token", "--estimator", "score", "--temperature", "1", "--train-encoder"],
                ["--arm", "latent", "--estimator", "sft", "--train-decoder"]):
        with pytest.raises(SystemExit):
            parse_args(PATHS + bad)
