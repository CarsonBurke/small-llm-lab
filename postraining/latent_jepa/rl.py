"""Stage 5: RL of a pretrained actor on DeepMind episodes (``env.py``),
with matched controls, under the main trainer's rollout and reporting
conventions (``postraining/train_latent_vapo.py``). Fail-closed: the
pathwise arm's critic must come from a gate run that passed on the same
pretrained model and decoder.

Rollouts are main's: each iteration takes the next ``--prompts`` prompts of
a one-pass plan (``sft_onepass.make_plan``, main's exact-pass cursor: all
``--group`` attempts of a prompt sit in one pool, and no prompt is drawn
twice; arms sharing ``--plan-seed``, ``--plan-size`` and ``--plan-prefix``
see the same prompts in the same order, and a ``--plan-prefix`` run sees a
shorter run's prompts first; by default the plan is every eligible question
and the last batch may be partial), rolls every prompt out ``--group`` = 16 times from the
current policy with one draw per action, and feeds one update. The latent
policy (``policy.py``) is z = mu(h) + sigma(h) * eps with a state-dependent,
zero-initialized std head on the predictor state h; nothing perturbs the
sampled action further, and evaluation decides at the mean latents. The
token policy samples its categorical at ``--temperature``.

Arms (``--arm`` x ``--estimator``):

- latent ``pathwise``: maximize p_C(a* | sg(z_<t), z_t(theta)) with
  z_t(theta) = mu_theta(h_t) + sigma_theta(h_t) * eps_t on the recorded
  eps, through the critic's diagonal forward (each output's gradient reaches
  only its own latent: no backprop through time). Under ``--support-mask
  exact`` a slot whose fixed decoded past already rules out a* contributes
  nothing: its true gradient is exactly zero, so any critic slope there is
  pure critic error (``TextEnv.gold_support``). The slot's own action stays
  editable, so the slot that first leaves the gold prefix keeps its credit.
- The critic's all-token ``expected`` objective stays in ``latent_terms`` for
  the frozen estimator diagnostic, but it is not a training arm here: its
  critic learned the alternatives from one-step deviation branch rollouts,
  extra sampling beside the policy's single draw, which the aligned contract
  excludes (the fork's earlier expected-arm runs are historical).
- latent ``score`` with ``--baseline``: the score function with an
  action-independent, detached baseline per slot t, so every choice leaves
  it unbiased and only its variance differs. Under ``--objective maxrl``,
  the default (``maxrl.py``), ``group`` is Algorithm 1's own coefficient
  N a_i = N c_i (q_i - m_i) and ``q`` replaces only its level m_i, by the
  state value c(s_t) of a critic with its own backbone copied from the
  pretrained actor (``policy.BackboneQ``: Q(s_t, z_t) = c(s_t) + u(s_t) .
  eps_t, so c = E_pi Q), cross-fitted with the level (``q_weights``); the
  other baselines take ``--objective expected``, the GRPO-style control,
  where ``group`` subtracts the
  group mean (own reward included, a fixed (G-1)/G scale), ``loo`` the
  leave-one-out mean of the other rows, ``critic`` the hindsight critic's
  V_t = p_C(a* | z_<t) before the action, and ``loo_critic`` the
  leave-one-out mean plus the critic's change V_t - V_0 since the prompt
  (V_0 is the same for the whole group, so the leave-one-out mean carries
  the prompt's level and the critic only the history's). ``--mask-score``
  drops slots whose fixed decoded past already rules out the gold answer:
  their reward is 0 whatever the action, so their expected term is
  exactly zero and dropping them removes only variance. The surrogate's
  importance ratio exp(log pi_new - log pi_old) per latent is the full
  Gaussian likelihood's, so it trains the std head as well (per coordinate,
  the advantage times eps^2 - 1 at the first epoch).
- token ``score``: the group-mean surrogate on the token control's
  categorical policy at ``--temperature``.
- latent / token ``sft``: cross-entropy on the gold answers of the same
  prompts (teacher-forced, through the frozen grader for the latent arm):
  what the label alone buys at the same step size.

Terminal-reward actor surrogates sum valid action contributions per
trajectory, then average the fixed rollout rows. They do not divide by the
sampled number of valid actions: EOS/length depends on sampled actions, and
that random denominator can change the reward-gradient direction. SFT CE,
KL and flip-rate diagnostics remain per-action means. The pure pathwise
critic term is a surrogate for the hard-decoded policy, not an assertion
that the critic removes the decoder's discontinuities.

The latent arm trains the predictor (``predictor_in``, ``predictor``,
``mu_proj``) and the std head; the encoder and grader stay frozen unless:

- ``--train-encoder``: the encoder (``embed``, ``encoder``, ``encoder_proj``)
  trains as well, through the forced latents (prompt and fences) the policy
  conditions on. The replay recomputes them from the recorded prompt tokens
  (``Rollout.forced_latents``), so the score gradient of every action
  reaches the encoder through the predictor, and the encoder's change of
  every action's distribution counts in the trust region's KL.
- ``--train-decoder``: the prototype decoder trains. Under argmax decoding
  the return is piecewise constant in the prototypes, so no gradient
  reaches them; the decoder becomes a policy instead. Each answer latent's
  token is drawn from softmax(-||z - c_v||^2 / 2), the prototype
  likelihood the pretraining CE trained, at its temperature 1. z, not the
  token, is fed back, so the latents never depend on a drawn token, and
  training marginalizes the draws exactly (``marginal.py``) instead of
  sampling them: each row runs its answer latents to the gold answer's
  horizon (its bytes and ``</answer>``), and its reward is E[R | z], the
  probability that the token draws spell the gold answer. The latent
  actions take the score estimator on that reward (their ratio is the
  Gaussian's alone), and the prototypes the exact gradient of the row mean
  of E[R | z] at the recorded latents, an estimate of the same objective's
  gradient with no likelihood ratio. A sampled-token score estimator
  (every run before MLQ 15391's successor) was dominated by the draw: on
  the same Gaussian draws the sampled decode changed 8.85% of rewards and
  its group advantage correlated 0.17 with the argmax decode's. The
  per-action KL adds the categorical's at the recorded z (a diagnostic).
  Evaluation's deterministic decision stays mean latents decoded by argmax;
  its policy samples decode by sampling, the policy's own rollouts, whose
  expected accuracy the training reward is.

The token arm trains its body; the tied embedding (also its output head)
stays frozen.

With ``--kl-control`` (the default for every estimator but the latent score
estimator's; every run before MLQ 15378, at ``--actor-lr`` 1e-4), step size is matched across arms by the true policy KL on the iteration's
rollout states, KL(pi_old || pi_new) per action (diagonal Gaussian: its mean
and scale parts; categorical at the sampling temperature), held near
``--target-kl`` by a trust region on the learning rate of the mean
parameters, the role of main's ``--actor-kl-bound`` (main's default runs a
fixed learning rate instead). The std head keeps the fixed ``--std-lr`` of
main's memory-write sigma heads, since at the mean's learning rate it would
barely move; its KL counts inside the trust region all the same. Within an
iteration, a step whose KL passes ``--kl-stop`` x target is undone (weights
and optimizer state); undoing the first step retries it at a learning rate
shrunk by sqrt(target / KL) (KL grows with the square of a step), undoing a
later one ends the epochs. Between iterations the learning rate moves by
sqrt(target / KL) clamped to [1/2, 2], so it settles where one iteration's
accepted steps reach the target from either side. (A KL penalty cannot do
this: its gradient is zero at the first step of each iteration, where the
Gaussian policy's KL is most sensitive.)

By default there is no trust region: the learning rate stays
``--actor-lr``, no step is undone or retried, there is no KL penalty, and
the KL is a logged diagnostic only (the batch mean and the per-action
quantiles and maximum, ``kl_spread_tags``). The latent score estimator's
default ``--surrogate clipped`` replaces its importance-ratio surrogate
(``--surrogate unclipped``) with main's clip-higher PPO objective
(``core.clipped_policy_loss``: epsilon_low 0.20, epsilon_high 0.28) on each
action's ratio, summed over a trajectory's actions and averaged over rows
as before. On a fresh batch every first-epoch ratio is 1, so at
``--actor-epochs 1`` the clip cannot bind the update (its gradient is the
unclipped surrogate's); ``ratio/``, ``clip/`` and ``kl/*_k3`` show where the
step took the ratios. The KL of a Gaussian action sums over its latent
dimensions, so main's token-PPO learning rates do not carry over. The
token score estimator takes the same recipe with ``--surrogate clipped
--no-kl-control`` and an explicit ``--actor-lr``: its categorical KL has
its own scale, so neither arm's rate carries over to the other.

Every run is benched on a ``--outcome-per-module`` dev panel every
``--bench-every`` iterations (iteration 0 included), and the final
iteration (``--iters``, or a cull's) once on the sealed panel. The plateau
cull stops a run once ``--plateau-window`` iterations pass without a dev
bench beating the last record by more than ``--plateau-delta``. A bench decides every
prompt once deterministically (mean latents / greedy tokens: the paired
endpoint, with per-prompt outcomes written for prompt-clustered
comparisons) and ``--bench-samples`` times from the policy (main's sampled
avg@k, maj@k and pass@k; the token arm at its training ``--temperature``).

``--milestone-iters N1,N2,...`` keeps the policy at chosen iterations:
once iteration N is done (its update applied, its train row logged at
metrics.jsonl step N, its bench run if due; a cull at N writes it from the
culled weights), ``milestone_iter{N}.pt`` and
its ``.sha256`` are published write-once, after a latest.pt at N. They hold
latest.pt's weights and lineage without its optimizer, replay and RNG state,
so the RL checkpoint loaders read them as they read latest.pt. Milestones
change no computation and are not in the contract.

Telemetry uses main's TensorBoard tags (``reward/``, ``source/<module>/``,
``behavior/``, ``kl/``, ``loss/``, ``advantage/``, ``grad/``, ``perf/``,
``bench/``) on the actor-step axis, every iteration. One pool feeds one
update, so a pool's rollout tags sit at the step its update ends on, as
main's ``rollout_step``. Benchmark answers and training rollout samples go
through main's report writers (``bench_answers.html``,
``rollout_samples.html``).

The critic's gate verdict is part of the contract. A critic whose gate failed
loads only under ``--ungated-critic``, for a learning comparison whose own
protocol, not the gate, carries the validity criteria.

    python -m postraining.latent_jepa.rl --run-dir ... --pretrain .../final.pt --decoder .../decoder/final.pt \\
        --arm latent --estimator score --initial-std 0.05 --plan-size 768000 --iters 12000
"""

from __future__ import annotations

import argparse
import copy
import dataclasses
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.tensorboard import SummaryWriter

import postraining.benchmark_report
import postraining.rollout_report
from postraining.core import clipped_policy_loss
from postraining.benchmark_report import _atomic_write_text, render_benchmark_report, write_benchmark_report
from postraining.rollout_report import LABELS, _pick_key, purge_rollout_samples_from, write_rollout_samples

from . import policy as P
from .action_derivatives import REPLAY_TOLERANCE, action_derivatives, check_replay
from .critic import CODECS, Critic, critic_loss, sequence
from .decode import DECODE_SCHEMA, EAGER_DECODE_SCHEMA
from .gated_reader import GatedEnv, add_gates, frozen_writer, load_policy
from .env import Rollout, TextEnv, load_pretrained
from .gate import load_grader
from .maxrl import (PAIRINGS, cross_rows, crossed_maxrl_coefficients, maxrl_coefficients, paired_maxrl_coefficients,
                    repeated_maxrl_coefficients)
from .prompt_view_gate import drawn_views
from .drafts import DraftLayout, OracleDraftEnv, draft_answers, draft_q, residual_shares, specialist_shares
from .marginal import decoder_residual_map, direct_q, expected_exact_match, linear_control, linear_credit
from .model import PrototypeDecoder, padded_layout
from .optim import SCHEMA as NORMUON_SCHEMA, NorMuon, split_parameters
from .q_target import TARGETS as Q_TARGETS, q_loss
from .report_credit import action_credit_rows, attach_action_credit
from .runs import Run, load_parent, rng_state, set_rng_state, sha256_file
from .sft_onepass import make_plan
from .telemetry import HostReduce, host_budget, read, resolve, thread_count, to_device
from .text import EpisodeRollout, Episodes, grade, parse_answer, think_columns, think_logits

ESTIMATORS = {"latent": ("pathwise", "score", "sft"), "token": ("score", "sft")}
CRITIC_ESTIMATORS = ("pathwise",)
# The estimators whose objective reaches the std head (score through the
# likelihood, pathwise through the reparameterized draw); under SFT it stays
# at its initialization.
STD_TRAINED = ("score", "pathwise")
BASELINES = ("group", "loo", "critic", "loo_critic", "value", "q")
CRITIC_BASELINES = ("critic", "loo_critic")
# The baselines MaxRL admits: its own level m_i (group), or q's control variate replacing it.
MAXRL_BASELINES = ("group", "q")
# Without the trust region 1e-4 took the latent score estimator's per-action
# KL to 33 at the first step and ~3 after (MLQ 15378); 1e-5 holds the batch
# mean near 0.03 (MLQ 15379). Every run before had 1e-4 under the trust region.
LATENT_SCORE_LR, HISTORICAL_LR = 1e-5, 1e-4
# NorMuon's default matrix rate as a multiple of --actor-lr (pretraining's Muon:Adam ratio order).
MATRIX_LR_RATIO = 10
# Every actor and critic optimizer's weight decay (the drills' and pretraining's RL-stage 0).
WEIGHT_DECAY = 0.0
# The default recipe of the latent arm's score estimator, the user's choice of
# MLQ 15412 (protocol 2026-10-28): MaxRL, the own-backbone q critic, encoder
# and decoder trained on the exact marginal decoder reward, the clipped
# surrogate without a trust region, NorMuon at 10 x the actor's AdamW rate
# with pretraining's momentum warmup, no weight decay, 8 thinking slots, 16
# rollouts per prompt. The flags resolve to these values (``parse_args``).
DEFAULT_RECIPE = {"objective": "maxrl", "baseline": "q", "reward": "marginal", "train_encoder": True,
                  "train_decoder": True, "surrogate": "clipped", "kl_control": False, "actor_lr": LATENT_SCORE_LR,
                  "optimizer": "normuon", "matrix_lr": MATRIX_LR_RATIO * LATENT_SCORE_LR, "matrix_momentum": 0.95, "matrix_momentum_start": 0.85,
                  "matrix_momentum_warmup": 300, "value_lr": 1e-3, "initial_std": 0.1, "think_slots": 8,
                  "weight_decay": WEIGHT_DECAY, "group": 16, "prompts": 64}
# The answer-channel ablations (the hindsight critic baselines, the gold
# support mask, think-region credit) read the answer channel of the frozen
# encoder only, and were measured on this contract, before the recipe: naming
# one resolves every recipe value not named explicitly to it.
ABLATION_CONTRACT = {"objective": "expected", "baseline": "group", "reward": "exact", "train_encoder": False,
                     "train_decoder": False, "optimizer": "adamw", "think_slots": 0}
MATRIX_MOMENTUM_SCHEMA = "linear_warmup_per_iteration/v1"
# --q-warmup-seconds: critic-only updates on fresh pools of the frozen initial policy before the first actor
# step, drawn from the same one-pass cursor the joint iterations continue (``main``).
Q_WARMUP_SCHEMA = "critic_only_wallclock_same_one_pass_cursor/v1"
# --q-gate: the transition's pre-registered learnability gate on the stein critic (``transition_gate``).
Q_GATE_SCHEMA = "stein_transition_gate/v1"
WARMUP_SAVE_EVERY = 100  # warmup updates between latest.pt saves (a resumed warmup keeps its clock)
# --baseline q's (alpha, beta): least squares on the batch's other groups (``q_weights``).
Q_WEIGHTS = "leave_one_group_out_least_squares/v1"
# --q-credit: how the q critic's served values enter the actor's coefficient (``q_value_advantage``).
Q_CREDIT = {"control_variate": "level_replacement_baseline/v1", "action_value": "action_value_in_place_of_return/v1"}
TOKEN_BASELINES = ("group", "value")
# main's clip-higher PPO bounds (core.clipped_policy_loss; train_minicpm_vapo's --clip-low/--clip-high).
CLIP_LOW, CLIP_HIGH = 0.20, 0.28
# The actor's matmul precision (``main``): a run contract, so a TF32 run does not resume under it.
ACTOR_PRECISION = {"actor_matmul": "ieee_fp32", "critic": "bf16_autocast"}
ACTOR_MODULES = {"latent": ("predictor_in", "predictor", "mu_proj"), "token": ("body",)}
# main's grad/ groups: the trunk and the Gaussian's mean (``grad_norms`` adds the std head).
GRAD_GROUPS = {"latent": {"trunk": ("predictor_in", "predictor"), "thought_mean": ("mu_proj",)},
               "token": {"trunk": ("body",)}}
ROLLOUT_SCHEMA = "one_pass_exact_cursor_groups_single_draw/v1"
REPORT_MODULES = (postraining.benchmark_report, postraining.rollout_report)
BENCH_SEED_DOMAIN = 1 << 62  # bench draws never share a seed with a training iteration's
DECODE_SEED_DOMAIN = 1 << 61  # --train-decoder's token draws, a stream apart from the Gaussian draws
ENCODER_MODULES = ("embed", "encoder", "encoder_proj")  # the latent arm's --train-encoder modules
DECODER_POLICY = "categorical_prototype_softmax_t1_exact_marginal/v2"
# Guard: stop if the mean component std leaves [init / band, init x band]. Without
# an entropy term the std is driven by the return alone; a collapse would freeze
# exploration and, through the KL's 1 / sigma^2, the mean's trust-region step.
STD_BAND = 4.0
BENCH_CHUNK = 256  # prompts per bench forward
REPORT_SAMPLES = 4  # policy draws per problem in main's benchmark report
MILESTONE_SCHEMA = "rl_milestone_policy/v1"  # milestone_iter{N}.pt (``main``'s ``policy_state``)
# The device ``main`` runs on: CUDA for every run; the CPU contract tests
# (``test_latent_jepa_rl_milestones``) substitute the CPU.
DEVICE = "cuda"


def milestone_iters(text: str) -> tuple[int, ...]:
    """``--milestone-iters``: a comma-separated, strictly increasing list of
    positive iteration counts."""
    try:
        iters = tuple(int(part) for part in text.split(","))
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r} is not a comma-separated list of integers") from None
    if iters[0] <= 0 or any(b <= a for a, b in zip(iters, iters[1:])):
        raise argparse.ArgumentTypeError(f"{text!r} is not strictly increasing and positive")
    return iters


def milestone_name(it: int) -> str:
    return f"milestone_iter{it}.pt"


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--tensorboard", type=Path)
    ap.add_argument("--pretrain", type=Path, required=True)
    ap.add_argument("--arm", choices=tuple(ESTIMATORS), required=True)
    ap.add_argument("--estimator", required=True)
    ap.add_argument("--actor-gradient", choices=("score", "direct", "linear"), default="score",
                    help="direct: the actor follows MaxRL's direct answer gradient instead of the score term "
                         "(``latent_terms``), with --objective maxrl and --reward marginal. linear: the score term with "
                         "the first order of q in each row's noise moved to its expectation (``marginal.linear_control``)")
    ap.add_argument("--direct-sigma", action="store_true",
                    help="--actor-gradient direct: the std head also takes c_i grad q_i through sigma(h) eps")
    ap.add_argument("--decoder-residual", type=float, metavar="ALPHA",
                    help="--actor-gradient direct at think 0: answers explore by marginal.decoder_residual_map, not sigma eps")
    ap.add_argument("--noise-free-answers", type=int, metavar="N",
                    help="--actor-gradient direct with --group 1: answers at their means, one row per prompt, each "
                         "weighted by MaxRL's c at N rows of its q (N identical rows, run once)")
    ap.add_argument("--step-bank", type=Path, help="a ``build_step_bank`` directory: --step-share of each batch's rows pose its steps")
    ap.add_argument("--step-share", type=float, help="--step-bank's share of each batch, replacing the plan's last rows in it")
    ap.add_argument("--draft-blocks", type=int, metavar="N", help="--draft-width's block count")
    ap.add_argument("--oracle-first-draft", action="store_true",
                    help="drafts: gold answers in the first block, uncredited (``drafts.OracleDraftEnv``). The reader's positive control; its panels are contaminated by design")
    ap.add_argument("--oracle-content", choices=("answer", "last_step", "last_step_foreign"), default="answer",
                    help="--oracle-first-draft: what block 0 holds; last_step is the expression's final reduction, never its result, last_step_foreign another same-module prompt's; both train on those prompts only")
    ap.add_argument("--no-sealed-bench", action="store_true", help="end without the sealed bench, leaving that panel unread")
    ap.add_argument("--oracle-reliability", type=float, default=1.,
                    help="--oracle-first-draft: the share of prompts whose first block is gold; the rest hold a same-module wrong answer")
    ap.add_argument("--oracle-near-miss", action="store_true", help="--oracle-reliability's wrong answers: gold with one digit changed")
    ap.add_argument("--oracle-own-foil", action="store_true", help="--oracle-reliability's wrong answers: the policy's own sampled wrong answer")
    ap.add_argument("--prompt-views", action="store_true", help="each training row draws an answer-preserving rewrite of its question (``prompt_view_gate.views``); panels are unchanged")
    ap.add_argument("--draft-target", choices=("forward", "reversed"), default="forward",
                    help="drafts: each block's credit on the gold answer, or on its text reversed (emit stays forward)")
    ap.add_argument("--draft-credit", choices=("full", "residual", "specialist"), default="full",
                    help="drafts: each block's credit whole, or scaled by the chance every earlier block missed (``drafts.residual_shares``)")
    ap.add_argument("--draft-width", type=int, metavar="W",
                    help="verified drafts (``drafts.py``): --think-slots N (2 + W), each block the closers and W free "
                         "latents, with its own direct exact-match term. Takes --noise-free-answers; thoughts keep "
                         "their noise unless --noise-free-thoughts")
    ap.add_argument("--decoder", type=Path, help="decoder stage final.pt (inverse-anchor checkpoints only)")
    ap.add_argument("--critic", type=Path, help="gate final.pt (the critic estimators and baselines)")
    ap.add_argument("--ungated-critic", action="store_true",
                    help="accept a critic whose gate failed (recorded in the contract)")
    ap.add_argument("--support-mask", choices=("exact", "none"), default="exact",
                    help="critic arms: drop slots whose fixed decoded past rules out the gold answer")
    ap.add_argument("--baseline", choices=BASELINES,
                    help="score: the per-slot baseline (default: q, the own-backbone critic, for the latent arm's "
                         "score estimator, the default recipe's; group otherwise)")
    ap.add_argument("--mask-score", action="store_true",
                    help="score: drop slots whose fixed decoded past rules out the gold answer (exact zeros)")
    ap.add_argument("--initial-std", type=float,
                    help=f"latent arm: the std head's initial per-coordinate std (default {DEFAULT_RECIPE['initial_std']:g}; "
                         "critic arms: the gate's scale)")
    ap.add_argument("--std-lr", type=float, default=3e-4, help="latent arm: the std head's fixed AdamW rate")
    ap.add_argument("--temperature", type=float, help="token sampling temperature")
    ap.add_argument("--think-slots", type=int,
                    help="free thinking slots before </think>: latent or text-token actions of the policy "
                         f"(default {DEFAULT_RECIPE['think_slots']} for the latent arm's score estimator, 0 otherwise)")
    ap.add_argument("--think-positions", type=int,
                    help="positions the thinking slots share in order (default: one each), so a row's tail and answer "
                         "keep the positions of a run with this many slots (the table's window bounds a row's positions)")
    ap.add_argument("--own-thought-rows", action="store_true",
                    help="each thinking slot has its own predictor position row past the text's, started as a copy "
                         "of an evenly spaced text row; --think-positions then only places the later columns, and "
                         "0 puts them at their zero-slot positions")
    ap.add_argument("--gated-thoughts", action="store_true",
                    help="the actor writes its own thoughts and its later queries read them through zero gates "
                         "(``gated_reader.add_gates``), so with --think-positions 0 step 0 is the K=0 policy")
    ap.add_argument("--gate-lr", type=float, default=1e-4,
                    help="--gated-thoughts: the gates' AdamW rate, the rate of the matrices they scale")
    ap.add_argument("--thought-row-init", choices=("spread", "near"), default="spread",
                    help="near: each row starts at the shared layout's row for a mean-length prompt, plus .02 noise")
    ap.add_argument("--init-from", type=Path, help="start from this latent RL checkpoint's actor, decoder and std "
                                                   "(weights only: a fresh optimizer)")
    ap.add_argument("--plan-start", type=int, default=0, help="the plan batch iteration 0 reads, so a run started "
                                                              "from a checkpoint continues its plan")
    ap.add_argument("--thought-writer", type=Path,
                    help="free thoughts from this frozen checkpoint, read through zero-initial gates; the update "
                         "credits the answer (``gated_reader``), with --think-positions 0")
    ap.add_argument("--noise-free-thoughts", action="store_true",
                    help="each thought is its mean, run once per prompt and shared by the group's rows; the actions "
                         "are the answers', so it needs --credit-region answer")
    ap.add_argument("--think-window", type=int,
                    help="a fixed workspace (model.workspace_keep): every query reads the prompt and only the last "
                         "this many thoughts, which take as many ring positions")
    ap.add_argument("--value-lr", type=float, default=DEFAULT_RECIPE["value_lr"], help="--baseline value: the head's AdamW rate; q: its linear head's (the backbone takes "
                         "the actor's --optimizer, --actor-lr and --matrix-lr)")
    ap.add_argument("--value-hidden", type=int, default=256, help="--baseline value: the head's width")
    ap.add_argument("--value-ema", type=float, default=0.99,
                    help="--baseline value: decay of the control variate coefficient's moment estimates")
    ap.add_argument("--q-credit", choices=tuple(Q_CREDIT), default="control_variate",
                    help="--baseline q: the critic's c replaces the group level inside an unbiased baseline "
                         "(control_variate, the default recipe's), or Q(s_t, a_t) replaces the row's return G in "
                         "the coefficient, w (Q - m) with MaxRL's weight and level (action_value: biased by the "
                         "critic's error, the controlled actor-critic variant)")
    ap.add_argument("--q-target", choices=Q_TARGETS, default="return",
                    help="--baseline q: the critic's regression, (Q - G)^2 (return) or (G - c)^2 + |u - d|^2 with "
                         "d = dG/d eps the exact action derivative (stein: the same expected critic step, u's "
                         "gradient estimated by the derivative instead of G's projection on eps; ``q_target``)")
    ap.add_argument("--q-warmup-seconds", type=float, default=0.0,
                    help="--baseline q: train the critic alone for this much wall-clock time before the first actor "
                         "step, on fresh pools of the frozen initial policy from the same one-pass cursor (the "
                         "joint iterations continue after its prompts); its optimizer state carries into the joint "
                         "phase, and the actor's optimizers start fresh there (0: no warmup)")
    ap.add_argument("--q-gate", action=argparse.BooleanOptionalAction, default=False,
                    help="--q-target stein with a warmup: at the transition, start the joint phase only if over the "
                         "last --q-gate-window warmup updates the held-out stein gain 2 u . d - |u|^2 exceeds 0 by "
                         "--q-gate-z standard errors and the first thought's aggregate cos(u, u*) exceeds "
                         "--q-gate-cos (``transition_gate``); else the run stops there and does not resume")
    ap.add_argument("--q-gate-window", type=int, default=1000)
    ap.add_argument("--q-gate-z", type=float, default=2.0)
    ap.add_argument("--q-gate-cos", type=float, default=0.1)
    ap.add_argument("--train-encoder", action=argparse.BooleanOptionalAction,
                    help="latent arm: also train the encoder, through the forced latents the policy reads "
                         "(default: on for the latent arm's score estimator)")
    ap.add_argument("--reward", choices=("exact", "marginal"),
                    help="exact match of the argmax decode, or the sampled prototype decoder's E[R | z], exact "
                         "match marginalized over its token draws (marginal.py); default marginal for the latent "
                         "arm's score estimator (MLQ 15394), exact otherwise")
    ap.add_argument("--objective", choices=("maxrl", "expected"),
                    help="score estimator: MaxRL's J_{N-1} (arXiv 2602.02710v3 Algorithm 1, integrated over the "
                         "decoder's draws: maxrl.py), the default, with the group or q baseline; or the expected "
                         "reward, the GRPO-style control (the --baseline's group baseline, no std normalization), "
                         "explicit opt-in and required by the other baselines and --mask-score. The pathwise and "
                         "SFT estimators take expected")
    ap.add_argument("--train-decoder", action=argparse.BooleanOptionalAction,
                    help="latent arm: train the prototypes by the exact gradient of E[R | z] (--reward marginal; "
                         "default: on for the latent arm's score estimator under it)")
    ap.add_argument("--credit-region", choices=("all", "think", "answer"), default="all",
                    help="the actions whose scores the actor objective credits; answer drops the thoughts' (a measured "
                         "ablation: at think-100 they are 96-99%% of the actor gradient's noise, MLQ 15689)")
    ap.add_argument("--iters", type=int,
                    help="optimizer iterations (default: one pass over the plan, a partial last batch included)")
    ap.add_argument("--prompts", type=int, default=DEFAULT_RECIPE["prompts"])
    ap.add_argument("--group", type=int, default=DEFAULT_RECIPE["group"], help="attempts per prompt (main's --samples-per-prompt)")
    ap.add_argument("--actor-epochs", type=int, default=1)
    ap.add_argument("--optimizer", choices=("adamw", "normuon"),
                    help="the actor's (and the q critic backbone's) optimizer: NorMuon on the hidden matrices beside "
                         "AdamW (default for the latent score estimator without --kl-control), or AdamW alone "
                         "(default otherwise)")
    ap.add_argument("--matrix-lr", type=float, help="NorMuon matrix rate (default: 10 times --actor-lr)")
    # Pretraining's NorMuon momentum schedule (pretrain.py): linear from the start to the end value over the
    # first updates, one per iteration here; its buffers start empty in RL as they did there.
    ap.add_argument("--matrix-momentum", type=float, default=DEFAULT_RECIPE["matrix_momentum"], help="NorMuon momentum after the warmup")
    ap.add_argument("--matrix-momentum-start", type=float,
                    default=DEFAULT_RECIPE["matrix_momentum_start"], help="NorMuon momentum at the first update")
    ap.add_argument("--matrix-momentum-warmup", type=int, default=DEFAULT_RECIPE["matrix_momentum_warmup"],
                    help="iterations of NorMuon's linear momentum warmup (0: the end value throughout)")
    ap.add_argument("--actor-lr", type=float,
                    help=f"the actor's AdamW rate (default {LATENT_SCORE_LR:g} for the latent score estimator "
                         f"without --kl-control, {HISTORICAL_LR:g}, every earlier run's, under --kl-control; "
                         "the token arm without --kl-control has no measured default and needs it)")
    ap.add_argument("--surrogate", choices=("unclipped", "clipped"),
                    help="the score surrogate: main's clip-higher PPO objective (core.clipped_policy_loss; the "
                         "latent score estimator's default) or the plain importance ratio (the token score "
                         "estimator's default, as it was measured)")
    ap.add_argument("--clip-low", type=float, default=CLIP_LOW, help="--surrogate clipped: main's epsilon_low")
    ap.add_argument("--clip-high", type=float, default=CLIP_HIGH, help="--surrogate clipped: main's epsilon_high")
    ap.add_argument("--kl-control", action=argparse.BooleanOptionalAction,
                    help="the KL trust region: lr adapted to --target-kl, first-step retries, epochs stopped "
                         "above --kl-stop; without it the lr is --actor-lr throughout and the KL is a diagnostic "
                         "(default: off for the latent score estimator, on for the others, as they were measured)")
    ap.add_argument("--target-kl", type=float, help="per-action KL(pi_old || pi_new) per iteration (default 0.02)")
    ap.add_argument("--kl-stop", type=float, help="stop the epochs above this multiple of the target (default 2)")
    ap.add_argument("--retries", type=int, help="first-step retries at a smaller learning rate (default 8)")
    ap.add_argument("--critic-lr", type=float, default=3e-4)
    ap.add_argument("--critic-steps", type=int, default=4)
    ap.add_argument("--critic-warmup", type=int, default=100,
                    help="iterations of linear critic lr warmup (a gate checkpoint carries no optimizer state)")
    ap.add_argument("--replay", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--diagnostic-every", type=int, default=10,
                    help="iterations between the extra-backward estimator agreement diagnostics")
    ap.add_argument("--bench-every", type=int, default=250)
    ap.add_argument("--bench-samples", type=int, default=8, help="policy samples per bench prompt (main's)")
    ap.add_argument("--rollout-sample-every", type=int, default=25, help="iterations between rollout captures")
    ap.add_argument("--milestone-iters", type=milestone_iters, default=(), metavar="N1,N2,...",
                    help="write-once policy checkpoints milestone_iter{N}.pt (and .sha256) once iteration N is done. "
                         "Iteration N is the N-th actor update (latest.pt's 'iter' N); its train row is metrics.jsonl "
                         "step N and its dev bench, if due, outcomes_dev_iter{N}. The file holds latest.pt's weights and "
                         "lineage (no optimizer, replay or RNG state) and 'step' N; at a cull, the culled weights "
                         "(final.pt's) with 'culled' N, and no bench if the std band stopped the run first. Output "
                         "only, so outside the contract: a resume may change the list, but a milestone it has passed "
                         "must exist")
    ap.add_argument("--pairing", choices=("off",) + PAIRINGS, default="off",
                    help="MaxRL on each prompt's group as group / 2 independent blocks of two rows, scored by the "
                         "block's mean E[R | z]: J_{group/2 - 1} instead of J_{group - 1} "
                         "(``maxrl.paired_maxrl_coefficients``). crn: a pair shares its answer noise and each row's "
                         "thoughts take the partner as baseline; iid: independent rows, the partner baseline; "
                         "iid_level: independent rows, MaxRL's level on every action (the plain J_{group/2 - 1} "
                         "control); off: J_{group - 1}")
    ap.add_argument("--thought-baseline", choices=("level", "crossed"), default="level",
                    help="the thought scores' baseline under MaxRL. level: MaxRL's own m_i. crossed: q(z_{i+1}, eps_i), "
                         "each row's answer noise rerun after the next row's thoughts, with no graph "
                         "(``maxrl.crossed_maxrl_coefficients``); the objective, scored rows, answer and decoder "
                         "terms stay MaxRL's")
    ap.add_argument("--plan-size", type=int,
                    help="one-pass prompt plan size (default: every eligible unique held-out-disjoint question)")
    ap.add_argument("--plan-prefix", type=int,
                    help="the plan opens with exactly the plan of this size, in its order (a shorter run's "
                         "prompts)")
    ap.add_argument("--plan-seed", type=int, default=0)
    ap.add_argument("--outcome-per-module", type=int, default=256, help="bench panel, prompts per module")
    ap.add_argument("--cull-drop", type=float, default=0.03,
                    help="stop after two consecutive dev benches this far below the initial deterministic accuracy")
    ap.add_argument("--plateau-delta", type=float, default=0.005,
                    help="a dev bench sets a record when its deterministic accuracy exceeds the last record by "
                         "more than this")
    ap.add_argument("--plateau-window", type=int, default=4000,
                    help="stop once this many iterations pass without a record dev bench (0: never)")
    args = ap.parse_args(argv)
    # The default recipe (DEFAULT_RECIPE, MLQ 15412) is the latent arm's score
    # estimator's, or under an answer-channel ablation its ABLATION_CONTRACT;
    # every other arm and estimator keeps the defaults it ran with. An
    # explicit flag always overrides.
    latent_score = args.arm == "latent" and args.estimator == "score"
    ablation = args.mask_score or args.baseline in CRITIC_BASELINES or args.credit_region == "think"
    recipe = DEFAULT_RECIPE | ABLATION_CONTRACT if latent_score and ablation else DEFAULT_RECIPE
    if args.objective is None:
        args.objective = recipe["objective"] if args.estimator == "score" else "expected"
    if args.reward is None:
        args.reward = recipe["reward"] if latent_score else "exact"
    if args.baseline is None:
        args.baseline = recipe["baseline"] if latent_score else "group"
    if args.think_slots is None:
        args.think_slots = recipe["think_slots"] if latent_score else 0
    if args.train_encoder is None:
        args.train_encoder = latent_score and recipe["train_encoder"]
    if args.train_decoder is None:
        args.train_decoder = latent_score and recipe["train_decoder"] and args.reward == "marginal"
    if args.initial_std is None and args.arm == "latent" and args.estimator not in CRITIC_ESTIMATORS:
        args.initial_std = DEFAULT_RECIPE["initial_std"]
    if args.estimator not in ESTIMATORS[args.arm]:
        ap.error(f"the {args.arm} arm's estimators are {', '.join(ESTIMATORS[args.arm])}")
    if args.arm == "latent" and args.temperature is not None or args.arm == "token" and args.initial_std is not None:
        ap.error("--initial-std is the latent arm's exploration, --temperature the token arm's")
    if args.arm == "token" and args.temperature is None:
        ap.error("the token arm needs --temperature")
    if (args.baseline != "group" or args.mask_score) and args.estimator != "score":
        ap.error("--baseline and --mask-score qualify the score estimator")
    if (args.critic is not None) != (args.estimator in CRITIC_ESTIMATORS or args.baseline in CRITIC_BASELINES):
        ap.error("--critic goes with the critic estimator (pathwise) and critic baselines, and only "
                 "with them")
    if args.arm == "token" and (args.baseline not in TOKEN_BASELINES or args.mask_score):
        ap.error(f"the token arm's baselines are {', '.join(TOKEN_BASELINES)}, without --mask-score")
    if args.actor_gradient != "score" and (args.arm != "latent" or args.estimator != "score"
                                           or args.objective != "maxrl" or args.reward != "marginal"):
        ap.error("--actor-gradient direct or linear needs the latent arm's score estimator, --objective maxrl and --reward marginal")
    if (args.step_bank is None) != (args.step_share is None) or (args.step_share is not None and not 0 < args.step_share < 1):
        ap.error("--step-bank and --step-share go together, with a share in (0, 1)")
    if args.actor_gradient == "linear" and (args.think_slots or args.baseline != "group" or args.pairing != "off"
                                            or args.group < 2 or args.actor_epochs != 1):
        ap.error("--actor-gradient linear is the K = 0 group baseline's first epoch, on sampled rows")
    if args.direct_sigma and (args.actor_gradient != "direct" or args.noise_free_answers):
        ap.error("--direct-sigma needs --actor-gradient direct and answer noise")
    if args.decoder_residual is not None and (args.actor_gradient != "direct" or args.think_slots or args.direct_sigma
                                              or args.noise_free_answers or not args.decoder_residual > 0):
        ap.error("--decoder-residual needs a positive alpha, --actor-gradient direct, think 0, and answer noise off the other flags")
    if args.noise_free_answers is not None and (args.actor_gradient != "direct" or args.group != 1
                                                or args.noise_free_answers < 2 or args.pairing != "off"
                                                or args.thought_baseline != "level"
                                                or (args.think_slots and not args.noise_free_thoughts and not args.draft_width)):
        ap.error("--noise-free-answers N >= 2 needs --actor-gradient direct, --group 1, no pairing or thought "
                 "baseline, and noise-free thoughts if any")
    if args.think_slots < 0:
        ap.error("--think-slots counts slots")
    if (args.draft_blocks is None) != (args.draft_width is None):
        ap.error("--draft-blocks and --draft-width come together")
    if args.draft_width is not None and (
            args.draft_blocks < 1 or args.draft_width < 1 or args.think_slots != DraftLayout(args.draft_blocks, args.draft_width, args.draft_target == "reversed").slots
            or not args.noise_free_answers or not args.own_thought_rows or args.think_positions != 0 or args.direct_sigma):
        ap.error("drafts need --think-slots N (2 + W), --noise-free-answers, --own-thought-rows, --think-positions 0, and no direct sigma")
    if args.oracle_first_draft and (args.draft_width is None or not args.gated_thoughts or not args.noise_free_thoughts):
        ap.error("--oracle-first-draft needs gated, noise-free drafts")
    if args.oracle_content != "answer" and (not args.oracle_first_draft or args.oracle_reliability != 1. or args.oracle_near_miss or args.oracle_own_foil or not args.no_sealed_bench):
        ap.error("--oracle-content last_step* is a full-reliability --oracle-first-draft with --no-sealed-bench")
    if args.think_positions is not None and args.arm != "latent":
        ap.error("--think-positions lays out the latent arm's thoughts")
    if args.think_slots and (args.estimator == "pathwise" or args.baseline in CRITIC_BASELINES or args.mask_score
                             or args.credit_region == "think"):
        ap.error("free thinking slots take the score or sft estimator with a critic-free baseline, all actions or the "
                 "answer's credited (the hindsight critic and the gold support read the answer channel only)")
    if args.thought_writer is not None and (not args.think_slots or args.think_positions != 0 or args.think_window is not None
                                            or args.credit_region != "answer" or args.estimator != "score"):
        ap.error("--thought-writer needs --think-slots, --think-positions 0, --credit-region answer and the score estimator")
    if args.noise_free_thoughts and (not args.think_slots or args.credit_region != "answer" or args.thought_writer is not None
                                     or args.think_window is not None or args.estimator != "score"):
        ap.error("--noise-free-thoughts needs --think-slots, --credit-region answer, the score estimator and no writer or window")
    if args.own_thought_rows and (not args.think_slots or args.thought_writer is not None or args.think_window is not None
                                  or args.think_positions is None):
        ap.error("--own-thought-rows needs --think-slots and --think-positions, and no writer or window")
    if args.gated_thoughts and (not args.own_thought_rows or args.think_positions != 0):
        ap.error("--gated-thoughts needs --own-thought-rows and --think-positions 0")
    if args.think_positions == 0 and args.thought_writer is None and not args.own_thought_rows:
        ap.error("--think-positions 0 is --thought-writer's layout")
    if (args.init_from is not None or args.plan_start) and args.arm != "latent":
        ap.error("--init-from and --plan-start continue a latent checkpoint")
    if args.credit_region == "answer" and not args.think_slots:
        ap.error("--credit-region answer drops the free thoughts' scores: it needs --think-slots")
    if args.q_credit != "control_variate" and args.baseline != "q":
        ap.error("--q-credit qualifies --baseline q")
    if args.q_target == "stein" and (args.baseline != "q" or args.arm != "latent" or args.reward != "marginal"):
        ap.error("--q-target stein differentiates the latent arm's marginal return E[R | z] (--baseline q)")
    if args.q_gate and (args.q_target != "stein" or not args.q_warmup_seconds or args.q_gate_window < 2):
        ap.error("--q-gate reads the stein critic's warmup (--q-target stein, --q-warmup-seconds > 0, window >= 2)")
    if not 0 <= args.q_warmup_seconds < math.inf or args.q_warmup_seconds and args.baseline != "q":
        ap.error("--q-warmup-seconds is a finite nonnegative duration and qualifies --baseline q")
    if args.baseline in ("value", "q") and args.mask_score:
        ap.error("--baseline value and q credit every valid action; --mask-score is the group baselines' option")
    if args.ungated_critic and args.critic is None:
        ap.error("--ungated-critic qualifies --critic")
    if args.group < 2 and args.noise_free_answers is None:
        ap.error("--group needs at least two attempts per prompt (the group baseline)")
    if args.iters is not None and args.plan_size is not None and args.plan_size <= (args.iters - 1) * args.prompts:
        ap.error("--plan-size must hold --iters batches of --prompts (the last may be partial)")
    if args.bench_every <= 0:
        ap.error("--bench-every counts iterations")
    if args.iters is not None and args.milestone_iters and args.milestone_iters[-1] > args.iters:
        ap.error("--milestone-iters lie within --iters")
    if args.plateau_window < 0 or args.plateau_window % args.bench_every:
        ap.error("--plateau-window must be a nonnegative multiple of --bench-every")
    if (args.train_encoder or args.train_decoder) and (args.arm != "latent" or args.estimator != "score"):
        ap.error("--train-encoder and --train-decoder qualify the latent arm's score estimator")
    if args.reward == "marginal" and (args.arm != "latent" or args.estimator != "score"):
        ap.error("--reward marginal is the latent arm's score estimator's")
    if args.train_decoder and args.reward != "marginal":
        # Under argmax decoding the return is piecewise constant in the prototypes.
        ap.error("--train-decoder trains on --reward marginal")
    if args.reward == "marginal" and (args.mask_score or args.baseline in CRITIC_BASELINES):
        # E[R | z] depends on every slot to the horizon (a draw can still spell the gold after the
        # argmax leaves it), and the critics fit the argmax projection, not E[R | z].
        ap.error("--reward marginal takes no --mask-score or critic baseline; pass --reward exact")
    if args.objective == "maxrl" and args.estimator != "score":
        ap.error("--objective maxrl is the score estimator's; the pathwise and SFT estimators take expected")
    if args.objective == "maxrl" and (args.baseline not in MAXRL_BASELINES or args.mask_score):
        # N a_i = N c_i (q_i - m_i): a baseline may replace the level m_i only, outside the normalization N c_i.
        ap.error(f"--objective maxrl (the score estimator's default) takes the {' or '.join(MAXRL_BASELINES)} "
                 "baseline without --mask-score; pass --objective expected, the GRPO-style control, for the others")
    # The clipped surrogate without a trust region is measured on the latent
    # score estimator only; the other estimators keep the defaults they ran with.
    if args.kl_control is None:
        args.kl_control = DEFAULT_RECIPE["kl_control"] if latent_score else True
    if args.actor_lr is None:
        if args.arm == "token" and not args.kl_control:
            # A categorical step's KL has its own scale (KL_SPIKE): no Gaussian rate carries over.
            ap.error("the token arm without --kl-control needs an explicit --actor-lr")
        args.actor_lr = DEFAULT_RECIPE["actor_lr"] if latent_score and not args.kl_control else HISTORICAL_LR
    if args.optimizer is None:
        args.optimizer = recipe["optimizer"] if latent_score and not args.kl_control else "adamw"
    if args.optimizer == "normuon" and args.kl_control:
        ap.error("--optimizer normuon requires --no-kl-control; joint optimizer rollback is unsupported")
    if args.matrix_lr is not None and args.optimizer != "normuon":
        ap.error("--matrix-lr requires --optimizer normuon (AdamW alone is the default under --kl-control, the "
                 "answer-channel ablations and the other estimators)")
    if args.optimizer == "normuon" and args.matrix_lr is None:
        args.matrix_lr = MATRIX_LR_RATIO * args.actor_lr
    if not (0 <= args.matrix_momentum_start < 1 and 0 <= args.matrix_momentum < 1
            and args.matrix_momentum_warmup >= 0):
        ap.error("NorMuon momenta lie in [0, 1) and the warmup is a nonnegative iteration count")
    if args.actor_lr <= 0 or (args.matrix_lr is not None and args.matrix_lr <= 0):
        ap.error("actor and matrix learning rates must be positive")
    controls = {"target_kl": 0.02, "kl_stop": 2.0, "retries": 8}
    if not args.kl_control and any(getattr(args, k) is not None for k in controls):
        ap.error("--target-kl, --kl-stop and --retries are the KL trust region's; --no-kl-control has none")
    for k, v in controls.items():
        if args.kl_control and getattr(args, k) is None:
            setattr(args, k, v)
    if args.surrogate is None:
        args.surrogate = DEFAULT_RECIPE["surrogate"] if latent_score else "unclipped"
    if args.surrogate == "clipped" and args.estimator != "score":
        ap.error("--surrogate clipped is the score estimator's surrogate")
    if args.surrogate == "unclipped" and (args.clip_low, args.clip_high) != (CLIP_LOW, CLIP_HIGH):
        ap.error("--clip-low and --clip-high qualify --surrogate clipped")
    if not 0 < args.clip_low < 1 or args.clip_high <= 0:
        ap.error("--clip-low must lie in (0, 1) and --clip-high be positive")
    if args.pairing != "off" and (
            args.arm != "latent" or args.estimator != "score" or args.objective != "maxrl"
            or args.baseline != "group" or args.mask_score or args.think_slots < 1 or args.group < 4 or args.group % 2):
        # The partner baseline needs each row's own thoughts; the level is the group baseline's.
        ap.error("--pairing is the latent arm's score estimator under --objective maxrl and --baseline group, "
                 "with free thinking slots and an even --group of 4 or more")
    if args.thought_baseline == "crossed" and (
            args.arm != "latent" or args.estimator != "score" or args.objective != "maxrl"
            or args.baseline != "group" or args.mask_score or args.think_slots < 1 or args.pairing != "off"
            or args.reward != "marginal"):
        # The rerun needs each row's own thoughts and a horizon: the two runs' answer slots must match.
        ap.error("--thought-baseline crossed is the latent arm's score estimator under --objective maxrl, --baseline "
                 "group and --reward marginal, with free thinking slots and no --pairing")
    if args.bench_samples < REPORT_SAMPLES:
        ap.error(f"--bench-samples must be at least {REPORT_SAMPLES} (main's benchmark-report grid)")
    return args


# -- policies -----------------------------------------------------------------
def action_columns(prompt_width: int, think: int) -> torch.Tensor:
    """The columns of a teacher-forced [prompt, completion][:, :-1] forward
    whose outputs predict the policy's actions: the K free thoughts (the
    outputs one column before them), then every completion slot."""
    if not think:
        return torch.arange(prompt_width - 1, prompt_width - 1)
    cols = think_columns(prompt_width, think)
    return torch.arange(cols.start - 1, cols.stop - 1)


def latent_policy(actor, std_head, ro: Rollout, states: bool = False):
    """(mu, sigma) for every action of ``ro`` (``Rollout.actions``: the free
    thoughts, then the completion latents), both (B, K + A, k),
    teacher-forced on the recorded actions with the rollout's padded layout,
    after the forced latents as the actor's encoder computes them
    (``Rollout.forced_latents``; the recorded ones without prompt tokens);
    with ``states`` also the predictor states (B, K + A, D) that produced
    them."""
    if actor.training:
        raise ValueError("the actor runs in eval mode (BatchNorm keeps its pretrained running statistics)")
    prompt = ro.prompt_latents if ro.prompt_tokens is None else ro.forced_latents(actor, per_group=True)
    z, key_valid, _ = sequence(prompt, ro.prompt_valid, ro.latents, ro.valid)
    positions, mask = ro.layout(key_valid[:, :-1], actor.cfg.max_len)
    if hasattr(actor.predictor.blocks[0], "gate_w"):
        actor.predictor.read_after(think_columns(ro.prompt_latents.shape[1], ro.think))
    h = shared_prefix_states(actor, z[:, :-1], positions, mask, ro.group, ro.shared_columns())
    h = ro.action_outputs(h, ro.shared_columns() - 1)
    mu = actor.mu_proj(h, None, False).float()
    return (mu, std_head(h), h) if states else (mu, std_head(h))


def shared_prefix_states(actor, z, positions, mask, group: int, head: int) -> torch.Tensor:
    """Predictor states of ``z`` (B, T, k) from column ``head - 1`` on (the
    last column of the shared prefix, then every later one), running the
    ``head`` columns a group's rows hold identically once per group: causal,
    they read no later column, so their keys and values serve every row of
    the group. Equal, with an equal gradient, to the full forward's states."""
    caches = actor.new_caches()
    first = actor.predictor(actor.predictor_in(z[::group, :head]), 0, caches, positions[::group, :head],
                            mask[::group, :, :head, :head])[:, -1:].repeat_interleave(group, 0)
    if z.shape[1] == head:
        return first
    for cache in caches:
        cache["k"], cache["v"] = cache["k"].repeat_interleave(group, 0), cache["v"].repeat_interleave(group, 0)
    rest = actor.predictor(actor.predictor_in(z[:, head:]), 0, caches, positions[:, head:], mask[:, :, head:])
    return torch.cat([first, rest], 1)


def token_actions(ro: EpisodeRollout) -> tuple[torch.Tensor, torch.Tensor]:
    """The token policy's actions in order, (B, K + A) ids and validity: the
    K free thinking tokens (always taken), then the completion."""
    if not ro.think:
        return ro.tokens, ro.valid
    thoughts = ro.prompt_tokens[:, think_columns(ro.prompt_tokens.shape[1], ro.think)]
    return torch.cat([thoughts, ro.tokens], 1), torch.cat([torch.ones_like(thoughts, dtype=torch.bool), ro.valid], 1)


def token_logits(lm, ro: EpisodeRollout, temperature: float, states: bool = False):
    """The token policy's logits / temperature for every action of ``ro``
    (``token_actions``), (B, K + A, V), the thinking tokens' restricted to
    text as the free run sampled them; with ``states`` also the hidden
    states (B, K + A, D) that produced them. A carry model resolves its
    prompts' slot chain (right-aligned, one run per row) in as many passes
    as the run is long, exactly as the free run computed it, and
    differentiably through it."""
    if lm.training:
        raise ValueError("the token actor runs in eval mode")
    seq = torch.cat([ro.prompt_tokens, ro.tokens], 1)
    key_valid = torch.cat([ro.prompt_valid, torch.ones_like(ro.valid)], 1)
    positions, mask = padded_layout(key_valid[:, :-1], lm.body.pos.shape[0])
    chain = {"passes": int((ro.prompt_tokens[0] == lm.slot_id).sum())} if getattr(lm, "carries", False) else {}
    h = lm.hidden(seq[:, :-1], positions=positions, mask=mask, **chain)
    thought = action_columns(ro.prompt_tokens.shape[1], ro.think).to(h.device)
    start = ro.prompt_tokens.shape[1] - 1
    # Divided before the text mask, whose dtype minimum would overflow below 1.
    answer = lm.logits(h[:, start:]).float() / temperature
    logits = torch.cat([think_logits(lm.logits(h[:, thought]).float() / temperature, ro.text_ids), answer], 1) \
        if ro.think else answer
    if states:
        return logits, torch.cat([h[:, thought], h[:, start:]], 1)
    return logits


def crossed_rerun(env, actor, decoder, std_head, prompts, ro, lattice, seed: int, group: int, device) -> torch.Tensor:
    """--thought-baseline crossed: (B,) q(z_{i+1}, eps_i), float64. The pool's seed rerun with every
    row's thoughts forced to the next row's (``maxrl.cross_rows``): forcing replaces a thought
    after its draw, so the stream, and hence each answer draw, is the pool's. Fail closed
    otherwise."""
    actions, _, noise, valid = ro.actions()
    k = ro.think
    crossed = cross_rows(actions[:, :k], group)
    with torch.no_grad():
        rerun = env.rollout(actor, decoder, prompts, std=std_head, group=group, horizon=lattice.horizon,
                            generator=torch.Generator(device=device).manual_seed(seed), think_forced=crossed,
                            think_override=torch.ones(k, dtype=torch.bool))  # read per slot: on the host, no sync
        baseline = expected_exact_match(decoder(rerun.latents).float().log_softmax(-1), rerun.valid, lattice).double()
    r_actions, _, r_noise, r_valid = rerun.actions()
    if not (torch.equal(r_noise[:, k:], noise[:, k:]) and torch.equal(r_valid, valid)
            and torch.equal(r_actions[:, :k], crossed)):
        raise RuntimeError("the crossed rerun is not the pool's answer noise after the next row's thoughts")
    return baseline


def paired_advantage(paired, group: int, think: int, width: int) -> tuple[torch.Tensor, torch.Tensor]:
    """``--pairing``'s (B, width) per-action advantage, the ``think``
    thought columns first, and (B,) decoder weight, in Algorithm 1's sum
    convention under ``trajectory_mean``'s row mean: N times each row's
    coefficient (``maxrl.paired_maxrl_coefficients``)."""
    thought = (group * paired.thought).float()[:, None].expand(-1, think)
    answer = (group * paired.answer).float()[:, None].expand(-1, width - think)
    return torch.cat([thought, answer], 1), (group * paired.decoder).float()


def group_advantage(rewards: torch.Tensor, group: int) -> torch.Tensor:
    """Reward minus its group's mean, per row.

    Including the row's own reward multiplies the expected score gradient
    by (group - 1) / group for conditionally independent group rollouts.
    This fixed scale is distinct from action-dependent length normalization.
    """
    g = rewards.view(-1, group)
    return (g - g.mean(1, keepdim=True)).reshape(-1)


def score_advantage(rewards: torch.Tensor, group: int, baseline: str, values: torch.Tensor | None,
                    width: int) -> torch.Tensor:
    """(B, width) per-slot advantages R - b_t. ``values`` (B, >= width) are
    the critic's V_t before each action (column 0 the prompt's), detached;
    every b_t depends only on other rows and on this row's past."""
    g = rewards.view(-1, group)
    if baseline == "group":
        b = g.mean(1, keepdim=True).expand_as(g).reshape(-1, 1)
    else:
        loo = ((g.sum(1, keepdim=True) - g) / (group - 1)).reshape(-1, 1)
        v = None if values is None else values[:, :width].detach().float()
        b = {"loo": lambda: loo, "critic": lambda: v, "loo_critic": lambda: loo + v - v[:, :1]}[baseline]()
    return (rewards[:, None] - b).expand(-1, width)


def value_advantage(rewards: torch.Tensor, group: int, values: torch.Tensor, coef: float
                    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """(B, W) advantages R - loo - coef * (V_t - V_0) of the value control
    variate, with the (B, W) value changes V_t - V_0 and the (B, 1)
    leave-one-out advantages R - loo. ``values`` (B, W) are the value
    head's predictions of R at each action's state, detached; V_0 is the
    first action's (the same state for the whole group, so the leave-one-out
    mean carries the prompt's level and the head only what the row's own
    earlier actions changed). Every baseline term depends on other rows,
    this row's past and parameters fixed before the batch, never on the
    action it multiplies: the estimator stays unbiased for any coef."""
    g = rewards.view(-1, group)
    loo = (rewards - ((g.sum(1, keepdim=True) - g) / (group - 1)).reshape(-1))[:, None]
    change = values.detach().float() - values[:, :1].detach().float()
    return loo - coef * change, change, loo


def q_features(rewards: torch.Tensor, level: torch.Tensor, c: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """The Q baseline's (B, W, 2) features (c_t - c_0, c_0 - m) and the
    (B, 1) group-baseline advantages G - m. ``level`` (B,) is each row's
    group baseline m, read from the other rows of its group only: the
    leave-one-out mean (``leave_one_out_mean``) under the expected objective,
    MaxRL's m_i (``maxrl.py``) under maxrl. ``c`` (B, W) is the critic's
    E_pi Q(s_t, .) at each action's state, detached; c_0 is the first
    action's, the same state for the whole group.

    The baseline b_t = m + alpha (c_t - c_0) + beta (c_0 - m) (``q_advantage``)
    combines two estimates of the prompt's level, the group's (m) and the
    critic's (c_0), and the critic's change along the row (c_t - c_0): (1, 1)
    is the drill's b_t = c_t, (alpha, 0) the value control variate, (0, 0)
    the group baseline."""
    m = level.float()[:, None]
    c = c.detach().float()
    features = torch.stack([c - c[:, :1], (c[:, :1] - m).expand_as(c)], -1)
    return features, rewards.float()[:, None] - m


def leave_one_out_mean(rewards: torch.Tensor, group: int) -> torch.Tensor:
    """(B,) the mean reward of each row's group without the row."""
    g = rewards.view(-1, group)
    return ((g.sum(1, keepdim=True) - g) / (group - 1)).reshape(-1)


def q_weights(features: torch.Tensor, plain: torch.Tensor, m: torch.Tensor, group: int,
              row_weight: torch.Tensor | None = None) -> torch.Tensor:
    """(B, 2) weights (alpha, beta) per row: the least-squares fit of the
    group-baseline advantage ``plain`` (B, 1) on ``features`` (B, W, 2) over
    the actions under ``m``, cross-fitted on the batch's other groups. With
    ``row_weight`` w (B,), the advantage is w (G - b_t) (MaxRL's N c_i), and
    the fit is weighted by w^2: it minimizes the advantage's own square.

    A group's weights read no row of its own group, and the other groups'
    rows are independent of its actions given the critic fixed before the
    batch, so every b_t still depends on no row's own action: unbiased. The
    fit uses the critic the baseline uses, with no lag from earlier batches.
    The minimum-norm solution, so a feature that has not varied (a fresh
    critic's c_t - c_0 = 0) gets weight 0."""
    scale = m.double() if row_weight is None else m.double() * row_weight.double()[:, None]
    f = features.double() * scale[..., None]
    y = plain.double().expand_as(m) * scale
    # Per-group sums of the normal equations' entries, then each group's complement.
    xx = torch.einsum("bwi,bwj->bij", f, f).view(-1, group, 2, 2).sum(1)
    xy = torch.einsum("bwi,bw->bi", f, y).view(-1, group, 2).sum(1)
    xx, xy = xx.sum(0) - xx, xy.sum(0) - xy
    w = (torch.linalg.pinv(xx, rtol=1e-8, hermitian=True) @ xy[..., None])[..., 0]
    return w.repeat_interleave(group, 0).float()


def q_advantage(features: torch.Tensor, plain: torch.Tensor, weights: torch.Tensor,
                row_weight: torch.Tensor | None = None) -> torch.Tensor:
    """(B, W) advantages w (G - b_t) from ``q_features`` and (B, 2)
    ``q_weights``; w = 1 without ``row_weight`` (B,)."""
    advantage = plain - (features * weights[:, None, :]).sum(-1)
    return advantage if row_weight is None else row_weight.float()[:, None] * advantage


def q_credit_advantage(credit: str, features: torch.Tensor, plain: torch.Tensor, weights: torch.Tensor,
                       q: torch.Tensor, level: torch.Tensor,
                       row_weight: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """(B, W) actor coefficients under --q-credit ``credit`` from the
    unweighted (B, 1) G - m ``plain`` (``q_features``), and (B, W) the group
    baseline's own w (G - m), the variance reduction's reference (N a_i
    under maxrl). Each weights by w once."""
    if credit == "action_value":
        advantage = q_value_advantage(q, level, row_weight)
    else:
        advantage = q_advantage(features, plain, weights, row_weight)
    reference = plain if row_weight is None else row_weight.float()[:, None] * plain
    return advantage, reference.expand_as(advantage)


def q_value_advantage(q: torch.Tensor, level: torch.Tensor, row_weight: torch.Tensor | None = None) -> torch.Tensor:
    """(B, W) --q-credit action_value's coefficients w (Q(s_t, a_t) - m):
    the critic's served (detached, pre-fit) value of each action in place of
    the row's return G, with the level m (B,) and weight w (B,) of the
    objective (MaxRL's m_i and N c_i, functions of the other rows only; or
    the leave-one-out mean and w = 1). m depends on no action of the row, so
    the coefficient's expectation is w E[Q(s_t, a_t) score_t], equal to the
    return's when Q is Q^pi and biased by w E[(Q - Q^pi) score_t]
    otherwise. Under Q = c + u . eps (``BackboneQ``) its expected mean step
    is w (u / sigma) grad mu (Stein's lemma), and the std head's is zero:
    the c - m part is zero-mean noise."""
    w = 1.0 if row_weight is None else row_weight.float()[:, None]
    return w * (q.detach().float() - level.float()[:, None])


def q_fit_tags(rewards: torch.Tensor, level: torch.Tensor, c: torch.Tensor, q: torch.Tensor, m: torch.Tensor,
               group: int, think: int) -> dict:
    """The Q critic's held-out fit on a batch it has not trained on yet: the
    served values (c, Q) (B, W) against each row's return over the credited
    actions ``m``, Q's error against c's (``q/action_r2_heldout``: the share
    of c's error the action term explains), and the prompt-level errors of
    c_0, the group level (B,) and the leave-one-out mean; under ``think``
    free thinking slots also the action R^2 over the thoughts and the answer."""
    g = rewards[:, None].expand_as(c)
    q_err, c_err = masked_mean((g - q).square(), m), masked_mean((g - c).square(), m)
    tags = {"q/mse_heldout": float(q_err), "q/baseline_mse_heldout": float(c_err),
            "q/action_r2_heldout": 1 - float(q_err) / max(float(c_err), 1e-12),
            "q/prompt_mean": float(c[:, 0].mean()),
            "q/prompt_sq_err": float((rewards - c[:, 0]).square().mean()),
            "q/level_prompt_sq_err": float((rewards - level).square().mean()),
            "q/loo_prompt_sq_err": float((rewards - leave_one_out_mean(rewards, group)).square().mean())}
    if think:
        for name, part in (("think", slice(None, think)), ("answer", slice(think, None))):
            mp = m[:, part]
            qp, cp = (masked_mean((g - x)[:, part].square(), mp) for x in (q, c))
            tags[f"q/action_r2_heldout_{name}"] = 1 - float(qp) / max(float(cp), 1e-12)
    return tags


def transition_gate(stats: list[list[float]], window: int, z: float, cos_min: float) -> dict:
    """The stein critic's learnability verdict at the warmup's transition,
    from its last ``window`` updates' pre-step ``stein_tags`` (gain, first u .
    u*, first |u|^2, first |u*|^2), each update's batch fresh: the mean gain
    (unbiased for the action term's MSE reduction over c) must exceed 0 by
    ``z`` standard errors over updates, and the aggregate first-thought cos
    sum u . u* / sqrt(sum |u|^2 sum |u*|^2) must exceed ``cos_min``."""
    if len(stats) < window:
        return {"passed": False, "reason": f"{len(stats)} updates < window {window}", "updates": len(stats)}
    x = np.asarray(stats[-window:], dtype=np.float64)
    gain, se = float(x[:, 0].mean()), float(x[:, 0].std(ddof=1) / math.sqrt(window))
    dot, usq, star = x[:, 1].mean(), x[:, 2].mean(), x[:, 3].mean()
    cos = float(dot / math.sqrt(usq * star)) if usq > 0 and star > 0 else math.nan
    out = {"window": window, "gain": gain, "gain_se": se, "gain_z": gain / se if se > 0 else math.nan,
           "first_cos": cos, "first_u_dot_ustar": float(dot), "first_u_sq": float(usq),
           "first_ustar_sq": float(star), "z_min": z, "cos_min": cos_min}
    failed = [name for name, ok in (("gain", gain > z * se), ("cos", cos > cos_min)) if not ok]
    return out | {"passed": not failed, "reason": ", ".join(failed) or "passed"}


def stein_tags(u: torch.Tensor, d: torch.Tensor, m: torch.Tensor, group: int, think: int) -> dict:
    """The critic's action term against the exact derivatives d (B, W, k) of a
    batch it has not trained on: E[u . d] = E[u . u*] (Stein), so ``gain``
    = 2 u . d - |u|^2 is unbiased for the action term's expected MSE
    reduction over c, and ``cos_lower`` = E[u . d] / sqrt(E|u|^2 E|d|^2), a
    ratio of sample means (consistent, not unbiased), lower-bounds the
    pooled (uncentered) correlation of u with u* when E[u . d] >= 0
    (E|d|^2 >= E|u*|^2) and is an upper bound below 0; at the first thought,
    which a group's rows share, the unbiased |u*|^2 (off-diagonal pairs of
    the group's d_0) and u . u*, whose means over updates give that pooled
    correlation itself (``transition_gate``'s cos)."""
    u, d = u.double(), d.double()
    tags = {}
    regions = [("", m)] + ([("_think", m & (torch.arange(m.shape[1], device=m.device) < think)),
                            ("_answer", m & (torch.arange(m.shape[1], device=m.device) >= think))] if think else [])
    for name, mask in regions:
        if not mask.any():
            continue
        uu, dd = u[mask], d[mask]
        usq, dsq, ud = (float(x) for x in (uu.square().sum(-1).mean(), dd.square().sum(-1).mean(),
                                           (uu * dd).sum(-1).mean()))
        tags |= {f"stein/u_sq{name}": usq, f"stein/d_sq{name}": dsq, f"stein/u_dot_d{name}": ud,
                 f"stein/gain{name}": 2 * ud - usq,
                 f"stein/cos_lower{name}": ud / math.sqrt(usq * dsq) if usq > 0 and dsq > 0 else math.nan}
    d0, u0 = d[:, 0].view(-1, group, d.shape[-1]), u[:, 0].view(-1, group, u.shape[-1])[:, 0]
    total = d0.sum(1)
    star = (total.square().sum(-1) - d0.square().sum((1, 2))) / (group * (group - 1))
    tags["stein/first_ustar_sq"] = float(star.mean())
    tags["stein/first_u_dot_ustar"] = float((u0 * total / group).sum(-1).mean())
    tags["stein/first_u_sq"] = float(u0.square().sum(-1).mean())
    return tags


def q_step(critic, opt, matrix_opt, c: torch.Tensor, u: torch.Tensor, eps: torch.Tensor, rewards: torch.Tensor,
           m: torch.Tensor, tags: dict, target: str = "return", d: torch.Tensor | None = None
           ) -> tuple[torch.Tensor, torch.Tensor]:
    """One step of the Q critic on the batch whose values (c, u) its own
    forward just computed, by ``target``'s regression at every valid action
    (``q_target``: Q on each row's return, MSE, lambda = 1, as the drill's
    critic, or c on it and u on the derivatives d); returns (c, Q) as served
    detached, the ones the baseline serves. Its parameters are its own, so
    no actor parameter receives this gradient. The matrix optimizer's
    momentum is the caller's (``set_matrix_momentum``). Under stein ``q/loss``
    is that target's, with its c and u terms apart (``q/loss_c``, ``q/loss_u``)."""
    q = c + (u * eps.detach().float()).sum(-1)
    loss = q_loss(target, c, u, eps.detach().float(), rewards, m, d)
    if target == "stein":
        tags["q/loss_c"] = float(masked_mean((c.detach() - rewards[:, None]).square(), m))
        tags["q/loss_u"] = float(masked_mean((u.detach() - d).square().sum(-1), m))
    for o in (opt, matrix_opt):
        if o is not None:
            o.zero_grad(set_to_none=True)
    loss.backward()
    backbone = [p for p in critic.backbone.parameters() if p.grad is not None]
    head = list(critic.head.parameters())
    tags.update({"q/loss": float(loss.detach()),
                 "grad/q_backbone": float(torch.linalg.vector_norm(torch.stack(
                     [torch.linalg.vector_norm(p.grad.float()) for p in backbone]))) if backbone else 0.0,
                 "grad/q_head": float(torch.linalg.vector_norm(torch.stack(
                     [torch.linalg.vector_norm(p.grad.float()) for p in head])))})
    for o in (opt, matrix_opt):
        if o is not None:
            o.step()
            o.zero_grad(set_to_none=True)
    # The head's group (``actor_optimizers``' second) apart from the backbone's Adam parameters.
    tags |= adam_snrs(opt, {"q/adam_snr_head": head, "q/adam_snr_backbone": opt.param_groups[0]["params"]})
    return c.detach(), q.detach()


def set_matrix_momentum(opt, it: int, args) -> float:
    """Set NorMuon's momentum for iteration ``it``'s updates: pretraining's
    linear warmup (pretrain.py), (1 - w) start + w end with w = min(1, it /
    warmup), so the first update uses the start value."""
    warm = min(1.0, it / args.matrix_momentum_warmup) if args.matrix_momentum_warmup else 1.0
    momentum = (1 - warm) * args.matrix_momentum_start + warm * args.matrix_momentum
    for group in opt.param_groups:
        group["momentum"] = momentum
    return momentum


def masked_mean(x: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
    m = m.float()
    return (x * m).sum() / m.sum().clamp(min=1)


def trajectory_mean(x: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
    """Sum action contributions per trajectory, then average fixed rows.

    Terminal-reward policy gradients sum stochastic-node contributions.
    Dividing by the realized number of valid actions instead correlates the
    estimator's weight with sampled EOS/length and can change its direction.
    KL, flip rates and supervised token CE still use per-action means.
    """
    return (x * m).sum(dim=-1).mean()


def score_objective(log_ratio: torch.Tensor, advantage: torch.Tensor, m: torch.Tensor,
                    clip: tuple[float, float] | None) -> torch.Tensor:
    """The score surrogate on per-action log ratios (B, A) under ``m``:
    the importance ratio times the advantage, or with ``clip`` (epsilon_low,
    epsilon_high) main's clip-higher PPO objective (``core.clipped_policy_loss``)
    on each action's ratio; either summed over a trajectory's actions and
    averaged over rows (``trajectory_mean``)."""
    if clip is None:
        return trajectory_mean(-advantage * log_ratio.exp(), m)
    # The denominator is the row count: sum over each trajectory's actions, mean over rows.
    return clipped_policy_loss(log_ratio, torch.zeros_like(log_ratio), advantage.expand_as(log_ratio), m, *clip,
                               denominator=log_ratio.new_full((), float(m.shape[0])), estimate_kl=False)[0]


def decode_terms(decoder, behavior, ro: Rollout) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The categorical decoder policy at each answer action's recorded
    latent z: the new decoder's log softmax (B, A, V), and (B, A) each
    KL(Cat_behavior || Cat_new) and the behavior decoder's entropy."""
    new = decoder(ro.latents).float().log_softmax(-1)
    with torch.no_grad():
        old = behavior(ro.latents).float().log_softmax(-1)
    p = old.exp()
    return new, (p * (old - new)).sum(-1), -(p * old).sum(-1)


def latent_terms(actor, std_head, critic, decoder, ro: Rollout, old, target, estimator, region, gold=None,
                 support=None, expected=None, advantage=None, behavior=None, clip=None, lattice=None,
                 decoder_weight=None, direct_actor=False, direct_sigma=False, recorded=False, drafts=None, control=None) -> dict:
    """``objective`` (minimized) and ``kl`` = mean per-latent
    KL(N(mu_old, sigma_old) || N(mu_new, sigma_new)) over valid latents (with
    its mean and scale parts), plus the decoded flip rate of the mean latent
    (no gradient). ``old`` is the (mu, sigma) the batch was drawn from, as
    replayed before the update. ``support`` (B, A) further restricts the
    critic and score terms to slots whose fixed past admits the target.
    Under free thinking every term runs over ``Rollout.actions``: the
    thoughts, then the answer latents (``region`` and ``advantage`` cover
    both); the flip rate stays the decoded answer's. ``behavior``: the
    batch's decoder under ``--train-decoder``, with ``lattice`` the gold
    answers' (``marginal.py``): the objective adds minus the row mean of
    the trained decoder's E[R | z] at the recorded latents (z detached, so
    only the prototypes take it), each row's weighted by ``decoder_weight``
    (B,) if given (detached; ``--objective maxrl``'s N c_i), the per-action KL the categorical's, and
    the flip rate compares the deterministic decisions of the two
    decoders. ``clip`` (epsilon_low,
    epsilon_high): the score surrogate is main's clip-higher PPO objective
    (``score_objective``), and ``log_ratio`` is returned for the
    diagnostics. ``direct_actor``: the actor's score term is replaced by the direct term of MaxRL's reparameterized
    gradient, c_i grad q_i at the rollout's noise, through each answer action's mean only, at the behavior prototypes.
    It omits a slot's effect through later slots and leaves sigma to no gradient (``direct_walk_probe``);
    ``direct_sigma`` gives sigma the same term through sigma(h) eps, so the state-dependent scale follows J too.
    ``drafts`` (layout, each block's coefficients): the same term for each block of thoughts (``drafts.py``).
    ``control`` (w, g): the score term's advantage has w f removed; this adds its expectation (``marginal.linear_control``)."""
    if behavior is not None and (estimator != "score" or lattice is None):
        raise ValueError("the sampled decoder trains under the score estimator, on its gold lattices")
    with torch.set_grad_enabled(estimator != "sft"):  # sft's objective is the gold pass; its KL here is a reading
        mu, std = latent_policy(actor, std_head, ro)
    old_mu, old_std = old
    actions, _, _, valid = ro.actions()
    m = valid & region
    if support is not None and estimator != "sft":
        m = m & support
    if estimator == "pathwise":
        plen = ro.prompt_latents.shape[1]
        z, key_valid, _ = ro.sequence()
        live = torch.cat([z[:, :plen], mu + std * ro.noise], 1)
        h = critic.diagonal(z, live, key_valid)[:, plen:]
        objective = trajectory_mean(-critic.log_prob(h, target[:, None, :]).exp(), m)
    elif estimator == "expected":
        candidates, values = expected
        p = decoder(mu).gather(-1, candidates).log_softmax(-1).exp()
        objective = trajectory_mean(-(p * values).sum(-1), m)
    elif estimator == "score":
        log_ratio = P.log_prob(actions, mu, std) - P.log_prob(actions, old_mu, old_std)
        if advantage is None:
            advantage = group_advantage(ro.rewards, ro.group)[:, None]
        if direct_actor:
            live = direct_q(mu, std if direct_sigma else std.detach(), ro, decoder if behavior is None else behavior, lattice, recorded)
            objective = -(decoder_weight.detach() * live.float()).mean()
            if drafts is not None:
                layout, weights, draft_lattice = drafts
                draft_decoder = decoder if behavior is None else behavior
                for b, weight in enumerate(weights):
                    if weight is None:
                        continue
                    objective = objective - (weight * draft_q(mu, std.detach(), ro, draft_decoder, draft_lattice, layout, b).float()).mean()
        else:
            objective = score_objective(log_ratio, advantage, m, clip)
            if control is not None:
                objective = objective - (control[0] * linear_control(mu[:, ro.think:], control[1], ro.valid).float()).mean()
        if behavior is not None:
            decode_logp, decode_kl, _ = decode_terms(decoder, behavior, ro)
            decoded = expected_exact_match(decode_logp, ro.valid, lattice)
            weight = 1.0 if decoder_weight is None else decoder_weight.detach()
            objective = objective - (weight * decoded.float()).mean()
    else:
        tokens, key_valid, targets = gold
        with torch.no_grad():
            e = actor.encode(tokens)
        if ro.think:
            # The gold answer after the row's own recorded thoughts, detached: the answer queries learn
            # to read the whole history they will run with, and nothing differentiates through a thought.
            cols = think_columns(ro.prompt_latents.shape[1], ro.think)
            taken = key_valid.new_ones(key_valid.shape[0], ro.think)

            def splice(x, fill):
                return torch.cat([x[:, :cols.start], fill, x[:, cols.start:]], 1)

            e = splice(e, ro.prompt_latents[:, cols].detach().to(e.dtype))
            key_valid = splice(key_valid, taken)
            tokens = splice(tokens, tokens.new_zeros(tokens.shape[0], ro.think))
            targets = splice(targets, torch.zeros_like(taken))
            positions, mask = ro.layout(key_valid[:, :-1], actor.cfg.max_len)
        else:
            positions, mask = padded_layout(key_valid[:, :-1], actor.cfg.max_len)
        gold_mu = actor.predict(e[:, :-1], positions=positions, mask=mask, track=False)[0].float()
        objective = F.cross_entropy(decoder(gold_mu[targets]).float(), tokens[:, 1:][targets])
    kl_mean, kl_scale = P.kl(old_mu, old_std, mu, std)
    total = kl_mean + kl_scale
    k = ro.think
    if behavior is not None:
        total = total + F.pad(decode_kl, (k, 0))
    with torch.no_grad():
        flips = masked_mean((decoder(mu[:, k:].detach()).argmax(-1)
                             != (decoder if behavior is None else behavior)(old_mu[:, k:]).argmax(-1)).float(),
                            ro.valid)
    out = {"objective": objective, "kl": masked_mean(total, valid),
           "kl_mean": masked_mean(kl_mean, valid).detach(), "kl_scale": masked_mean(kl_scale, valid).detach(),
           "flip_rate": flips, "kl_valid": valid,
           "kl_actions": {"": total.detach(), "_mean_part": kl_mean.detach(), "_scale_part": kl_scale.detach()}}
    if behavior is not None:
        out["kl_decoder"] = masked_mean(decode_kl.detach(), ro.valid)
        out["decoder_expected_reward"] = decoded.detach().mean()
        out["kl_actions"]["_decoder_part"] = F.pad(decode_kl.detach(), (k, 0))
    if clip is not None:
        out |= {"log_ratio": log_ratio.detach(), "advantage": advantage.detach().expand_as(log_ratio), "mask": m}
    if k:
        total = total.detach()
        out |= {"kl_think": total[:, :k].mean(), "kl_answer": masked_mean(total[:, k:], ro.valid)}
    return out


def token_terms(lm, ro: EpisodeRollout, old_logp, temperature, estimator, gold=None, advantage=None,
                clip=None) -> dict:
    """As ``latent_terms``, over ``token_actions`` (free thinking tokens,
    then the completion); ``advantage`` (B, K + A) defaults to the group
    mean's, and ``clip`` is as there. The KL and flip rate run over every
    action."""
    logits = token_logits(lm, ro, temperature)
    logp = logits.log_softmax(-1)
    actions, valid = token_actions(ro)
    if estimator == "score":
        taken = actions[..., None]
        log_ratio = (logp.gather(-1, taken) - old_logp.gather(-1, taken))[..., 0]
        if advantage is None:
            advantage = group_advantage(ro.rewards, ro.group)[:, None]
        objective = score_objective(log_ratio, advantage, valid, clip)
    else:
        tokens, key_valid, targets = gold
        positions, mask = padded_layout(key_valid[:, :-1], lm.body.pos.shape[0])
        gold_logits = lm(tokens[:, :-1], positions=positions, mask=mask).float()
        ce = F.cross_entropy(gold_logits.transpose(1, 2), tokens[:, 1:], reduction="none")
        objective = masked_mean(ce, targets)
    per = (old_logp.exp() * (old_logp - logp)).sum(-1)
    kl = masked_mean(per, valid)
    with torch.no_grad():
        flips = masked_mean((logp.argmax(-1) != old_logp.argmax(-1)).float(), valid)
    out = {"objective": objective, "kl": kl, "flip_rate": flips, "kl_valid": valid, "kl_actions": {"": per.detach()}}
    if clip is not None:
        out |= {"log_ratio": log_ratio.detach(), "advantage": advantage.detach().expand_as(log_ratio), "mask": valid}
    if ro.think:
        k = ro.think
        out |= {"kl_think": per[:, :k].detach().mean(), "kl_answer": masked_mean(per[:, k:].detach(), ro.valid),
                "flip_answer": masked_mean((logp[:, k:].argmax(-1) != old_logp[:, k:].argmax(-1)).float(), ro.valid)}
    return out


# -- the expected objective (frozen diagnostic only) ----------------------------
def candidate_tokens(decoder, mu: torch.Tensor, k: int) -> torch.Tensor:
    """(B, A, k) the most likely tokens at each slot's mean."""
    with torch.no_grad():
        return decoder(mu).topk(k, dim=-1).indices


def candidate_values(critic, ro: Rollout, candidates: torch.Tensor, prototypes: torch.Tensor,
                     target: torch.Tensor) -> torch.Tensor:
    """(B, A, k) p_C(a* | z_<t, c_v) for each slot's candidates: one
    diagonal pass per candidate rank, the slot's own input set to the
    candidate's prototype over the fixed recorded history."""
    plen = ro.prompt_latents.shape[1]
    z, key_valid, _ = ro.sequence()
    out = []
    with torch.no_grad():
        for j in range(candidates.shape[-1]):
            live = torch.cat([z[:, :plen], prototypes[candidates[..., j]].float()], 1)
            h = critic.diagonal(z, live, key_valid)[:, plen:]
            out.append(critic.log_prob(h, target[:, None, :]).float().exp())
    return torch.stack(out, -1)


# -- telemetry ----------------------------------------------------------------
SUMMARY_KEYS = ("reward_mean", "exact_accuracy", "within_group_reward_std", "mixed_group_fraction", "ended_fraction",
                "actions_per_trajectory", "length_reward_covariance")


def rollout_tags(ro, prompts: Episodes, end_answer: int) -> dict:
    """main's pool tags (``rollout_tensorboard_metrics``): reward, its
    within-group spread, termination and length, overall and per source
    (DeepMind module), plus the mixed-group fraction main leaves to the
    within-group spread. Deferred (``telemetry.resolve``).

    Every summary (the pool's, then each source's in name order) is one
    segment of the same reductions: each prompt group's sums, then one
    product with the segments' (S, P) membership weights, in float64. The
    group means and spreads are the float32 ones, so the mixed-group test
    reads the same numbers; the length-reward covariance is
    E[n r] - E[n] E[r] within each segment."""
    group = ro.group
    rewards = ro.rewards.float()
    lengths = ro.valid.sum(1).float()
    ended = (ro.tokens == end_answer).any(1).float()
    parsed = to_device(torch.tensor([a is not None for a in ro.answers], dtype=torch.float32), rewards.device)
    names = sorted(set(prompts.modules))
    # Membership weights (2, S, P): 1 / rows of the segment for a row mean, 1 / prompts for a group mean.
    column = {module: 1 + i for i, module in enumerate(names)}
    member = np.zeros((1 + len(names), len(prompts)))
    member[0] = 1.0
    member[[column[m] for m in prompts.modules], np.arange(len(prompts))] = 1.0
    per_prompt = member.sum(1, keepdims=True)
    weights = to_device(torch.from_numpy(np.stack([member / (per_prompt * group), member / per_prompt])),
                        rewards.device)
    r = rewards.view(-1, group)
    mean = r.mean(1)
    x = torch.stack([r, ended.view(-1, group), lengths.view(-1, group)], 2).double()
    row_sums = torch.cat([x, x[..., 2:] * x[..., :1]], 2).sum(1)  # (P, 4): r, ended, n, n r
    group_stats = torch.stack([r.std(1, unbiased=False), ((mean > 0) & (mean < 1)).float()], 1).double()  # (P, 2)
    row_means, group_means = weights[0] @ row_sums, weights[1] @ group_stats
    reward, ended_mean, length = row_means[:, 0], row_means[:, 1], row_means[:, 2]
    covariance = row_means[:, 3] - length * reward
    table = torch.stack([reward, reward, group_means[:, 0], group_means[:, 1], ended_mean, length, covariance], 1)
    whole = dict(zip(SUMMARY_KEYS, table[0]))
    tags = {"reward/mean": whole["reward_mean"], "reward/exact_accuracy": whole["exact_accuracy"],
            "reward/within_group_std": whole["within_group_reward_std"],
            "reward/exact_within_group_std": whole["within_group_reward_std"],
            "reward/mixed_group_fraction": whole["mixed_group_fraction"],
            "reward/ended_fraction": whole["ended_fraction"],
            "reward/answer_format_fraction": parsed.mean(),
            "behavior/actions_per_trajectory": whole["actions_per_trajectory"],
            "behavior/length_reward_covariance": whole["length_reward_covariance"]}
    for module in names:
        tags |= {f"source/{module}/{key}": value for key, value in zip(SUMMARY_KEYS, table[column[module]])}
    return tags


def projection(ro: Rollout, end_answer: int, pad: int) -> Rollout:
    """A horizon rollout (``--reward marginal``) as its argmax decode reads:
    each row's slots up to its first projected ``</answer>``, graded. Its
    reward is the argmax run's on the same draws (a correct argmax decode
    ends within the horizon); its ended, format and length tags count only
    the horizon's slots, where an argmax run would decode on to
    ``max_answer``."""
    ended = (ro.tokens == end_answer) & ro.valid
    before = (ended.cumsum(1) - ended.long()) == 0
    return dataclasses.replace(ro, valid=ro.valid & before,
                               tokens=ro.tokens.masked_fill(~before, pad))


def thought_tags(ro: Rollout, old_mu: torch.Tensor, old_std: torch.Tensor) -> dict:
    """main's ``behavior/thought_*`` tags of the state-dependent Gaussian,
    over valid latents: the mean component std, the vector-level magnitude
    sqrt(sum sigma^2), the realized noise norm, and the spread across states
    of the mean log std (zero while the std head is state-independent),
    over every action; under free thinking also the thoughts' own std and
    the spread of the thoughts across the rows of a group (the realized
    diversity of what each attempt thought). Deferred (``telemetry.resolve``)."""
    actions, _, _, v = ro.actions()
    log_std = old_std.log().mean(-1)
    mean_log = masked_mean(log_std, v)
    tags = {"behavior/thought_component_std": masked_mean(old_std.mean(-1), v),
            "behavior/thought_sigma_vector": masked_mean(old_std.square().sum(-1).sqrt(), v),
            "behavior/sampled_noise_norm": masked_mean((actions - old_mu).norm(dim=-1), v),
            "behavior/thought_log_std_state_spread": masked_mean((log_std - mean_log).square(), v).sqrt()}
    if ro.think:
        k = ro.think
        thoughts = actions[:, :k].view(-1, ro.group, k, actions.shape[-1])
        tags |= {"behavior/think_component_std": old_std[:, :k].mean(),
                 "behavior/think_norm": actions[:, :k].norm(dim=-1).mean(),
                 "behavior/think_group_spread": (thoughts - thoughts.mean(1, keepdim=True)).norm(dim=-1).mean(),
                 "behavior/think_mean_drift": (old_mu[:, 1:k] - old_mu[:, :k - 1]).norm(dim=-1).mean()
                 if k > 1 else 0.0}
    return tags


def policy_parameters(arm: str, actor, decoder, train_encoder: bool = False,
                      train_decoder: bool = False) -> tuple[list, dict[str, list]]:
    """The actor's trained parameters (the std head's apart), set to require
    gradients: ``ACTOR_MODULES``, the encoder's under ``train_encoder``, the
    prototype decoder's under ``train_decoder``, all under the trust
    region's one rate. Also the extra groups (``encoder``, ``decoder``) by
    name, for their gradient norms and displacements. Every other
    parameter is left as it is."""
    params = [p for name in ACTOR_MODULES[arm] for p in getattr(actor, name).parameters()]
    if arm == "token":
        # The body's parameters exclude the tied embedding, which stays frozen.
        assert all(p is not actor.embed.weight for p in params)
    extra = {}
    if train_encoder:
        extra["encoder"] = [p for name in ENCODER_MODULES for p in getattr(actor, name).parameters()]
    if train_decoder:
        extra["decoder"] = [decoder.prototypes]
    params += [p for group in extra.values() for p in group]
    for p in params:
        p.requires_grad_(True)
    return params, extra


def actor_optimizers(actor, params: list, std_params: list, *, optimizer: str, actor_lr: float,
                     std_lr: float, matrix_lr: float | None = None, fused: bool = True,
                     gate_params: tuple = (), gate_lr: float | None = None):
    """Route only RL-owned parameters using pretraining's matrix geometry.

    The Adam optimizer keeps actor and std groups at their independent rates;
    the optional NorMuon owns hidden linears, including fused QKV blocks.
    Interface layers and an external decoder remain in the actor Adam group.
    """
    matrix_opt = None
    adam_params = params
    if optimizer == "normuon":
        interface = actor.interface_layers() if hasattr(actor, "interface_layers") else ()
        matrices, splits, _ = split_parameters(actor, interface)
        owned = {id(p) for p in params if p.requires_grad}
        matrices = [p for p in matrices if id(p) in owned]
        matrix_ids = {id(p) for p in matrices}
        splits = {p: k for p, k in splits.items() if id(p) in matrix_ids}
        adam_params = [p for p in params if id(p) not in matrix_ids]
        if matrices:
            matrix_opt = NorMuon(matrices, lr=MATRIX_LR_RATIO * actor_lr if matrix_lr is None else matrix_lr,
                                 weight_decay=WEIGHT_DECAY, splits=splits)
    elif optimizer != "adamw":
        raise ValueError(f"unknown actor optimizer: {optimizer}")
    gates = {id(p) for p in gate_params}
    groups = [{"params": [p for p in adam_params if id(p) not in gates], "lr": actor_lr}]
    if std_params:
        groups.append({"params": std_params, "lr": std_lr})
    if gate_params:
        groups.append({"params": list(gate_params), "lr": gate_lr})
    return torch.optim.AdamW(groups, weight_decay=WEIGHT_DECAY, fused=fused), matrix_opt


def grad_norms(actor, std_head, arm: str, extra: dict | None = None) -> dict:
    """main's ``grad/*``: pre-step gradient norms per parameter group, read
    from the step's own ``.grad``; ``extra`` adds named parameter lists.
    Deferred (``telemetry.resolve``): each group's per-parameter squared
    norms summed on the host, in parameter order."""
    out = {}
    groups = {name: [p for module in modules for p in getattr(actor, module).parameters()]
              for name, modules in GRAD_GROUPS[arm].items()}
    if std_head is not None:
        groups["thought_std"] = list(std_head.parameters())
    groups |= extra or {}
    for name, params in groups.items():
        out[f"grad/{name}"] = HostReduce(tuple(p.grad.square().sum() for p in params if p.grad is not None),
                                         lambda squares: math.sqrt(sum(squares)))
    return out


def estimator_agreement(objective: torch.Tensor, params, terms, support) -> dict:
    """Cosines, over the actor's parameters, between the step's pathwise
    gradient and (a) the score-function gradient of the same batch, an
    unbiased but noisy estimate of the same reward gradient, and (b) the
    pathwise gradient without the support mask. A critic whose slopes point
    along the reward gradient keeps (a) positive on average across steps."""
    def flat(loss):
        grads = torch.autograd.grad(loss, params, retain_graph=True, allow_unused=True)
        return torch.cat([(torch.zeros_like(p) if g is None else g).flatten() for p, g in zip(params, grads)])

    pathwise, score = flat(objective), flat(terms("score", None))
    # A batch without a mixed group has an exactly zero score gradient: no cosine.
    out = {"debug/cos_pathwise_score": float(F.cosine_similarity(pathwise, score, dim=0))} if score.any() else {}
    if support is not None:
        out["debug/cos_pathwise_unmasked"] = float(F.cosine_similarity(pathwise, flat(terms("pathwise", None)), dim=0))
    return out


def baseline_agreement(objective: torch.Tensor, params, control: torch.Tensor) -> dict:
    """Cosine and norm ratio, over the actor's parameters, between the
    step's score gradient and the group-baseline, unmasked control's on the
    same batch (the group mean, or MaxRL's N a_i): both are unbiased for the
    same objective, so they differ only by noise the baseline or mask
    removed or added."""
    def flat(loss):
        grads = torch.autograd.grad(loss, params, retain_graph=True, allow_unused=True)
        return torch.cat([(torch.zeros_like(p) if g is None else g).flatten() for p, g in zip(params, grads)])

    mine, theirs = flat(objective), flat(control)
    if not theirs.any() or not mine.any():
        return {}
    return {"debug/cos_score_group": float(F.cosine_similarity(mine, theirs, dim=0)),
            "debug/norm_ratio_score_group": float(mine.norm() / theirs.norm())}


SNR_CHUNK = 1 << 24


def _numel_chunks(tensors: list, limit: int) -> list[list[int]]:
    """Consecutive index runs of ``tensors`` holding at most ``limit``
    elements each (a larger tensor alone)."""
    chunks, size = [[]], 0
    for i, t in enumerate(tensors):
        if chunks[-1] and size + t.numel() > limit:
            chunks.append([])
            size = 0
        chunks[-1].append(i)
        size += t.numel()
    return chunks


def adam_snrs(opt, groups: dict[str, list]) -> dict:
    """Each named parameter list's mean |m_hat| / sqrt(v_hat), deferred
    (``telemetry.resolve``); the bias corrections need the step counts on
    the host, read for every parameter in one copy. Each stepped parameter's
    sum of ratios runs once, over every group's parameters together, as
    multi-tensor (``_foreach``) ops and one float64 norm; each group's mean
    is then one product with its (G, P) membership weights 1 / numel."""
    b1, b2 = opt.param_groups[0]["betas"]
    stated = {name: [p for p in params if opt.state.get(p) and "exp_avg" in opt.state[p]]
              for name, params in groups.items()}
    unique = list({id(p): p for params in stated.values() for p in params}.values())
    if not unique:
        return {name: 0.0 for name in groups}
    states = [opt.state[p] for p in unique]
    steps = read([torch.as_tensor(st["step"]) for st in states])
    norms = []
    # Chunks of at most SNR_CHUNK elements bound the m_hat and v_hat temporaries (a few launches per chunk).
    for chunk in _numel_chunks([st["exp_avg"] for st in states], SNR_CHUNK):
        m = torch._foreach_div([states[i]["exp_avg"] for i in chunk], [1 - b1 ** steps[i] for i in chunk])
        v = torch._foreach_div([states[i]["exp_avg_sq"] for i in chunk], [1 - b2 ** steps[i] for i in chunk])
        torch._foreach_sqrt_(v)
        torch._foreach_add_(v, 1e-12)
        torch._foreach_abs_(m)
        torch._foreach_div_(m, v)
        norms += torch._foreach_norm(m, 1, dtype=torch.float64)  # each parameter's sum of |m| / (sqrt v + eps)
        del m, v
    sums = torch.stack(norms)
    at = {id(p): i for i, p in enumerate(unique)}
    weights = np.zeros((len(groups), len(unique)))
    for g, params in enumerate(stated.values()):
        den = max(sum(p.numel() for p in params), 1)
        for p in params:  # a parameter listed twice counts twice, as its sum and numel do
            weights[g, at[id(p)]] += 1.0 / den
    snr = to_device(torch.from_numpy(weights), sums.device) @ sums
    return dict(zip(groups, snr))


def clip_tags(terms: dict, clip: tuple[float, float], when: str) -> dict:
    """The clipped surrogate's ratios r = pi_new / pi_old over its credited
    actions (``latent_terms``/``token_terms`` with ``clip``): their mean and
    range, the fraction outside [1 - epsilon_low, 1 + epsilon_high] (main's
    clip fraction), the fraction where the clip binds (the gradient it cut
    off: r above the band at A > 0, below it at A < 0; an action with A = 0
    has none), and the k3 estimate of KL(old || new) on the sampled actions.
    Uncredited slots are zeroed first, so a padding slot's ratio cannot
    reach the tags. Deferred (``telemetry.resolve``)."""
    m = terms["mask"]
    log_ratio, advantage = torch.where(m, terms["log_ratio"], 0.0), terms["advantage"]
    low, high = math.log1p(-clip[0]), math.log1p(clip[1])
    outside = (log_ratio < low) | (log_ratio > high)
    binds = (advantage > 0) & (log_ratio > high) | (advantage < 0) & (log_ratio < low)
    ratio = log_ratio[m].exp()
    return {f"ratio/{when}_mean": ratio.mean(), f"ratio/{when}_max": ratio.max(), f"ratio/{when}_min": ratio.min(),
            f"clip/{when}_fraction": masked_mean(outside.float(), m),
            f"clip/{when}_binding_fraction": masked_mean(binds.float(), m),
            f"kl/{when}_k3": masked_mean(torch.expm1(log_ratio) - log_ratio, m)}


KL_QUANTILES = (0.5, 0.9, 0.99)
# The per-action KL a latent step should stay under: a reported threshold, never
# a clamp (on the token arm's categorical KL it is the same number, not the same scale).
KL_SPIKE = 0.03


def kl_spread_tags(terms: dict) -> dict:
    """The per-state-action KL(pi_old || pi_new) behind the logged batch mean
    (``latent_terms``/``token_terms``): its quantiles and maximum over the
    valid actions, for the total and (latent arm) its mean and scale parts,
    the fraction of actions above ``KL_SPIKE`` and the action column of the
    maximum (the K thoughts first, then the answer slots). Under
    --train-decoder the total also holds the decoder part (answer slots).
    Deferred (``telemetry.resolve``)."""
    valid = terms["kl_valid"]
    # One host read for the valid actions' flat indices (each boolean index would be its own), the
    # same elements in the same row-major order.
    index = valid.flatten().nonzero().squeeze(1)
    if not index.numel():
        return {}
    parts = terms["kl_actions"]
    v = torch.stack([kl.flatten().index_select(0, index).float() for kl in parts.values()])
    quantiles = to_device(torch.tensor(KL_QUANTILES, dtype=v.dtype), v.device)
    stats = torch.cat([torch.quantile(v, quantiles, dim=1).T, v.amax(1, keepdim=True)], 1)
    out = {}
    for part, row in zip(parts, stats):
        out |= {f"kl/post_update_action{part}_p{round(100 * p)}": x for p, x in zip(KL_QUANTILES, row)}
        out[f"kl/post_update_action{part}_max"] = row[-1]
    total = parts[""]
    out["kl/post_update_action_above_spike_fraction"] = masked_mean((total > KL_SPIKE).float(), valid)
    out["kl/post_update_action_max_column"] = total.masked_fill(~valid, -math.inf).amax(0).argmax()
    return out


def lr_factor(kl: float, target: float, low: float, high: float) -> float:
    """sqrt(target / KL) clamped to [low, high] (KL is quadratic in a small step)."""
    return min(high, max(low, (target / kl) ** 0.5)) if kl > 0 else high


class Snapshot:
    """The actor's trainable weights and optimizer state, to undo a step."""

    def __init__(self, params, opt):
        self.params = [p.detach().clone() for p in params]
        self.opt = copy.deepcopy(opt.state_dict())

    def restore(self, params, opt):
        with torch.no_grad():
            for p, q in zip(params, self.params):
                p.copy_(q)
        rates = [g["lr"] for g in opt.param_groups]
        opt.load_state_dict(self.opt)
        for g, lr in zip(opt.param_groups, rates):
            g["lr"] = lr


# -- benches and reports -----------------------------------------------------------
def majority_correct(answers: list, target: str) -> float:
    """maj@k with main's random tie-break, in expectation: 1 / (tied modes)
    if the target is a most frequent parsed answer, else 0."""
    counts: dict[str, int] = {}
    for a in answers:
        if a is not None:
            counts[a] = counts.get(a, 0) + 1
    if not counts:
        return 0.0
    top = max(counts.values())
    modes = [a for a, c in counts.items() if c == top]
    return 1.0 / len(modes) if target in modes else 0.0


def decide(arm: str, actor, decoder, std_head, env: TextEnv, episodes: Episodes, samples: int, seed: int,
           temperature: float | None = None, decode_sample: bool = False, value_head=None,
           decoder_residual: float | None = None, drafts: DraftLayout | None = None) -> dict:
    """Every prompt of ``episodes`` decided once deterministically (mean
    latents / greedy, the whole panel in one batch, as the earlier fork's
    outcomes were) and ``samples`` times from the training policy (the latent
    std head's draws / tokens at the training ``temperature``), in chunks of
    ``BENCH_CHUNK`` prompts with a fixed seed per chunk (common random
    numbers across benches and arms; ``decode_sample``: the latent draws
    decode by sampling, on a stream of their own). Per prompt: the deterministic answer,
    reward and token count, and the sampled ones (with their report views
    for the ``report_problems``)."""
    device = next(actor.parameters()).device
    vocab = episodes.vocab
    shown = set(report_problems(episodes))
    out = {k: [] for k in ("answer", "reward", "length", "ended", "text",
                           "sampled_answers", "sampled_rewards", "sampled_lengths", "sampled_ended", "sampled_text")}
    if arm == "latent":
        det = env.rollout(actor, decoder, episodes)
        if drafts is not None:
            out["draft_answers"] = draft_answers(det, decoder, vocab, drafts)
    else:
        det = env.token_rollout(actor, episodes)
    runs = [(det, 1, False, 0, episodes)]
    for c, start in enumerate(range(0, len(episodes), BENCH_CHUNK)):
        part = episodes.select(np.arange(start, min(start + BENCH_CHUNK, len(episodes))))
        gen = torch.Generator(device=device).manual_seed(seed + c)
        if arm == "latent":
            tokens_gen = torch.Generator(device=device).manual_seed(DECODE_SEED_DOMAIN + seed + c) \
                if decode_sample else None
            sam = env.rollout(actor, decoder, part, std=std_head, generator=gen, group=samples,
                              decode_generator=tokens_gen, noise_map=None if decoder_residual is None
                              else decoder_residual_map(decoder, decoder_residual, gen))
        else:
            sam = env.token_rollout(actor, part, temperature=temperature, generator=gen, group=samples)
        runs.append((sam, samples, True, start, part))
    for ro, per, sampled, start, part in runs:
        tokens, valid = ro.tokens.cpu(), ro.valid.cpu()
        rows = valid.sum(1).tolist()
        ended = (tokens == vocab.end_answer).any(1).tolist()
        # Report views for the shown prompts' policy draws (the report shows no deterministic run).
        thoughts = think_ids(ro, decoder) if sampled else None
        latent = isinstance(ro, Rollout)
        text = [attempt_view(vocab, tokens[i][valid[i]].tolist(), thoughts and thoughts[i], latent, env.corpus.slots)
                if sampled and start + i // per in shown else None for i in range(len(valid))]
        if sampled and latent:
            credit = action_credit_rows(actor, std_head, value_head, ro, latent_policy)
            if credit is not None:
                for i, view in enumerate(text):
                    if view is not None:
                        attach_action_credit(view, vocab, tokens[i][valid[i]].tolist(), credit[i], ro.think)
        rewards = ro.rewards.cpu().tolist()
        names = ("sampled_answers", "sampled_rewards", "sampled_lengths", "sampled_ended", "sampled_text") \
            if sampled else ("answer", "reward", "length", "ended", "text")
        for name, values in zip(names, (ro.answers, rewards, rows, ended, text)):
            out[name] += [values[i * per:(i + 1) * per] for i in range(len(part))] if sampled else values
    return out


def bench_metrics(decided: dict, targets: list[str]) -> dict:
    """main's bench metrics on the sampled draws (avg@k as ``accuracy``,
    maj@k, pass@k, group spread), plus the deterministic decision's."""
    sampled = np.array(decided["sampled_rewards"], dtype=np.float64)
    mean = sampled.mean(1)
    return {"accuracy": float(sampled.mean()), "policy_accuracy": float(sampled.mean()),
            "majority_accuracy": float(np.mean([majority_correct(a, t)
                                                for a, t in zip(decided["sampled_answers"], targets)])),
            "pass_at_samples": float((sampled.max(1) > 0).mean()),
            "prompt_any_correct_fraction": float((mean > 0).mean()),
            "prompt_mixed_reward_fraction": float(((mean > 0) & (mean < 1)).mean()),
            "within_group_reward_std": float(sampled.std(1).mean()),
            "ended_fraction": float(np.mean(decided["sampled_ended"])),
            "deterministic_accuracy": float(np.mean(decided["reward"])),
            "deterministic_ended_fraction": float(np.mean(decided["ended"])),
            "deterministic_actions_per_trajectory": float(np.mean(decided["length"]))}


def report_problems(episodes: Episodes) -> list[int]:
    """The panel prompts main's benchmark report shows: each module's first
    (a panel lists a module's prompts in a random draw order, so this is one
    random prompt per module). The complete outcomes are in the bench's
    ``outcomes_*.jsonl``; the report only illustrates them."""
    first: dict[str, int] = {}
    for i, module in enumerate(episodes.modules):
        first.setdefault(module, i)
    return sorted(first.values())


def bench_attempts(decided: dict, episodes: Episodes) -> list[dict]:
    """main's benchmark-report grid: the ``report_problems``, their first
    ``REPORT_SAMPLES`` policy draws."""
    return [{"problem_index": n, "sample_index": j, "dataset_index": f"{episodes.modules[i]}:{i}",
             "ground_truth": episodes.answers[i], "prompt": episodes.questions[i],
             "correct": bool(decided["sampled_rewards"][i][j] == 1), "terminated": bool(decided["sampled_ended"][i][j]),
             **decided["sampled_text"][i][j],
             "parsed_answer": decided["sampled_answers"][i][j], "answer_style": "exact_string"}
            for n, i in enumerate(report_problems(episodes)) for j in range(REPORT_SAMPLES)]


def think_ids(ro, decoder=None) -> list[list[int]] | None:
    """Each row's free thoughts as ids, for reports: the token arm's
    thinking tokens; the latent arm's thoughts projected through the frozen
    decoder at argmax, a reading computed for the report only (the run
    feeds the latents back undecoded). None without free thinking."""
    if not ro.think:
        return None
    if isinstance(ro, Rollout):
        with torch.no_grad():
            return decoder(ro.actions()[0][:, :ro.think]).argmax(-1).cpu().tolist()
    return token_actions(ro)[0][:, :ro.think].cpu().tolist()


def _stream_segments(vocab, ids: list[int], kind: str) -> list[dict]:
    """main's display segments (``emitted_display_segments``) of ``ids``:
    text runs, and each special as a chip by its role, split on ids."""
    roles = {vocab.eot: "eos", vocab.think: "think_open", vocab.end_think: "think_close",
             vocab.answer: "answer_open", vocab.end_answer: "answer_close"}
    segments, run = [], []
    for i in [*ids, None]:
        if i is not None and 0 <= i < vocab.text_ids:
            run.append(i)
            continue
        if run:
            segments.append({"kind": kind, "text": vocab.render(run)})
            run = []
        if i is not None:
            segments.append({"kind": "special", "role": roles.get(i, "special"), "text": vocab.render([i]),
                             "source": kind})
    return segments


def attempt_view(vocab, emitted: list[int], thought: list[int] | None, latent: bool, forced_slots: int = 0) -> dict:
    """An attempt as main's reports show it. The stream
    (``emitted_segments``) is what the run fed and emitted: the forced
    ``<think>`` (and ``forced_slots`` SLOT tokens, a forced-slot corpus's),
    the free thoughts, the forced ``</think> <answer>``, then the decoded
    answer tokens. The token arm's thoughts are generated tokens and appear
    as text. The latent arm's are latents the run never decodes, so the
    stream shows one chip for them, and their argmax projections
    (``think_ids``) go to the separate ``latent_projection``, which the
    reports render apart and label as not generated text.
    ``emitted_text`` and ``emitted_token_count`` hold the generated tokens
    only: the answer's, after the token arm's thoughts."""
    k = len(thought) if thought is not None else 0
    segments = _stream_segments(vocab, [vocab.think, *[vocab.slot] * forced_slots], "prefix")
    if latent and k:
        segments.append({"kind": "special", "role": "latent", "text": f"{k} latent thoughts", "source": "policy"})
    elif k:
        segments += _stream_segments(vocab, thought, "text")
    segments += _stream_segments(vocab, [vocab.end_think, vocab.answer], "prefix")
    segments += _stream_segments(vocab, emitted, "text")
    generated = emitted if latent or not k else [*thought, *emitted]
    view = {"emitted_text": vocab.render(generated), "emitted_segments": segments,
            "emitted_token_count": len(generated)}
    if latent and k:
        view["latent_projection"] = [vocab.render([i]) for i in thought]
    return view


def rollout_capture(step: int, metrics_step: int, ro, prompts: Episodes, decoder=None, forced_slots: int = 0,
                    action_credit=None) -> dict:
    """main's training rollout capture (``rollout_report``): per source, one
    correct and one incorrect trajectory, each the pool's matching row with
    the smallest hash of (step, prompt, row); ``forced_slots`` as in
    ``attempt_view``."""
    group, vocab = ro.group, prompts.vocab
    rewards = ro.rewards.cpu().tolist()
    tokens, valid = ro.tokens.cpu(), ro.valid.cpu()
    thoughts = think_ids(ro, decoder)
    latent = isinstance(ro, Rollout)
    picked: dict[tuple[str, str], tuple[bytes, int]] = {}
    offered: dict[str, int] = {}
    for p in range(len(prompts)):
        source = prompts.modules[p]
        offered[source] = offered.get(source, 0) + 1
        for row in range(p * group, (p + 1) * group):
            label = LABELS[0] if rewards[row] == 1.0 else LABELS[1]
            key = _pick_key(step, prompts.questions[p], row - p * group)
            if (source, label) not in picked or key < picked[(source, label)][0]:
                picked[(source, label)] = (key, row)
    sources = sorted(offered)
    samples = []
    for source in sources:
        for label in LABELS:
            if (source, label) not in picked:
                continue
            row = picked[(source, label)][1]
            p = row // group
            group_rewards = rewards[p * group:(p + 1) * group]
            emitted = tokens[row][valid[row]].tolist()
            view = attempt_view(vocab, emitted, thoughts and thoughts[row], latent, forced_slots)
            if action_credit is not None:
                attach_action_credit(view, vocab, emitted, action_credit[row], ro.think)
            samples.append({"source": source, "label": label, "prompt": prompts.questions[p],
                            "ground_truth": prompts.answers[p], "reward": rewards[row],
                            "group_correct": int(sum(r == 1.0 for r in group_rewards)), "group_size": group,
                            "group_mean_reward": sum(group_rewards) / group,
                            "terminated": vocab.end_answer in emitted,
                            "structural_format_ok": ro.answers[row] is not None,
                            "parsed_answer": ro.answers[row],
                            **view,
                            "middle_truncated": False})
    return {"schema": "training_rollout_samples/v1", "step": step, "metrics_step": metrics_step,
            "sources": sources, "groups_offered": offered, "samples": samples}


def purge_bench_after(directory: Path, step: int) -> int:
    """Drop the dev benches newer than a resumed checkpoint at ``step`` (their
    outcomes and main's answer history) and re-render main's latest report
    from the newest bench kept. Returns the number of files removed."""
    removed = 0
    for path in directory.glob("outcomes_dev_iter*.jsonl"):
        if int(path.stem.removeprefix("outcomes_dev_iter")) > step:
            path.unlink()
            removed += 1
    history = directory / "bench_answers"
    kept = []
    for path in sorted(history.glob("step_*.json")):
        if int(path.stem.removeprefix("step_")) > step:
            path.unlink()
            removed += 1
        else:
            kept.append(path)
    if removed and kept:
        payload = kept[-1].read_text()
        _atomic_write_text(history / "latest.json", payload)
        _atomic_write_text(directory / "bench_answers.html", render_benchmark_report(json.loads(payload)))
    return removed


# -- main ---------------------------------------------------------------------
def load_critic(path: Path, model, env, parents: dict, scale: float | None,
                ungated: bool = False) -> tuple[Critic, str, float, dict, bool]:
    state, digest = load_parent(path)
    gate = state["contract"]
    if gate["stage"] != "gate" or gate["parents"] != parents:
        raise SystemExit("critic was not gated on this pretrained model and decoder")
    passed = bool(state["gate"]["pass"])
    if not passed and not ungated:
        raise SystemExit("the critic's frozen-policy gate did not pass; RL is fail-closed without --ungated-critic")
    if state["codec"] != env.codec.name:
        raise SystemExit(f"critic codec {state['codec']} is not the environment's {env.codec.name}")
    if scale is not None and not math.isclose(scale, gate["gate"]["scale"], rel_tol=1e-9):
        raise SystemExit("the initial component std differs from the gate's exploration scale")
    critic = Critic(model.cfg, state["hidden"], CODECS[state["codec"]]).to(next(model.parameters()).device)
    critic.load_state_dict(state["critic"])
    return critic, digest, gate["gate"]["scale"], gate["gate"], passed


def main(argv=None):
    args = parse_args(argv)
    host = {"budget": host_budget(), "wall_s": time.perf_counter(), "cpu_s": time.process_time()}
    device = torch.device(DEVICE)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise SystemExit("RL runs on CUDA")
    # IEEE fp32 matmuls for every actor forward: TF32's rounding alone moves
    # the mean latent by ~1.6% of sigma per dimension, and any step, however
    # small, reshuffles it, so a TF32 KL has a floor near the 0.02 target
    # that does not shrink with the step (MLQ 15375). The trust region read
    # that floor, not the update.
    torch.backends.cuda.matmul.allow_tf32 = False
    pre = load_pretrained(args.pretrain, device, arm=args.arm)
    base, env = pre.model, pre.env
    if not isinstance(env, TextEnv):
        raise SystemExit("RL runs on DeepMind episodes (the one-pass plan)")
    draft_layout = None if args.draft_width is None else DraftLayout(args.draft_blocks, args.draft_width, args.draft_target == "reversed")
    if args.think_slots and args.thought_writer is None:
        plain_pool = len(env.train)
        layout_kwargs = {"layout": draft_layout, "reliability": args.oracle_reliability, "near_miss": args.oracle_near_miss, "own_foil": args.oracle_own_foil, "content": args.oracle_content} if args.oracle_first_draft else {"draft_period": None if draft_layout is None else draft_layout.period}
        env = (OracleDraftEnv if args.oracle_first_draft else TextEnv)(
            env.corpus, env.max_answer, think=args.think_slots, think_positions=args.think_positions,
            think_window=args.think_window, thought_noise=not args.noise_free_thoughts,
            own_thought_rows=args.own_thought_rows, **layout_kwargs)
        if len(env.train) != plain_pool and args.oracle_content == "answer":
            raise SystemExit(f"{plain_pool - len(env.train)} train episodes do not fit with {args.think_slots} "
                             "thinking slots: the plan would differ from the zero-slot control's")
    env.static_kv = args.arm == "latent"  # latent rollouts on static caches and CUDA graphs (``decode``)
    if args.credit_region != "all" and args.arm == "token":
        raise SystemExit("--credit-region is a latent-arm option")
    parents = {"pretrain": pre.digest}
    decoder, critic, critic_samples, gate_pass = None, None, 0, None
    initial_std = args.initial_std
    behavior = None
    if args.arm == "latent":
        decoder, parents["decoder"] = load_grader(args.decoder, base, device)
        if args.reward == "marginal" and not isinstance(decoder, PrototypeDecoder):
            raise SystemExit("--reward marginal samples the prototype softmax: a prototype-anchor checkpoint")
        if args.train_decoder:
            decoder.prototypes.requires_grad_(True)
            # The decoder that draws each batch's tokens, synced before every rollout.
            behavior = copy.deepcopy(decoder).requires_grad_(False)
    if args.critic is not None:
        critic, digest, gate_scale, gate, gate_pass = load_critic(
            args.critic, base, env, dict(parents), initial_std, args.ungated_critic)
        initial_std = initial_std if initial_std is not None else gate_scale
        parents["critic"] = digest
        critic_samples = gate["steps"] * gate["prompts"] * gate["group"]
    plan = make_plan(env.train, [env.corpus.splits[s] for s in ("dev", "sealed")], subset=args.plan_size,
                     seed=args.plan_seed, prefix=args.plan_prefix)
    step_rows, step_order = 0, None
    if args.step_bank is not None:
        step_manifest = json.loads((args.step_bank / "manifest.json").read_text())
        if step_manifest["corpus_manifest_sha256"] != env.corpus.manifest_sha256 or step_manifest["outputs"]["steps.parquet"]["sha256"] != sha256_file(args.step_bank / "steps.parquet"):
            raise SystemExit(f"{args.step_bank}: not a bank of this corpus, or changed since built")
        bank = Episodes.from_frame(env.vocab, pd.read_parquet(args.step_bank / "steps.parquet")).fitting(env.corpus.seq_len, env.corpus.slots + env.think_positions)
        # Bank rows sit after the plan's pool, so the plan's indices and contract are the control's.
        step_order = len(env.train) + np.random.default_rng([args.plan_seed, 0xBA]).permutation(len(bank))
        step_rows = round(args.step_share * args.prompts)
        env.train = env.train.extended(bank)
    passes = math.ceil(len(plan.indices) / args.prompts)
    explicit_iters = args.iters is not None
    if args.iters is None:
        args.iters = passes
    elif args.iters > passes:
        raise SystemExit(f"the {len(plan.indices)}-prompt plan holds {passes} batches of {args.prompts}, "
                         f"not {args.iters}")
    if args.milestone_iters and args.milestone_iters[-1] > args.iters:
        raise SystemExit(f"--milestone-iters {args.milestone_iters[-1]} exceeds the run's {args.iters} iterations")
    torch.manual_seed(args.seed)
    actor = copy.deepcopy(base).eval().requires_grad_(False)
    std_head = None
    if args.arm == "latent":
        std_head = P.ThoughtStd(base.cfg.dim, base.cfg.latent_dim, initial_std).to(device)
    if args.init_from is not None:
        parents["init"] = sha256_file(args.init_from)
        load_policy(args.init_from, actor, decoder, std_head, device)
    if draft_layout is not None:
        actor.predictor.add_draft_rows(env.thought_row_start(), draft_layout.row_offsets(device), draft_layout.period)
    elif args.own_thought_rows:
        actor.predictor.add_thought_rows(args.think_slots, None if args.thought_row_init == "spread"
                                         else (env.thought_row_start(), 8))
    if args.gated_thoughts:
        add_gates(actor, None if draft_layout is None else draft_layout.period)
    if args.thought_writer is not None:
        parents["thought_writer"] = sha256_file(args.thought_writer)
        env = GatedEnv(env.corpus, env.max_answer, args.think_slots,
                       frozen_writer(args.thought_writer, actor, decoder, std_head, device))
        add_gates(actor)
    value_head = None
    if args.baseline == "value":
        width = base.cfg.dim if args.arm == "latent" else base.embed.weight.shape[1]
        value_head = P.ActionValue(width, args.value_hidden, args.seed + 5).to(device)
    elif args.baseline == "q":
        # Its own backbone, copied from the pretrained actor checkpoint (the actor's initialization).
        value_head = P.BackboneQ(base).to(device)
        copied = P.check_critic_copy(value_head, base, actor)
    contract = {"stage": "rl", "arm": args.arm, **env.contract(), "precision": ACTOR_PRECISION,
                "decode": DECODE_SCHEMA if env.static_kv else EAGER_DECODE_SCHEMA,
                "model": pre.contract["config" if args.arm == "latent" else "token"],
                "parents": parents, "critic_gate_pass": gate_pass, "prompt_plan": plan.contract(),
                **({} if args.step_bank is None else {"step_bank": {"manifest_sha256": sha256_file(args.step_bank / "manifest.json"), "share": args.step_share, "rows_per_batch": step_rows, "size": len(step_order)}}),
                "policy": std_head.contract() | {"std_lr": args.std_lr, "std_trained": args.estimator in STD_TRAINED,
                                                 "std_band": STD_BAND} if std_head is not None
                else {"schema": "categorical_temperature/v1", "temperature": args.temperature},
                "rollout": {"schema": ROLLOUT_SCHEMA, "prompts": args.prompts, "group": args.group},
                "trained": {"encoder": list(ENCODER_MODULES) if args.train_encoder else [],
                            "decoder": args.train_decoder},
                "decoder_policy": {"schema": DECODER_POLICY, "temperature": 1.0, "training_reward": "E[R | z]",
                                   "draw_seed_domain": DECODE_SEED_DOMAIN}
                if args.reward == "marginal" else {"schema": "argmax"},
                "bench": {"panel_per_module": args.outcome_per_module, "samples": args.bench_samples,
                          "every": args.bench_every, "seed_domain": BENCH_SEED_DOMAIN, "chunk": BENCH_CHUNK,
                          "token_temperature": args.temperature if args.arm == "token" else None},
                # main's report writers, outside this package's own source hashes.
                "reports": {m.__name__: sha256_file(Path(m.__file__)) for m in REPORT_MODULES},
                "rl": {k: getattr(args, k) for k in (
                    "estimator", "surrogate", "kl_control", "credit_region", "iters", "actor_epochs", "actor_lr",
                    "optimizer", "matrix_lr",
                    "target_kl", "kl_stop",
                    "retries", "critic_lr", "critic_steps", "critic_warmup", "replay", "seed", "support_mask",
                    "baseline", "objective", "actor_gradient", "mask_score", "q_credit", "cull_drop", "plateau_delta", "plateau_window", "train_encoder",
                    "train_decoder", "pairing", "thought_baseline", "plan_start", "direct_sigma", "noise_free_answers", "decoder_residual", "prompt_views")} | ({"clip_low": args.clip_low, "clip_high": args.clip_high}
                                         if args.surrogate == "clipped" else {})}
    if draft_layout is not None:
        contract["think"]["drafts"] = draft_layout.contract() | {"oracle_first": args.oracle_first_draft, "oracle_reliability": args.oracle_reliability, "oracle_near_miss": args.oracle_near_miss, "oracle_own_foil": args.oracle_own_foil, "oracle_content": args.oracle_content, "no_sealed_bench": args.no_sealed_bench, "credit": args.draft_credit}
    if args.own_thought_rows:
        contract["think"]["thought_row_init"] = args.thought_row_init
        contract["think"]["gated"] = args.gated_thoughts
        if args.gated_thoughts:
            contract["think"]["gate_lr"] = args.gate_lr
    if args.optimizer == "normuon":
        contract["rl"]["matrix_optimizer_schema"] = NORMUON_SCHEMA
        contract["rl"]["matrix_momentum"] = {"schema": MATRIX_MOMENTUM_SCHEMA, "start": args.matrix_momentum_start,
                                             "end": args.matrix_momentum, "warmup": args.matrix_momentum_warmup}
    if args.baseline == "value":
        contract["value"] = value_head.contract() | {"lr": args.value_lr, "steps_per_iteration": 1,
                                                     "ema": args.value_ema}
    elif args.baseline == "q":
        # The backbone on the actor's routing and rates, the head on --value-lr; no weight decay.
        contract["value"] = value_head.contract() | {
            "init": {"source": "pretrain", "digest": pre.digest, "parameters_checked_equal": copied},
            "optimizer": args.optimizer, "backbone_lr": args.actor_lr, "matrix_lr": args.matrix_lr,
            "head_lr": args.value_lr, "weight_decay": WEIGHT_DECAY, "steps_per_iteration": 1,
            "target": "E[R | z]" if args.reward == "marginal" else "R", "credit": Q_CREDIT[args.q_credit]}
        if args.q_credit == "control_variate":
            contract["value"]["weights"] = Q_WEIGHTS
        if args.q_target == "stein":
            contract["value"]["regression"] = {
                "target": "stein", "loss": "(G - c)^2 + |u - d|^2 per valid action",
                "d": "dG/d eps_t of the behavior rollout, the causal adjoint through every later mu and sigma",
                "replay_tolerance": REPLAY_TOLERANCE}
        if args.q_warmup_seconds:
            contract["value"]["warmup"] = {
                "schema": Q_WARMUP_SCHEMA, "seconds": args.q_warmup_seconds, "trained": ["critic backbone", "critic head"],
                "frozen": ["actor", "thought_std", "decoder", "actor optimizers"],
                "cursor": "warmup pool u is plan batch u; joint iteration i is plan batch (warmup updates) + i",
                "critic_matrix_momentum_axis": "critic updates", "save_every": WARMUP_SAVE_EVERY}
            if args.q_gate:
                contract["value"]["warmup"]["gate"] = {"schema": Q_GATE_SCHEMA, "window": args.q_gate_window,
                                                       "z": args.q_gate_z, "cos": args.q_gate_cos}
    run = Run(args.run_dir, contract, args.tensorboard)
    params, extra_groups = policy_parameters(args.arm, actor, decoder, args.train_encoder, args.train_decoder)
    # Each trained group's relative displacement from the parent, ||theta - theta_0|| / ||theta_0||.
    initial_params = {name: [p.detach().clone() for p in group] for name, group in extra_groups.items()}
    initial_norms = {name: sum(p.float().square().sum() for p in group) for name, group in initial_params.items()}
    std_params = list(std_head.parameters()) if std_head is not None else []
    trainable = params + std_params
    gate_blocks = [(block.gate_w, block.gate_b) for block in actor.predictor.blocks] if args.gated_thoughts else []
    gate_params = [p for pair in gate_blocks for p in pair]
    actor_opt, matrix_opt = actor_optimizers(
        actor, params, std_params, optimizer=args.optimizer, actor_lr=args.actor_lr,
        std_lr=args.std_lr, matrix_lr=args.matrix_lr, gate_params=tuple(gate_params), gate_lr=args.gate_lr)
    critic_opt = torch.optim.AdamW(critic.parameters(), lr=args.critic_lr, weight_decay=0.0, fused=True) if critic else None
    value_opt = value_matrix_opt = None
    if args.baseline == "value":
        value_opt = torch.optim.AdamW(value_head.parameters(), lr=args.value_lr, weight_decay=0.0, fused=True)
    elif args.baseline == "q":
        value_opt, value_matrix_opt = actor_optimizers(
            value_head, list(value_head.backbone.parameters()), list(value_head.head.parameters()),
            optimizer=args.optimizer, actor_lr=args.actor_lr, std_lr=args.value_lr, matrix_lr=args.matrix_lr)
        critic_initial = [p.detach().clone() for p in value_head.backbone.parameters()]
        critic_initial_norm = sum(p.float().square().sum() for p in critic_initial)
    # The value control variate's coefficient moments from earlier batches only (a
    # weight must not see the batch it scales): E[(R - loo)(V_t - V_0)] and
    # E[(V_t - V_0)^2]. The Q baseline cross-fits its weights instead (``q_weights``).
    cv_moments = [0.0, 0.0]
    # The noise stream is reseeded per iteration, so every arm with the same
    # seed draws the same exploration noise whatever else it samples: a
    # rollout's draw count depends on when its rows finish.
    data = torch.Generator(device=device)
    replay_gen = torch.Generator(device=device).manual_seed(args.seed + 3)
    replay: list[tuple] = []
    it, seconds = 0, 0.0
    # The critic-only warmup's progress (``--q-warmup-seconds``): its updates are the plan batches it consumed.
    warm = {"budget": args.q_warmup_seconds, "seconds": 0.0, "updates": 0, "done": not args.q_warmup_seconds}
    state = run.resume()
    if state is not None:
        actor.load_state_dict(state["actor"])
        if args.train_decoder:
            decoder.load_state_dict(state["decoder"])
        if std_head is not None:
            std_head.load_state_dict(state["thought_std"])
        actor_opt.load_state_dict(state["actor_opt"])
        if matrix_opt is not None:
            matrix_opt.load_state_dict(state["matrix_opt"])
        if critic:
            critic.load_state_dict(state["critic"])
            critic_opt.load_state_dict(state["critic_opt"])
        if value_head is not None:
            value_head.load_state_dict(state["value"])
            value_opt.load_state_dict(state["value_opt"])
            if value_matrix_opt is not None:
                value_matrix_opt.load_state_dict(state["value_matrix_opt"])
            cv_moments = list(state["cv_moments"])
        replay = [tuple(t.to(device) for t in r) for r in state["replay"]]
        set_rng_state(state["rng"], data)  # the CPU / CUDA default streams; the noise stream is per iteration
        replay_gen.set_state(state["streams"]["replay"])
        it, seconds, critic_samples = state["iter"], state["seconds"], state["critic_samples"]
        warm = state["warmup"]
    if state is not None and state["culled"] is None:
        purged = (run.purge_after(it, {"q_warmup": warm["updates"]}), purge_bench_after(run.dir, it),
                  # The pool at ``it`` is collected again, so its capture goes too.
                  purge_rollout_samples_from(run.dir, it))
        print(f"resumed at {it}: purged {purged[0]} metrics rows, {purged[1]} bench files, "
              f"{purged[2]} rollout captures", flush=True)

    def bench(split: str) -> float:
        """The split's panel, decided deterministically and by policy
        samples; per-prompt outcomes and main's report. Returns the
        deterministic accuracy."""
        start = time.perf_counter()
        actor.eval()
        corpus = env.corpus
        episodes = corpus.splits[split].fitting_as_bytes(corpus.seq_len, corpus.slots + env.think_positions).panel(
            args.outcome_per_module, 0)
        decided = decide(args.arm, actor, decoder, std_head, env, episodes, args.bench_samples,
                         BENCH_SEED_DOMAIN + (args.seed << 32), args.temperature, args.reward == "marginal",
                         value_head=value_head, decoder_residual=args.decoder_residual, drafts=draft_layout)
        metrics = bench_metrics(decided, episodes.answers)
        if draft_layout is not None:
            drafted = decided["draft_answers"]
            for b in range(draft_layout.blocks):
                metrics[f"draft_{b + 1}_accuracy"] = float(np.mean([d[b] == t for d, t in zip(drafted, episodes.answers)]))
            metrics["emit_equals_last_draft"] = float(np.mean([d[-1] == a for d, a in zip(drafted, decided["answer"])]))
        name = f"dev_iter{it}" if split == "dev" else split
        with open(run.dir / f"outcomes_{name}.jsonl", "w") as f:
            for i in range(len(episodes)):
                f.write(json.dumps({"module": episodes.modules[i], "question": episodes.questions[i],
                                    "target": episodes.answers[i], "answer": decided["answer"][i],
                                    "reward": float(decided["reward"][i]),
                                    **({"drafts": decided["draft_answers"][i]} if draft_layout is not None else {}),
                                    "sampled_answers": decided["sampled_answers"][i],
                                    "sampled_rewards": decided["sampled_rewards"][i]}) + "\n")
        prefix = "bench" if split == "dev" else split
        run.scalars(it, {f"{prefix}/{k}": v for k, v in metrics.items()} | {
            f"perf/{prefix}_eval_seconds": time.perf_counter() - start, f"{prefix}/prompts": len(episodes)}, "bench")
        if split == "dev":
            attempts = bench_attempts(decided, episodes)
            write_benchmark_report(run.dir, it, metrics | {"sampling_schema": f"{ROLLOUT_SCHEMA}; "
                                   f"{args.bench_samples} policy samples"}, attempts,
                                   reward_schema="exact_string_match",
                                   problem_count=len(attempts) // REPORT_SAMPLES, samples_per_problem=REPORT_SAMPLES)
        print(f"bench {split} {it}: " + json.dumps({k: round(v, 4) for k, v in metrics.items()
                                                    if "accuracy" in k}), flush=True)
        return metrics["deterministic_accuracy"]

    initial = bench("dev") if state is None else state["initial"]

    def policy_state():
        """The trained modules after ``it`` iterations and their lineage:
        latest.pt's keys without the optimizer, replay and RNG state that
        only a resume reads (a milestone's contents). ``decoder`` is the
        trained decoder; the behavior copy that draws each pool is synced
        from it before every rollout, so it holds no state of its own."""
        return {"actor": actor.state_dict(), "thought_std": std_head.state_dict() if std_head is not None else None,
                "decoder": decoder.state_dict() if args.train_decoder else None,
                "critic": critic.state_dict() if critic else None,
                "value": value_head.state_dict() if value_head is not None else None,
                "iter": it, "initial": initial, "seconds": seconds, "critic_samples": critic_samples,
                "culled": culled, "warmup": dict(warm)}

    def latest_state():
        return policy_state() | {
            "actor_opt": actor_opt.state_dict(), "matrix_opt": matrix_opt.state_dict() if matrix_opt is not None else None,
            "critic_opt": critic_opt.state_dict() if critic else None,
            "value_opt": value_opt.state_dict() if value_head is not None else None,
            "value_matrix_opt": value_matrix_opt.state_dict() if value_matrix_opt is not None else None,
            "cv_moments": cv_moments, "replay": [tuple(t.cpu() for t in r) for r in replay], "rng": rng_state(data),
            "streams": {"replay": replay_gen.get_state()}, "below": below, "best": best}

    below, culled = (state["below"], state["culled"]) if state is not None else (0, None)
    # The best dev deterministic accuracy and the iteration that reached it (the plateau rule).
    best = state["best"] if state is not None else (initial, 0)

    # -- milestones: write-once policy checkpoints (--milestone-iters) ---------
    # A milestone is published only after a durable latest.pt at or past its
    # iteration (``publish_milestone``'s callers), and latest.pt never moves
    # back. So a milestone past the resume point was never written by this
    # run, and one at or before it was, except one at the resume point itself
    # whose writer stopped between the two: written here from the resumed
    # state, which is that iteration's. A resume therefore never meets its
    # own milestones again; any file it would overwrite is foreign and fails.
    pending = [n for n in args.milestone_iters if n > it]

    def publish_milestone():
        digest = run.publish(policy_state() | {"schema": MILESTONE_SCHEMA, "step": it}, milestone_name(it))
        print(f"{milestone_name(it)} sha256 {digest}", flush=True)

    def check_milestone(path: Path, n: int, sidecar: Path):
        """An existing milestone at or before the resume point is this run's
        at iteration ``n``, and its digest, if published, is its own."""
        try:
            saved = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
        except Exception as error:
            raise SystemExit(f"{path}: not a readable checkpoint ({error})") from None
        if not isinstance(saved, dict) or saved.get("schema") != MILESTONE_SCHEMA or saved.get("iter") != n \
                or saved.get("contract") != run.contract:
            raise SystemExit(f"{path}: not this run's milestone at iteration {n}")
        if sidecar.exists() and sidecar.read_text().strip() != sha256_file(path):
            raise SystemExit(f"{path}: SHA-256 does not match its recorded digest")

    for n in args.milestone_iters:
        path = run.dir / milestone_name(n)
        sidecar = path.with_name(path.name + ".sha256")
        sealed = sidecar.exists()
        if n > it:
            if path.exists() or sealed:
                raise SystemExit(f"{path}: a milestone past the resume point {it} exists; this run never wrote it")
        elif path.exists():
            check_milestone(path, n, sidecar)
            if not sealed:
                run.seal(path.name)  # its writer stopped between the checkpoint and its digest
        elif sealed:
            raise SystemExit(f"{path}: its digest exists without it (a checkpoint is published first)")
        elif n == it:
            publish_milestone()
        else:
            raise SystemExit(f"{path}: milestone {n} precedes the resume point {it} and was never written "
                             "(it cannot be reconstructed); drop it from --milestone-iters")
    # After the milestones: a cull that landed on one may have stopped before publishing it.
    if culled is not None:
        raise SystemExit(f"{run.dir}: culled at iteration {culled}; a culled run does not resume")
    clip = (args.clip_low, args.clip_high) if args.surrogate == "clipped" else None
    longest_question = max(map(len, env.train.questions)) if args.prompt_views else None

    def collect(batch: int):
        """Plan batch ``batch``'s pool from the current policy, with its noise
        and decoder draws seeded by the batch: (prompts, rollout, lattice,
        the pool as its argmax decode reads, the rows' success
        probabilities, the marginal reward's tags). Under --reward marginal
        the rollout's rewards become E[R | z]."""
        indices = plan.indices[batch * args.prompts:(batch + 1) * args.prompts]
        if step_rows:
            indices = np.concatenate([indices[:-step_rows], step_order[np.arange(batch * step_rows, (batch + 1) * step_rows) % len(step_order)]])
        prompts = env.train.select(indices)
        if args.prompt_views:
            prompts = drawn_views(prompts, batch, longest_question)
        data.manual_seed((args.seed << 32) + batch)
        # Every actor forward (rollout, replay, KL) runs in IEEE fp32
        # (``ACTOR_PRECISION``): the KL that matches step sizes across arms is
        # a difference of two forwards, and bf16 or TF32 rounding is the same
        # size as its target.
        lattice = None
        if behavior is not None:
            behavior.load_state_dict(decoder.state_dict())
        if args.reward == "marginal":
            lattice = env.answer_lattice(prompts, args.group, device)
        # Noise-free answers: no noise at all, unless drafts keep their thoughts' (the answers then fed at their means).
        free_rollout = args.noise_free_answers and (args.noise_free_thoughts or not args.draft_width)
        with torch.no_grad():
            if args.arm == "latent":
                ro = env.rollout(actor, decoder, prompts, std=None if free_rollout else std_head,
                                 answer_noise=not args.noise_free_answers or free_rollout,
                                 generator=data, group=args.group,
                                 horizon=None if lattice is None else lattice.horizon,
                                 answer_pairs=args.pairing == "crn", noise_map=None if args.decoder_residual is None
                                 else decoder_residual_map(decoder if behavior is None else behavior, args.decoder_residual, data))
            else:
                ro = env.token_rollout(actor, prompts, temperature=args.temperature, generator=data, group=args.group)
        # Under --reward marginal the pool tags and samples read each latent's argmax up to its first
        # </answer>, graded: post hoc projections (``projection``); the training reward is E[R | z].
        shown = ro if lattice is None else projection(ro, env.vocab.end_answer, env.vocab.pad)
        marginal_tags = {}
        # Each row's success probability in float64 (--objective maxrl): its binary reward, or E[R | z].
        success = ro.rewards.double()
        if lattice is not None:
            # The sampled decoder's reward, marginalized over its token draws exactly.
            decode_gen = torch.Generator(device=device).manual_seed(DECODE_SEED_DOMAIN + (args.seed << 32) + batch)
            with torch.no_grad():
                logp = (decoder if behavior is None else behavior)(ro.latents).float().log_softmax(-1)
                expected = expected_exact_match(logp, ro.valid, lattice)
                drawn = torch.multinomial(logp.exp().flatten(0, 1), 1, generator=decode_gen).view(ro.valid.shape)
            drawn = drawn.masked_fill(~ro.valid, env.vocab.pad).cpu().tolist()
            gold_answers = [a for a in prompts.answers for _ in range(args.group)]
            draw = grade([parse_answer(env.vocab, row) for row in drawn], gold_answers)
            entropy = -(logp.exp() * logp).sum(-1)
            marginal_tags = {"reward/expected_exact_accuracy": expected.mean(),
                             "reward/expected_within_group_std": expected.view(-1, args.group).std(
                                 1, unbiased=False).mean(),
                             "reward/sampled_draw_accuracy": draw.mean(),
                             "behavior/answer_horizon_slots": ro.valid.sum(1).float().mean(),
                             "entropy/decoder_mean": masked_mean(entropy, ro.valid)}
            ro.rewards, success = expected.float(), expected
        return prompts, ro, lattice, shown, success, marginal_tags

    def derivatives(ro, lattice, batch: int, tags: dict):
        """--q-target stein: the behavior rollout's exact action derivatives
        d = dG/d eps (fail-closed on its replay check), computed before the
        critic's forward so the actor's replay graph is freed before the
        critic's exists; else None."""
        if args.q_target != "stein":
            return None
        start = time.perf_counter()
        d, check = action_derivatives(actor, std_head, decoder if behavior is None else behavior, ro, lattice)
        check_replay(check, f"plan batch {batch}")
        tags |= {f"stein/{k}": v for k, v in check.items()}
        torch.cuda.synchronize()
        tags["perf/stein_seconds"] = time.perf_counter() - start
        return d

    # -- critic-only warmup: the frozen initial policy's fresh pools ------------
    # The actor, std head and decoder take no step and their optimizers stay
    # untouched (the joint phase's first actor step is a fresh optimizer's);
    # the critic and its optimizers carry into the joint phase, whose
    # iteration i continues the one-pass cursor at batch (warmup updates) + i.
    if not warm["done"]:
        warm_writer = SummaryWriter(str(run.tensorboard / "q_warmup"),
                                    purge_step=warm["updates"] + 1 if state is not None else None)
        print(f"q warmup: {args.q_warmup_seconds:g} s of critic-only updates from update {warm['updates']} "
              f"({warm['seconds']:.1f} s spent)", flush=True)
    # The warmup leaves the joint phase at least one batch, or the explicit --iters' batches.
    warm_limit = passes - (args.iters if explicit_iters else 1)
    if not warm["done"] and warm_limit <= 0:
        raise SystemExit(f"the {passes}-batch plan leaves no batch for a critic warmup before --iters {args.iters}")
    # The warmup may leave as few as passes - warm_limit joint iterations (one without --iters).
    if not warm["done"] and pending and pending[-1] > passes - warm_limit:
        raise SystemExit(f"--milestone-iters {pending[-1]}: the warmup may leave only {passes - warm_limit} joint "
                         "iterations; name --iters to fix their count")
    while not warm["done"] and warm["seconds"] < warm["budget"] and warm["updates"] < warm_limit:
        start = time.perf_counter()
        batch = warm["updates"]
        prompts, ro, lattice, shown, success, marginal_tags = collect(batch)
        torch.cuda.synchronize()
        collect_seconds = time.perf_counter() - start
        tags = rollout_tags(shown, prompts, env.vocab.end_answer) | marginal_tags
        _, _, eps, action_valid = ro.actions()
        d = derivatives(ro, lattice, batch, tags)
        with torch.autocast(device.type, torch.bfloat16):
            c, u, _ = value_head.values(ro, eps)
        if d is not None:
            tags |= stein_tags(u.detach(), d, action_valid, args.group, ro.think)
        if value_matrix_opt is not None:
            tags["optim/q_matrix_momentum"] = set_matrix_momentum(value_matrix_opt, batch, args)
        c, q = q_step(value_head, value_opt, value_matrix_opt, c, u, eps, ro.rewards, action_valid, tags,
                      args.q_target, d)
        level = maxrl_coefficients(success, args.group).level if args.objective == "maxrl" \
            else leave_one_out_mean(ro.rewards, args.group)
        tags |= q_fit_tags(ro.rewards, level, c, q, action_valid, args.group, ro.think)
        moved = torch._foreach_sub([p.detach() for p in value_head.backbone.parameters()], critic_initial)
        tags["q/backbone_displacement"] = float(
            torch.linalg.vector_norm(torch.stack(torch._foreach_norm(moved))) / critic_initial_norm.sqrt())
        tags = resolve(tags)
        if args.q_gate:
            warm.setdefault("gate_stats", []).append(
                [tags[f"stein/{k}"] for k in ("gain", "first_u_dot_ustar", "first_u_sq", "first_ustar_sq")])
        torch.cuda.synchronize()
        warm["updates"] += 1
        warm["seconds"] += time.perf_counter() - start
        tags.update({"perf/collect_seconds": collect_seconds, "perf/warmup_seconds": warm["seconds"],
                     "perf/pool_prompts": len(prompts), "perf/pool_trajectories": len(ro.rewards)})
        run.scalars(warm["updates"], tags, "q_warmup", writer=warm_writer)
        if warm["updates"] % 50 == 0:
            print(f"q warmup {warm['updates']} ({warm['seconds']:.1f} s): " + json.dumps(
                {k: round(v, 4) for k, v in tags.items() if k.startswith(("q/", "reward/"))}), flush=True)
        if warm["updates"] % WARMUP_SAVE_EVERY == 0:
            run.save(latest_state(), "latest.pt")
    if not warm["done"]:
        # The transition: the warmup's metadata and the state the joint phase starts from.
        consumed = plan.indices[:warm["updates"] * args.prompts]
        if len(set(np.asarray(consumed).tolist())) != len(consumed):
            raise SystemExit("the warmup's plan batches repeat a prompt")
        warm |= {"done": True, "batches": warm["updates"], "prompts": len(consumed),
                 "unique_prompts": len(consumed), "joint_first_plan_position": len(consumed)}
        warm["plan_limited"] = warm["seconds"] < warm["budget"]
        if args.q_gate:
            warm["gate"] = transition_gate(warm["gate_stats"], args.q_gate_window, args.q_gate_z, args.q_gate_cos)
        # The metadata before latest.pt: a resume from a finished warmup finds it written.
        digest = run.save(latest_state(), "transition.pt")
        _atomic_write_text(run.dir / "q_warmup.json", json.dumps(
            {k: v for k, v in warm.items() if k != "gate_stats"} | {"schema": Q_WARMUP_SCHEMA, "transition_sha256": digest, "actor_optimizer_steps": 0,
                    "critic_head_adam_steps": int(next(iter(value_opt.state.values()))["step"])
                    if value_opt.state else 0}, indent=2, sort_keys=True) + "\n")
        run.save(latest_state(), "latest.pt")
        warm_writer.close()
        print(f"q warmup done: {warm['updates']} critic updates on {warm['prompts']} unique prompts in "
              f"{warm['seconds']:.1f} s; transition.pt sha256 {digest}", flush=True)
    # The pre-registered gate: a failed transition never starts (or, resumed, continues) the joint phase.
    if warm.get("gate") is not None:
        print("q transition gate: " + json.dumps(warm["gate"]), flush=True)
        if not warm["gate"]["passed"]:
            raise SystemExit(f"{run.dir}: the transition gate failed ({warm['gate']['reason']}); no joint phase")
    # The joint phase continues the plan after the warmup's batches.
    offset = warm["updates"]
    iters = args.iters if explicit_iters else passes - offset
    if offset + iters > passes:
        raise SystemExit(f"--iters {iters} after {offset} warmup batches exceeds the plan's {passes} batches")
    if pending and pending[-1] > iters:
        raise SystemExit(f"--milestone-iters {pending[-1]} exceeds the {iters} iterations after {offset} warmup batches")

    while it < iters:
        start = time.perf_counter()
        batch = offset + args.plan_start + it
        prompts, ro, lattice, shown, success, marginal_tags = collect(batch)
        baseline = None
        if args.thought_baseline == "crossed":
            baseline = crossed_rerun(env, actor, decoder if behavior is None else behavior, std_head, prompts, ro,
                                     lattice, (args.seed << 32) + batch, args.group, device)
        if args.rollout_sample_every and it % args.rollout_sample_every == 0:
            credit = action_credit_rows(actor, std_head, value_head, shown, latent_policy) if args.arm == "latent" else None
            write_rollout_samples(run.dir, rollout_capture(it, it + 1, shown, prompts, decoder, env.corpus.slots,
                                                          action_credit=credit))
        torch.cuda.synchronize()
        collect_seconds = time.perf_counter() - start
        tags = rollout_tags(shown, prompts, env.vocab.end_answer) | marginal_tags
        # MaxRL's coefficients read only the pool's success probabilities: computed (and their range
        # checked, a host read) here, while the device queue holds just the pool's telemetry.
        maxrl = None if args.estimator != "score" or args.objective != "maxrl" or args.pairing != "off" or baseline is not None \
            else repeated_maxrl_coefficients(success, args.noise_free_answers) if args.noise_free_answers \
            else maxrl_coefficients(success, args.group)
        paired = paired_maxrl_coefficients(success, args.group, args.pairing) if args.pairing != "off" else \
            crossed_maxrl_coefficients(success, baseline, args.group) if baseline is not None else None
        gold = None
        if args.estimator == "sft":
            gold = env.gold_after_thoughts(prompts, args.group, device) if env.think else env.gold_sequences(prompts, device)
        advantage = None
        if args.arm == "latent":
            # The answer symbols only the pathwise estimator and the critic read.
            target = env.targets(prompts, args.group, device) if args.estimator == "pathwise" or critic else None
            action_valid = ro.actions()[3]
            region = ro.region if args.credit_region == "think" else torch.ones_like(action_valid)
            if args.credit_region == "answer":
                region = torch.arange(action_valid.shape[1], device=action_valid.device) >= ro.think
                region = region.expand_as(action_valid)
            support = None
            if args.estimator in CRITIC_ESTIMATORS and args.support_mask == "exact" or args.mask_score:
                support = env.gold_support(ro)
                tags["behavior/gold_support_fraction"] = masked_mean(support.float(), ro.valid)
            with torch.no_grad():
                *old, states = latent_policy(actor, std_head, ro, states=True)
            tags |= thought_tags(ro, *old)
            # The replay of the policy that drew the batch: zero up to kernel nondeterminism.
            tags["debug/rollout_replay_mean_gap"] = masked_mean(
                (old[0] - ro.actions()[1]).norm(dim=-1) / old[1].square().sum(-1).sqrt(), action_valid)
            tags["debug/rollout_replay_max_gap"] = ((old[0] - ro.actions()[1]).abs() / old[1])[action_valid].max()
            drafts = None
            if draft_layout is not None:
                draft_lattice = env.lattices([a[::-1] for a in prompts.answers for _ in range(args.group)], device) if draft_layout.reversed else lattice
                with torch.no_grad():
                    q = [draft_q(*old, ro, decoder if behavior is None else behavior, draft_lattice, draft_layout, b)
                         for b in range(draft_layout.blocks)]
                N = args.noise_free_answers
                # The oracle's block wrote nothing, so it takes no credit.
                shares = (residual_shares(q) if args.draft_credit == "residual" else
                          specialist_shares(prompts.modules, len(q), device) if args.draft_credit == "specialist" else [1.0] * len(q))
                drafts = draft_layout, [None if args.oracle_first_draft and b == 0 else (shares[b] * N * repeated_maxrl_coefficients(x, N).decoder).float()
                                        for b, x in enumerate(q)], draft_lattice
                tags |= {f"draft/q_{b + 1}": x.mean() for b, x in enumerate(q)}
            def terms_fn():
                # ``advantage`` is bound below, once the critic's values of this batch exist.
                return latent_terms(actor, std_head, critic, decoder, ro, old, target, args.estimator, region, gold,
                                    support, None, advantage, behavior, clip, lattice, decoder_weight,
                                    args.actor_gradient == "direct", args.direct_sigma, args.decoder_residual is not None or draft_layout is not None, drafts, control)
        else:
            action_valid = token_actions(ro)[1]
            with torch.no_grad():
                old, states = token_logits(actor, ro, args.temperature, states=True)
                old = old.log_softmax(-1)
            entropy = -(old.exp() * old).sum(-1)
            tags["entropy/policy_mean"] = float(masked_mean(entropy, action_valid))
            if ro.think:
                tags["entropy/think_mean"] = float(entropy[:, :ro.think].mean())
                tags["entropy/answer_mean"] = float(masked_mean(entropy[:, ro.think:], ro.valid))

            def terms_fn():
                return token_terms(actor, ro, old, args.temperature, args.estimator, gold, advantage, clip)
        if critic:
            critic.eval().requires_grad_(False)
            seq = ro.sequence()
            reached = env.reached(ro)
            plen = ro.prompt_latents.shape[1]
            with torch.no_grad(), torch.autocast(device.type, torch.bfloat16):
                fresh_nll = float(critic_loss(critic, *seq, reached))
                # From the prompt's last position on (the value before any action, then each latent's).
                h = critic(*seq[:2])[:, plen - 1 :]
                p_astar = critic.log_prob(h, target[:, None, :]).float().exp()

        decoder_weight = None
        control = None
        if args.estimator == "score":
            if maxrl is not None:
                # Algorithm 1's conditional expectation given the latents: each row's trajectory
                # coefficient N a_i = N c_i (q_i - m_i) on every action (the sum convention under
                # trajectory_mean's row mean), and N c_i on its E[R | z] for the decoder.
                decoder_weight = ((args.noise_free_answers or args.group) * maxrl.decoder).float()
                per_group = maxrl.actor.view(-1, args.group)
                tags.update({"maxrl/actor_coef_rms": (args.group * maxrl.actor).square().mean().sqrt(),
                             "maxrl/decoder_coef_mean": decoder_weight.mean(),
                             "maxrl/any_success_mean": maxrl.any_success.mean(),
                             "maxrl/level_mean": maxrl.level.mean(),
                             "maxrl/zero_actor_group_fraction": (per_group.abs().amax(1) < 1e-12).double().mean()})
                if args.noise_free_answers:
                    # The share of prompts in the floor, where N c_i has stopped growing like 1 / q.
                    tags["maxrl/below_inverse_n_fraction"] = (success < 1 / args.noise_free_answers).double().mean()
            if paired is not None:
                # The blocks' coefficients in the same sum convention (N times each row's): the thoughts'
                # columns take the thought coefficient, the answer's the answer coefficient.
                advantage, decoder_weight = paired_advantage(paired, args.group, ro.think, action_valid.shape[1])
                m, shown = action_valid & region, advantage
                tags.update({"maxrl/thought_coef_rms": (args.group * paired.thought).square().mean().sqrt(),
                             "maxrl/answer_coef_rms": (args.group * paired.answer).square().mean().sqrt(),
                             "maxrl/decoder_coef_mean": decoder_weight.mean(),
                             "maxrl/any_success_mean": paired.any_success.mean(),
                             "maxrl/level_mean": paired.level.mean()})
                if baseline is not None:
                    tags.update({"crossed/q_minus_baseline_sq": (success - baseline).square().mean(),
                                 "crossed/level_minus_q_sq": (success - paired.level).square().mean(),
                                 "crossed/baseline_mean": baseline.mean()})
                else:
                    tags["pairing/within_pair_q_gap"] = (success.view(-1, 2)[:, 0]
                                                         - success.view(-1, 2)[:, 1]).abs().mean()
            elif maxrl is not None and args.baseline == "group":
                advantage = (args.group * maxrl.actor).float()[:, None].expand_as(action_valid)
                m, shown = action_valid & region if args.arm == "latent" else action_valid, advantage
                if args.actor_gradient == "linear":
                    single = env.answer_lattice(prompts, 1, device)
                    credit_decoder = decoder if behavior is None else behavior
                    with torch.no_grad():
                        at_mean = env.rollout(actor, credit_decoder, prompts, std=None, group=1, horizon=single.horizon, generator=data)
                    z = at_mean.latents.detach().requires_grad_(True)
                    g, = torch.autograd.grad(expected_exact_match(credit_decoder(z).float().log_softmax(-1), at_mean.valid, single).sum(), z)
                    g = g.repeat_interleave(args.group, 0)
                    f = linear_credit(g, old[1] * ro.noise, ro.valid)
                    plain = advantage[:, 0]
                    # N a_i = N c_i (q_i - m_i), with c_i and m_i from the other rows, so the noise in f is independent of them.
                    advantage = (decoder_weight.double() * (success - maxrl.level - f.double())).float()[:, None].expand_as(action_valid)
                    m, shown = action_valid & region, advantage
                    control = decoder_weight, g
                    tags.update({"linear/variance_reduction": 1 - advantage[:, 0].square().mean() / plain.square().mean().clamp_min(1e-12),
                                 "linear/f_rms": f.square().mean().sqrt(), "linear/q_at_mean": at_mean.rewards.float().mean()})
            elif args.baseline == "value":
                with torch.no_grad():
                    value_logits = value_head(states)
                coef = cv_moments[0] / cv_moments[1] if cv_moments[1] > 0 else 0.0
                advantage, change, loo = value_advantage(ro.rewards, args.group, value_logits.sigmoid(), coef)
                m, shown = action_valid & region if args.arm == "latent" else action_valid, advantage
                plain = loo.expand_as(change)
                tags.update({"value/cv_coef": coef,
                             "value/variance_reduction": 1 - float(masked_mean(advantage.square(), m))
                             / max(float(masked_mean(plain.square(), m)), 1e-12),
                             "value/change_rms": float(masked_mean(change.square(), m).sqrt()),
                             "value/bce_heldout": float(masked_mean(F.binary_cross_entropy_with_logits(
                                 value_logits, ro.rewards[:, None].expand_as(value_logits), reduction="none"), m)),
                             "value/prompt_mean": float(value_logits[:, 0].sigmoid().mean())})
                if ro.think:
                    for name, part in (("think", slice(None, ro.think)), ("answer", slice(ro.think, None))):
                        mp = m[:, part]
                        tags[f"value/variance_reduction_{name}"] = 1 - float(
                            masked_mean(advantage[:, part].square(), mp)) / max(
                            float(masked_mean(plain[:, part].square(), mp)), 1e-12)
                decay = args.value_ema if it > 0 or cv_moments[1] > 0 else 0.0
                cv_moments = [decay * cv_moments[0] + (1 - decay) * float(masked_mean(plain * change, m)),
                              decay * cv_moments[1] + (1 - decay) * float(masked_mean(change.square(), m))]
            elif args.baseline == "q":
                # The standardized noise each action was drawn with: E_pi Q = c exactly.
                eps = ro.actions()[2]
                d = derivatives(ro, lattice, batch, tags)
                with torch.autocast(device.type, torch.bfloat16):
                    c, u, _ = value_head.values(ro, eps)
                if d is not None:
                    tags |= stein_tags(u.detach(), d, action_valid, args.group, ro.think)
                if value_matrix_opt is not None:
                    # The critic's own update count: the warmup's updates, then one per iteration.
                    set_matrix_momentum(value_matrix_opt, batch, args)
                c, q = q_step(value_head, value_opt, value_matrix_opt, c, u, eps, ro.rewards, action_valid, tags,
                              args.q_target, d)
                m = action_valid & region
                # The group baseline the critic's terms adjust, and MaxRL's weight outside it.
                level = leave_one_out_mean(ro.rewards, args.group) if maxrl is None else maxrl.level
                features, plain = q_features(ro.rewards, level, c)
                # The control variate's weights are logged under either credit (the counterfactual's).
                weights = q_weights(features, plain, m, args.group, decoder_weight)
                # The credit, and the group baseline's advantages (the variance reduction's reference).
                advantage, plain = q_credit_advantage(args.q_credit, features, plain, weights, q, level,
                                                      decoder_weight)
                if args.q_credit == "action_value":
                    w = 1.0 if decoder_weight is None else decoder_weight.float()[:, None]
                    # Its parts: the action term w (Q - c) carries its expected step, w (c - m) is zero-mean.
                    tags.update({"q/credit_power_ratio": float(masked_mean(advantage.square(), m))
                                 / max(float(masked_mean(plain.square(), m)), 1e-12),
                                 "q/credit_return_corr": float(masked_mean(advantage * plain, m)) / max(math.sqrt(
                                     float(masked_mean(advantage.square(), m)) * float(masked_mean(plain.square(), m))),
                                     1e-12),
                                 "q/action_term_rms": float(masked_mean((w * (q - c)).square(), m).sqrt()),
                                 "q/level_term_rms": float(masked_mean((w * (c - level[:, None])).square(), m).sqrt())})
                else:
                    tags["q/variance_reduction"] = 1 - float(masked_mean(advantage.square(), m)) / max(
                        float(masked_mean(plain.square(), m)), 1e-12)
                shown = advantage
                # The served values, from before the critic's step on this batch.
                per_group = weights[::args.group]
                tags.update({"q/alpha": float(per_group[:, 0].mean()), "q/beta": float(per_group[:, 1].mean()),
                             "q/alpha_std": float(per_group[:, 0].std(correction=0)),
                             "q/beta_std": float(per_group[:, 1].std(correction=0)),
                             "q/change_rms": float(masked_mean(features[..., 0].square(), m).sqrt())})
                tags |= q_fit_tags(ro.rewards, level, c, q, m, args.group, ro.think)
                if ro.think and args.q_credit == "control_variate":
                    for name, part in (("think", slice(None, ro.think)), ("answer", slice(ro.think, None))):
                        mp = m[:, part]
                        tags[f"q/variance_reduction_{name}"] = 1 - float(
                            masked_mean(advantage[:, part].square(), mp)) / max(
                            float(masked_mean(plain[:, part].square(), mp)), 1e-12)
            elif args.arm == "latent":
                width = action_valid.shape[1]
                advantage = score_advantage(ro.rewards, args.group, args.baseline,
                                            p_astar if args.baseline in CRITIC_BASELINES else None, width)
                m = action_valid & region if support is None else action_valid & region & support
                shown = advantage
            else:
                m, shown = action_valid, group_advantage(ro.rewards, args.group)[:, None].expand_as(action_valid)
            mean = masked_mean(shown, m)
            tags.update({"advantage/mean": mean, "advantage/std": masked_mean((shown - mean).square(), m).sqrt(),
                         "advantage/nonzero_fraction": masked_mean((shown.abs() > 1e-6).float(), m)})
            if args.arm == "latent" and args.baseline in CRITIC_BASELINES:
                v0 = p_astar[:, 0].float()
                loo = score_advantage(ro.rewards, args.group, "loo", None, 1)[:, 0]
                tags.update({"value/prompt_sq_err": float((ro.rewards - v0).square().mean()),
                             "value/loo_prompt_sq_err": float(loo.square().mean())})

        # -- actor: epochs, under the KL controls with --kl-control --------
        update_start = time.perf_counter()
        epochs, retries, undone = 0, 0, 0
        stop = args.kl_stop * args.target_kl if args.kl_control else None
        after = None
        if args.kl_control or args.actor_epochs < 1:
            # The policy as it is (KL 0), read only when no accepted epoch replaces it: without
            # the KL control every epoch's trial is accepted, so the last one's is the reading.
            with torch.no_grad():
                after = terms_fn()
        while epochs < args.actor_epochs:
            snapshot = Snapshot(trainable, actor_opt) if args.kl_control else None
            terms = terms_fn()
            first = epochs == 0 and retries == 0
            if first:
                tags["loss/policy"] = tags["loss/actor_total"] = terms["objective"].detach()
                if clip is not None:
                    # On a fresh batch the first epoch's ratios are 1: the clip cannot bind its step.
                    tags |= clip_tags(terms, clip, "pre_update")
                if (it + 1) % args.diagnostic_every == 0:
                    if args.estimator == "score" and args.arm == "latent" and (
                            args.baseline != "group" or args.mask_score):
                        # Over the actor's own parameters: the decoder term is common to both. The control
                        # estimates the same objective: the group mean, or MaxRL's own level (N a_i).
                        own = [p for p in trainable if not any(p is q for q in extra_groups.get("decoder", ()))]
                        control = None if maxrl is None else (args.group * maxrl.actor).float()[:, None]
                        tags |= baseline_agreement(
                            terms["objective"], own,
                            latent_terms(actor, std_head, critic, decoder, ro, old, target, "score",
                                         region, behavior=behavior, lattice=lattice, advantage=control)["objective"])
                    if args.estimator == "score" and args.arm == "token" and args.baseline != "group":
                        tags |= baseline_agreement(terms["objective"], trainable,
                                                   token_terms(actor, ro, old, args.temperature, "score")["objective"])
                    if args.estimator == "pathwise":
                        tags |= estimator_agreement(
                            terms["objective"], trainable,
                            lambda estimator, mask: latent_terms(actor, std_head, critic, decoder, ro, old, target,
                                                                 estimator, region, None, mask)["objective"],
                            support)
            actor_opt.zero_grad(set_to_none=True)
            if matrix_opt is not None:
                matrix_opt.zero_grad(set_to_none=True)
            terms["objective"].backward()
            if first:
                tags |= grad_norms(actor, std_head, args.arm, extra_groups)
            actor_opt.step()
            if matrix_opt is not None:
                set_matrix_momentum(matrix_opt, it, args)
                matrix_opt.step()
            with torch.no_grad():
                trial = terms_fn()
            if not args.kl_control or float(trial["kl"]) <= stop:
                after, epochs = trial, epochs + 1
                continue
            snapshot.restore(trainable, actor_opt)
            undone += 1
            if epochs > 0:
                break
            if retries >= args.retries:
                # The retries shrink only the mean's learning rate; a step the
                # std head's KL alone takes past the stop cannot be retried away.
                if args.arm == "latent" and float(trial["kl_scale"]) > stop:
                    culled = it
                    run.save(latest_state(), "latest.pt")
                    run.scalars(it, {"guard/culled": 1.0, "guard/scale_kl": float(trial["kl_scale"])}, "cull")
                    raise SystemExit(f"iteration {it}: the std head's KL {float(trial['kl_scale']):.4g} alone "
                                     f"exceeds the stop {stop:.4g} at --std-lr {args.std_lr}")
                break
            retries += 1
            actor_opt.param_groups[0]["lr"] *= lr_factor(float(trial["kl"]), args.target_kl, 0.01, 0.5)
        kl = after["kl"].detach()
        lr = actor_opt.param_groups[0]["lr"]
        action = "thought" if args.arm == "latent" else "token"
        if "kl_think" in after:
            # The trust region holds the mean over every action; the split shows where the step went.
            tags.update({"kl/post_update_think_pre_step": after["kl_think"],
                         "kl/post_update_answer_pre_step": after["kl_answer"]})
            if "flip_answer" in after:
                tags["behavior/answer_flip_fraction"] = after["flip_answer"]
        if "kl_decoder" in after:
            tags["kl/post_update_decoder_pre_step"] = after["kl_decoder"]
            # E[R | z] at the batch's latents under the stepped decoder (pre-step: reward/expected_exact_accuracy).
            tags["reward/decoder_expected_post_update"] = after["decoder_expected_reward"]
        with torch.no_grad():
            for name, group in extra_groups.items():
                moved = sum((p - p0).float().square().sum() for p, p0 in zip(group, initial_params[name]))
                tags[f"update/{name}_displacement"] = (moved / initial_norms[name]).sqrt()
        snr = adam_snrs(actor_opt, {"optim/adam_snr": params} | (
            {"optim/std_adam_snr": std_params} if args.arm == "latent" else {}) | {
            f"gate/adam_snr_L{i}": list(pair) for i, pair in enumerate(gate_blocks)})
        for i, (w, b) in enumerate(gate_blocks):
            tags[f"gate/b_mean_abs_L{i}"], tags[f"gate/w_mean_abs_L{i}"] = b.abs().mean().detach(), w.abs().mean().detach()
            tags[f"gate/adam_snr_L{i}"] = snr[f"gate/adam_snr_L{i}"]
        tags.update({f"kl/post_update_{action}_pre_step": kl, "behavior/decoded_flip_fraction": after["flip_rate"],
                     "loss/policy_after": after["objective"].detach(), "optim/lr": lr, "trust/epochs": epochs,
                     "trust/retries": retries, "trust/undone": undone, "optim/adam_snr": snr["optim/adam_snr"]})
        if matrix_opt is not None:
            tags["optim/matrix_lr"] = matrix_opt.param_groups[0]["lr"]
            tags["optim/matrix_momentum"] = matrix_opt.param_groups[0]["momentum"]
        if args.arm == "latent":
            # At --actor-epochs 1 the KL after the update is main's
            # kl/post_update_thought_pre_step: the new policy against the
            # behavior policy on the pool it trained on.
            tags.update({"kl/post_update_thought_mean_pre_step": after["kl_mean"],
                         "kl/post_update_thought_scale_pre_step": after["kl_scale"],
                         "trust/scale_kl_share": HostReduce((after["kl_scale"], kl),
                                                            lambda x: x[0] / x[1] if x[1] > 0 else 0.0),
                         "optim/std_lr": actor_opt.param_groups[1]["lr"],
                         "optim/std_adam_snr": snr["optim/std_adam_snr"]})
        tags |= kl_spread_tags(after)
        if clip is not None:
            tags |= clip_tags(after, clip, "post_update")
        if args.kl_control:
            actor_opt.param_groups[0]["lr"] = lr * lr_factor(float(kl), args.target_kl, 0.5, 2.0)
        torch.cuda.synchronize()
        tags["perf/update_seconds"] = time.perf_counter() - update_start

        # -- value head: one step on this batch, after it served as a baseline --
        # (The Q critic's step ran on its own forward, once it had served this batch.)
        if args.baseline == "value":
            value_head.train()
            logits = value_head(states)
            vloss = masked_mean(F.binary_cross_entropy_with_logits(
                logits, ro.rewards[:, None].expand_as(logits), reduction="none"), action_valid)
            value_opt.zero_grad(set_to_none=True)
            vloss.backward()
            value_opt.step()
            value_head.eval()
        elif args.baseline == "q":
            moved = torch._foreach_sub([p.detach() for p in value_head.backbone.parameters()], critic_initial)
            tags["q/backbone_displacement"] = float(
                torch.linalg.vector_norm(torch.stack(torch._foreach_norm(moved))) / critic_initial_norm.sqrt())

        # -- critic: fit on the replay, including this batch ---------------
        if critic:
            replay = (replay + [(*seq, reached)])[-args.replay :]
            critic.train().requires_grad_(True)
            critic_opt.param_groups[0]["lr"] = args.critic_lr * min(1.0, (it + 1) / max(1, args.critic_warmup))
            for _ in range(args.critic_steps):
                pick = int(torch.randint(0, len(replay), (1,), device=device, generator=replay_gen))
                with torch.autocast(device.type, torch.bfloat16):
                    closs = critic_loss(critic, *replay[pick])
                critic_opt.zero_grad(set_to_none=True)
                closs.backward()
                critic_opt.step()
            critic.eval()
            critic_samples += len(ro.rewards)
            with torch.no_grad(), torch.autocast(device.type, torch.bfloat16):
                after_nll = float(critic_loss(critic, *seq, reached))
            group_mean = ro.rewards.view(-1, args.group).mean(1)
            p_prompt = p_astar[::args.group, 0]
            noise = group_mean * (1 - group_mean) / (args.group - 1)
            failed = (ro.rewards == 0)[:, None] & ro.valid
            tags.update({"value/fresh_nll": fresh_nll, "value/post_fit_nll": after_nll,
                         "value/fit_gain": fresh_nll - after_nll,
                         # Confident a* at a latent of a rollout that missed it.
                         "value/exploit_rate": float((p_astar[:, 1:] > 0.5)[failed].float().mean())
                         if bool(failed.any()) else 0.0,
                         "value/calibration_sq_err_debiased": float(((p_prompt - group_mean).square() - noise).mean()),
                         "value/prompt_prediction_mean": float(p_prompt.mean()), "value/rollouts": critic_samples})
        it += 1
        torch.cuda.synchronize()
        seconds += time.perf_counter() - start
        tags.update({"perf/collect_seconds": collect_seconds, "perf/train_seconds": seconds,
                     "perf/pool_prompts": len(prompts), "perf/pool_trajectories": len(ro.rewards)})
        tags = resolve(tags)
        run.scalars(it, tags, "train")
        if it % 50 == 0:
            print(f"iter {it}: " + json.dumps({k: round(v, 4) for k, v in tags.items()
                                              if not k.startswith(("source/", "debug/"))}), flush=True)
        if args.arm == "latent":
            ratio = tags["behavior/thought_component_std"] / std_head.initial_std
            if not 1 / STD_BAND <= ratio <= STD_BAND:
                culled = it
                run.save(latest_state(), "latest.pt")
                run.scalars(it, {"guard/culled": 1.0, "guard/std_ratio": ratio}, "cull")
                print(f"stopped at {it}: component std {ratio:.3f}x its initialization, outside "
                      f"[1/{STD_BAND:g}, {STD_BAND:g}]", flush=True)
                break
        bench_due = it % args.bench_every == 0 or it == iters
        if bench_due:
            accuracy = bench("dev")
            below = below + 1 if accuracy < initial - args.cull_drop else 0
            if accuracy > best[0] + args.plateau_delta:
                best = (accuracy, it)
            run.save(latest_state(), "latest.pt")
            if args.plateau_window and it - best[1] >= args.plateau_window and it < iters:
                culled = it
                run.save(latest_state(), "latest.pt")
                run.scalars(it, {"guard/culled": 1.0, "guard/plateau_best_accuracy": best[0],
                                 "guard/plateau_best_iter": best[1], "guard/accuracy": accuracy}, "cull")
                print(f"plateau at {it}: no dev gain above {args.plateau_delta:g} since {best[1]} "
                      f"(best {best[0]:.4f})", flush=True)
                break
            if below >= 2 and it < iters:
                culled = it
                run.save(latest_state(), "latest.pt")
                run.scalars(it, {"guard/culled": 1.0, "guard/initial_accuracy": initial,
                                 "guard/accuracy": accuracy}, "cull")
                print(f"culled at {it}: dev accuracy {accuracy:.4f} vs initial {initial:.4f}", flush=True)
                break
        # The iteration is done (update applied, train row and any bench logged). latest.pt
        # goes first, durably (``Run.save`` fsyncs), so a milestone never lies past the resume
        # point (the resume check above); a bench has saved it at this iteration already.
        if pending and it == pending[0]:
            if not bench_due:
                run.save(latest_state(), "latest.pt")
            publish_milestone()
            pending.pop(0)
    # A cull's break skips the loop's milestone; the cull saved latest.pt, and a culled run never resumes.
    if pending and it == pending[0]:
        publish_milestone()
        pending.pop(0)
    if pending:
        print(f"stopped at {it}: milestones {', '.join(map(str, pending))} not reached", flush=True)
    if not args.no_sealed_bench:
        bench("sealed")
    digest = run.save({"model": actor.state_dict(), "thought_std": std_head.state_dict() if std_head else None,
                       "decoder": decoder.state_dict() if args.train_decoder else None,
                       "critic": critic.state_dict() if critic else None,
                       "value": value_head.state_dict() if value_head is not None else None,
                       "iter": it, "seconds": seconds, "culled": culled}, "final.pt")
    print(f"final.pt sha256 {digest}", flush=True)
    host["wall_s"], host["cpu_s"] = time.perf_counter() - host["wall_s"], time.process_time() - host["cpu_s"]
    host |= {"cores": host["cpu_s"] / host["wall_s"], "threads_at_end": thread_count(), "train_seconds": seconds,
             "gpu_peak_allocated_gib": torch.cuda.max_memory_allocated() / 2 ** 30, "gpu_peak_reserved_gib": torch.cuda.max_memory_reserved() / 2 ** 30}
    _atomic_write_text(run.dir / "host.json", json.dumps(host, indent=1))
    print("host " + json.dumps(host), flush=True)
    run.close()


if __name__ == "__main__":
    main()
