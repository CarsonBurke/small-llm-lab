"""Regenerate a NEW checkpoint-labeled critic report. CUDA inference; submit via mlq.

Historical samples do not retain latent actions and cannot be assigned critic
predictions retrospectively. This generates fresh samples on the saved report's
prompts using the frozen training source, learned actor/std/decoder and Q critic
(the historical ActionQ head or the own-backbone BackboneQ).
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import math
import hashlib
import html
import importlib.util
import json
from pathlib import Path
import sys


def selected_panel_metrics(attempts):
    """Summary of this illustrative prompt grid, never the full benchmark."""
    groups = defaultdict(list)
    truths = {}
    for attempt in attempts:
        key = int(attempt['problem_index'])
        groups[key].append(float(bool(attempt['correct'])))
        truth = str(attempt['ground_truth'])
        if key in truths and truths[key] != truth:
            raise ValueError('inconsistent ground truth for one report prompt')
        truths[key] = truth
    if not groups:
        raise ValueError('cannot summarize an empty report panel')
    means = [sum(row) / len(row) for row in groups.values()]
    accuracy = sum(sum(row) for row in groups.values()) / sum(map(len, groups.values()))
    modal, count = Counter(truths.values()).most_common(1)[0]
    return dict(accuracy=accuracy, policy_accuracy=accuracy,
                prompt_any_correct_fraction=sum(m > 0 for m in means) / len(means),
                prompt_mixed_reward_fraction=sum(0 < m < 1 for m in means) / len(means),
                within_group_reward_std=sum(math.sqrt(m * (1-m)) for m in means) / len(means),
                dataset_modal_answer=modal, dataset_modal_answer_accuracy=count / len(truths),
                report_scope=f'{len(groups)} selected examples; {sum(map(len, groups.values()))} fresh sampled trajectories')


def benchmark_caption(page, scope):
    return (page.replace('Held-out automatic benchmark', 'Held-out illustrative checkpoint panel')
            .replace('What the model answered', 'What the model answered · ' + html.escape(scope))
            .replace('All-rollout accuracy', 'Selected-sample accuracy')
            .replace('full-dataset modal answer:', 'selected-prompt modal answer:'))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--source-root', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--samples', type=int, default=4)
    parser.add_argument('--seed', type=int, default=20261028)
    args = parser.parse_args(argv)
    if args.samples < 1 or args.output.exists():
        parser.error('samples must be positive and output must be a NEW directory')
    current = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(current))
    # Keep current shared renderers while importing the frozen inference package.
    import postraining
    from postraining import benchmark_report as reports, rollout_report
    postraining.__path__.insert(0, str(args.source_root.resolve() / 'postraining'))
    import torch
    from postraining.latent_jepa import rl
    from postraining.latent_jepa.model import LatentConfig, LatentModel
    from postraining.latent_jepa.env import TextEnv
    from postraining.latent_jepa.text import TextCorpus
    from postraining.latent_jepa import policy as P
    from postraining.latent_jepa.policy import ThoughtStd
    from postraining.latent_jepa.gate import load_grader
    from postraining.latent_jepa.runs import load_parent
    spec = importlib.util.spec_from_file_location('postraining.latent_jepa.report_credit', current / 'postraining/latent_jepa/report_credit.py')
    credit = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(credit)
    checkpoint = (args.checkpoint or args.run / 'latest.pt').resolve()
    state, digest = load_parent(checkpoint)
    contract = state['contract']
    frozen = args.source_root.resolve() / 'postraining/latent_jepa'
    for name, expected in contract['sources'].items():
        if hashlib.sha256((frozen / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f'frozen inference source differs: {name}')
    if not torch.cuda.is_available():
        raise SystemExit('CUDA required; queue this report through mlq')
    schema = contract['value']['schema']
    if schema not in ('action_q_state_baseline/v1', 'copied_actor_backbone_linear_q/v1'):
        raise ValueError('checkpoint has no Q critic')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(args.seed)
    device = torch.device('cuda')
    data = contract['data']
    corpus = TextCorpus(Path(data['root']), seq_len=data['seq_len'], dm_fraction=data['dm_fraction'],
                        gradable_weight=data['gradable_weight'], slots=data['slots'], seed=data['seed'],
                        slot_sampling=data.get('slot_sampling', 'fixed'), row_episodes=data.get('row_episodes'))
    if corpus.contract() != data:
        raise ValueError('corpus contract mismatch')
    env = TextEnv(corpus, max_answer=contract['rl_pool']['max_answer'], think=contract.get('think', {}).get('slots', 0))
    actor = LatentModel(LatentConfig(**contract['model'])).to(device).eval().requires_grad_(False)
    actor.load_state_dict(state['actor'])
    decoder, _ = load_grader(None, actor, device)
    if state.get('decoder') is not None:
        decoder.load_state_dict(state['decoder'])
    std = ThoughtStd(actor.cfg.dim, actor.cfg.latent_dim, contract['policy']['initial_std']).to(device).eval()
    std.load_state_dict(state['thought_std'])
    if schema == 'action_q_state_baseline/v1':
        head = P.ActionQ(actor.cfg.dim, actor.cfg.latent_dim, contract['value']['width'], contract['rl']['seed'] + 5)
    else:
        # The frozen source's critic class, its own backbone loaded from the checkpoint.
        if getattr(P, 'BACKBONE_Q_SCHEMA', None) != schema:
            raise ValueError('the frozen source has no BackboneQ of this schema')
        head = P.BackboneQ(actor)
    head = head.to(device).eval().requires_grad_(False)
    head.load_state_dict(state['value'])
    panel = corpus.splits['dev'].fitting_as_bytes(corpus.seq_len, env.slots).panel(contract['bench']['panel_per_module'], 0)
    indices = rl.report_problems(panel)
    episodes = panel.select(rl.np.array(indices))
    gen = torch.Generator(device=device).manual_seed(args.seed)
    decode_gen = torch.Generator(device=device).manual_seed(rl.DECODE_SEED_DOMAIN + args.seed) if contract['decoder_policy']['schema'] != 'argmax' else None
    with torch.inference_mode():
        ro = env.rollout(actor, decoder, episodes, std=std, generator=gen, group=args.samples, decode_generator=decode_gen)
        predictions = credit.action_credit_rows(actor, std, head, ro, rl.latent_policy)
        thoughts = rl.think_ids(ro, decoder)
    tokens, valid = ro.tokens.cpu(), ro.valid.cpu()
    rewards = ro.rewards.cpu().tolist()
    attempts = []
    for row in range(len(rewards)):
        p, j = divmod(row, args.samples)
        emitted = tokens[row][valid[row]].tolist()
        view = rl.attempt_view(episodes.vocab, emitted, thoughts and thoughts[row], True, corpus.slots)
        credit.attach_action_credit(view, episodes.vocab, emitted, predictions[row], ro.think)
        attempts.append(dict(problem_index=p, sample_index=j, dataset_index=f'{episodes.modules[p]}:{indices[p]}',
                             ground_truth=episodes.answers[p], prompt=episodes.questions[p], correct=rewards[row] == 1,
                             terminated=episodes.vocab.end_answer in emitted, parsed_answer=ro.answers[row],
                             answer_style='exact_string', **view))
    provenance = dict(schema='checkpoint_critic_report/v1', checkpoint=str(checkpoint), checkpoint_sha256=digest,
                      step=state['iter'], source_root=str(args.source_root.resolve()), seed=args.seed,
                      generation='Fresh sampled trajectories; not historical training samples',
                      predictions=f'{schema} Q=c+u.eps; signed model advantage Q-c; not causal attribution')
    args.output.mkdir(parents=True)
    reports.write_benchmark_report(args.output, state['iter'],
        selected_panel_metrics(attempts) | dict(sampling_schema=f"NEW checkpoint {state['iter']} samples; seed {args.seed}"),
        attempts, reward_schema='exact_string_match', problem_count=len(episodes), samples_per_problem=args.samples)
    capture = rl.rollout_capture(state['iter'], state['iter'], ro, episodes, decoder, corpus.slots)
    for sample in capture['samples']:
        p = next(i for i, q in enumerate(episodes.questions) if q == sample['prompt'])
        # Recorder's hash chooses a row, so reproduce its selection rather than
        # matching equivalent decoded strings (their latent actions can differ).
        label = sample['label']
        candidates = [r for r in range(p*args.samples, (p+1)*args.samples) if (rewards[r] == 1) == (label == 'correct')]
        row = min(candidates, key=lambda r: rl._pick_key(state['iter'], episodes.questions[p], r-p*args.samples))
        emitted = tokens[row][valid[row]].tolist()
        credit.attach_action_credit(sample, episodes.vocab, emitted, predictions[row], ro.think)
    sample_dir = args.output / 'rollout_samples'
    sample_dir.mkdir()
    reports._atomic_write_text(sample_dir / f"step_{state['iter']:06d}.json", json.dumps(capture, indent=2))
    reports._atomic_write_text(args.output / 'rollout_samples.html', rollout_report.render_rollout_report([capture], run=args.output, last=8, compare_steps=set()))
    banner = '<p class="critic-key">' + html.escape(f"NEW checkpoint inference, step {state['iter']}. Source: {checkpoint}. SHA256: {digest}. Fresh samples, not historical training trajectories.") + '</p>'
    for name in ('bench_answers.html', 'rollout_samples.html'):
        path = args.output / name
        page = path.read_text().replace('<main>', '<main>' + banner, 1)
        if name == 'bench_answers.html':
            page = benchmark_caption(page, selected_panel_metrics(attempts)['report_scope'])
        if name == 'rollout_samples.html':
            page = page.replace('<h1>Training rollouts</h1>', '<h1>Checkpoint sampled rollouts</h1>')
            page = page.replace('Up to one correct and one incorrect training example per source and step. These samples do not measure held-out accuracy.',
                                'Fresh held-out checkpoint samples: up to one correct and one incorrect per source. These illustrative samples do not estimate full-panel accuracy.')
        reports._atomic_write_text(path, page)
    reports._atomic_write_text(args.output / 'provenance.json', json.dumps(provenance, indent=2))
    print(args.output / 'bench_answers.html', flush=True)


if __name__ == '__main__':
    main()
