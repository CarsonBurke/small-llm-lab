from postraining.benchmark_report import _render_stream, _legend
from postraining.latent_jepa.report_credit import attach_action_credit
import pytest


class Vocab:
    text_ids = 10
    eot, think, end_think, answer, end_answer = range(10, 15)
    def render(self, ids):
        return ''.join({1: 'a', 2: '<b>', 14: '</answer>'}.get(i, '?') for i in ids)


def view():
    return dict(emitted_text='a<b></answer>', latent_projection=['x'] * 8,
                emitted_segments=[dict(kind='special', role='think_open', source='prefix', text='<think>'),
                                  dict(kind='special', role='latent', text='8 thoughts'),
                                  dict(kind='special', role='answer_open', source='prefix', text='<answer>')])


def test_every_action_underlined_without_forced_prefix():
    sample = view()
    values = [dict(q=i/10, baseline=.2) for i in range(11)]
    attach_action_credit(sample, Vocab(), [1, 2, 14], values, 8)
    rendered = _render_stream(sample)
    assert rendered.count('tok-latent-thought critic-credit') == 8
    assert rendered.count('class="critic-credit"') == 3
    assert rendered.count('aria-label="') == 12  # 11 actions and group
    assert 'signed Q-c=-0.2' in rendered
    assert '&lt;b&gt;' in rendered
    assert sample['emitted_segments'][0].get('action_credit') is None
    assert sample['emitted_segments'][-1]['action_credit'] == values[-1]


def test_alignment_rejects_missing_actions():
    with pytest.raises(ValueError, match='alignment'):
        attach_action_credit(view(), Vocab(), [1], [], 8)


def test_outside_range_preserves_raw_and_saturates_color_only():
    sample = view()
    attach_action_credit(sample, Vocab(), [1], [dict(q=-2, baseline=3)] * 8 + [dict(q=4, baseline=3)], 8)
    rendered = _render_stream(sample)
    assert 'Q=-2; state baseline c=3; signed Q-c=-5' in rendered
    assert 'Q=4; state baseline c=3; signed Q-c=+1' in rendered
    assert 'rgb(220,65,80)' in rendered
    assert 'rgb(45,195,80)' in rendered
    assert 'Color saturates' in _legend(True, True)


def test_historical_no_credit_stays_uncolored():
    rendered = _render_stream(view())
    assert 'critic-credit' not in rendered
    assert rendered.count('class="tok-latent-thought"') == 8


def test_utf8_fragment_actions_show_exact_bytes_without_replacement_glyphs():
    class ByteVocab(Vocab):
        def token_bytes(self, token):
            return {1: bytes([195]), 2: bytes([169])}[token]
    sample = view()
    sample['emitted_text'] = 'é'
    attach_action_credit(sample, ByteVocab(), [1, 2], [dict(q=.5, baseline=.2)] * 10, 8)
    rendered = _render_stream(sample)
    assert '[bytes c3]' in rendered and '[bytes a9]' in rendered
    assert '\ufffd' not in rendered
    assert sample['emitted_text'] == 'é'
    assert rendered.count('class="critic-credit"') == 2


def test_optional_summary_metrics_distinguish_unknown_from_zero():
    from postraining.benchmark_report import _optional_metric
    assert _optional_metric({}, 'missing') == 'unavailable'
    assert _optional_metric({'value': None}, 'value') == 'unavailable'
    assert _optional_metric({'value': 0}, 'value') == '0.00%'
    assert _optional_metric({'value': .25}, 'value', percent=False) == '0.2500'


def test_selected_panel_summary_includes_actual_group_statistics():
    import importlib.util
    from pathlib import Path
    spec = importlib.util.spec_from_file_location('critic_report_script', Path(__file__).parents[2] / 'scripts/report_latent_jepa_critic_credit.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    attempts = [dict(problem_index=p, ground_truth=truth, correct=correct)
                for p, truth, rewards in [(0, 'x', [1, 0]), (1, 'x', [1, 1]), (2, 'z', [0, 0])]
                for correct in rewards]
    metrics = module.selected_panel_metrics(attempts)
    assert metrics['accuracy'] == .5
    assert metrics['prompt_any_correct_fraction'] == 2/3
    assert metrics['prompt_mixed_reward_fraction'] == 1/3
    assert metrics['within_group_reward_std'] == 1/6
    assert metrics['dataset_modal_answer_accuracy'] == 2/3
    assert metrics['dataset_modal_answer'] == 'x'
