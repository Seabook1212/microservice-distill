from argparse import Namespace
import sys

import pytest

from scripts import compare_teacher_seeds as study
from scripts.compare_teacher_ablation import abf_plan, training_plans


def example():
    seeds = [42, 123, 2026]
    folds = {'tt': [1, 2], 're2ob': [1]}
    rows = []
    for app, numbers in folds.items():
        for fold in numbers:
            for seed, change in zip(seeds, (.09, .04, -.02)):
                for model in study.MODELS:
                    score = .6 + (change * fold if model == study.AB and app == 'tt' else 0)
                    rows.append(dict(app=app, model=model, seed=str(seed), fold=str(fold),
                                     source_windows=f'{app}/{fold}', **dict.fromkeys(study.METRICS, str(score))))
    return rows, folds, seeds


def test_repeats_keep_abf_configuration_and_only_switch_detection_inputs():
    args = Namespace(study='abf', epochs=20, seed=123, batch_size=16, tolerance=.005, lambda_local=.3)
    plans = {p[False]: cfg for cfg, p in training_plans('tt', args)}
    base, ab = [abf_plan('tt', args, flags)[0] for flags in ('', 'AB')]
    assert base == plans['direction'] and ab == plans['direction-AB']
    assert base['seed'] == ab['seed'] == 123 and base['static_topology']
    assert not base['model']['local_detection'] and not base['model']['stats_detection']
    assert not base['model']['graph_correction'] and base['model']['direction_aware']
    base['model'].update(local_detection=True, stats_detection=True)
    assert base == ab


def test_fold_pairing_and_seed_sd_keep_prior_screening_separate():
    rows, folds, seeds = example()
    pairs, summary, effects, stats = study.aggregate(rows[::-1], folds, seeds, reused_seed=42)
    assert (len(pairs), len(summary), len(effects)) == (9, 18, 9)
    assert len([x for x in pairs if x['reused']]) == 3
    by_key = {(x['scope'], x['app'], x['metric']): x for x in stats}
    tt = by_key['fresh', 'tt', 'gated_top1']
    assert (tt['positive'], tt['tied'], tt['negative']) == (1, 0, 1)
    assert tt['seeds'] == 2 and tt['delta_unit'] == 'pp'
    assert tt['delta_mean'] == pytest.approx(1.5)
    assert tt['delta_sd'] == pytest.approx(9 / 2**.5)
    assert by_key['all', 'tt', 'gated_top1']['delta_mean'] == pytest.approx(5.5)
    # Two TT folds and one RE2-OB fold still have equal dataset weights.
    assert by_key['fresh', 'macro', 'gated_top1']['delta_mean'] == pytest.approx(.75)
    assert by_key['fresh', 'tt', 'gated_mrr']['delta_mean'] == pytest.approx(.015)
    assert by_key['all', 're2ob', 'f1']['tied'] == 3


def test_invalid_pairings_are_rejected():
    rows, folds, seeds = example()
    for bad in (rows[:-1], rows + [rows[-1]]):
        with pytest.raises(ValueError):
            study.aggregate(bad, folds, seeds)
    rows[-1]['source_windows'] = 'other'
    with pytest.raises(ValueError, match='split changed'):
        study.aggregate(rows, folds, seeds)


@pytest.mark.parametrize('values', [['42'], ['42', '42'], ['42', '-1'], ['1', str(2**32)]])
def test_invalid_cli_seeds(monkeypatch, values):
    monkeypatch.setattr(sys, 'argv', ['compare_teacher_seeds', 'all', '--source', '.', '--seeds', *values])
    with pytest.raises(SystemExit):
        study.parse_args()
