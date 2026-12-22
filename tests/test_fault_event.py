import csv
from collections import Counter
from copy import deepcopy

import pytest

from scripts.fault_event_report import DETECTION, MODELS, RANKING, event_results, summary, write_csv
from teacher.data import event_windows, matched_windows, protocol_config, window_identity
from teacher.event_split import FAULTS, POLICY, SPLITS, audit_events


def data(app='TT'):
    roots = ['a', 'b', 'c' if app == 'TT' else 'nginx-thrift']
    faults = []
    for root in roots:
        name = f'dockercomposemanifests_{root}_1' if app == 'TT' else f'socialnetwork-{root}-1'
        for fault in FAULTS:
            faults.append(dict(name=name, start=100.2 + 30 * len(faults), duration=24, fault=fault))
    return [dict(name='r', normal=False, meta=dict(start=100, end=400, faults=faults)),
            dict(name='n', normal=True, meta=dict(start=500, end=700, faults=[]))]


@pytest.mark.parametrize('app', ['TT', 'SN'])
def test_balanced_event_rotation_and_held_out_combinations(app):
    runs = data(app)
    services = ['a', 'b', 'c']
    cfg = protocol_config(dict(app=app, seed=42), 'eadro')
    test_ids, test_windows = Counter(), Counter()
    for fold in (1, 2, 3):
        cfg['event_fold'] = fold
        windows, segments, _, events, audit = event_windows(runs, services, cfg, 0)
        assert events == event_windows(runs[::-1], services, cfg, 0)[3]
        assert len(audit['unmapped_events']) == (3 if app == 'SN' else 0)
        for s in SPLITS:
            subset = [e for e in events.values() if e['split'] == s]
            assert Counter(e['fault'] for e in subset) == Counter(FAULTS)
            assert len({e['service'] for e in subset}) == 3
            assert audit['mapped_roots'][s] == (3 if app == 'TT' else 2)
            assert any(r['split'] == s and not r['y'] for r in windows['n'])
        rows = [r for group in windows.values() for r in group]
        test_ids.update(k for k, v in events.items() if v['split'] == 'test')
        test_windows.update((r['run'], r['end']) for r in rows if r['split'] == 'test')
        for group in windows.values():
            for a, b in zip(group, group[1:]):
                if a['split'] != b['split']:
                    assert a['end'] <= b['start']
        source = dict(services=services, source_windows=window_identity(rows), split_policy=POLICY,
                      smoke_limit_per_group=0, event_assignments=events)
        assert matched_windows(runs, services, cfg, source, rows)[:2] == (windows, segments)
        with pytest.raises(ValueError, match='assignments'):
            matched_windows(runs, services, dict(cfg, event_fold=fold % 3 + 1), source, rows)
    assert test_ids == Counter(events.keys())
    assert test_windows == Counter((r['run'], r['end']) for r in rows)


def test_event_smoke_keeps_all_events_and_rejects_leakage():
    cfg = protocol_config(dict(app='TT'), 'eadro')
    services = ['a', 'b', 'c']
    windows, _, _, events, audit = event_windows(data(), services, cfg, 2)
    assert audit['windows_per_event'] == {k: 2 for k in events}
    assert len(windows['n']) == 6
    wrong = deepcopy(windows)
    for row in wrong['r'][:2]:
        row['split'] = 'train' if row['split'] != 'train' else 'test'
    with pytest.raises(ValueError, match='assignment'):
        audit_events(wrong, events, services)
    wrong = deepcopy(windows)
    wrong['n'][1]['split'] = 'val'
    with pytest.raises(ValueError, match='Overlapping'):
        audit_events(wrong, events, services)
    wrong = deepcopy(windows)
    wrong['r'] = wrong['r'][2:]
    with pytest.raises(ValueError, match='Missing'):
        audit_events(wrong, events, services)


def test_event_rejects_incompatible_runs():
    cfg = protocol_config(dict(app='TT'), 'eadro')
    runs = data()
    with pytest.raises(ValueError, match='event_fold'):
        event_windows(runs, [], dict(cfg, event_fold=4), 0)
    runs[0]['meta']['faults'][0]['duration'] = 70
    with pytest.raises(ValueError, match='Overlapping'):
        event_windows(runs, [], cfg, 0)
    runs[0]['meta']['faults'].pop()
    with pytest.raises(ValueError, match='distinct services'):
        event_windows(runs, [], cfg, 0)


def test_comparison_checks_predictions_and_leaves_oredge_ranking_blank():
    rows = [dict(run='r', end=i, y=1, target=0, event_ids=['r:0']) for i in (1, 2)]
    predictions = [dict(window_id=f'r:{i}.000', y=1, target=0, alert=i == 1, ranking=['a']) for i in (1, 2)]
    meta = dict(services=['a'], event_assignments={'r:0': dict(service='a')})
    assert event_results('teacher', rows, predictions, meta)[0]['gated_top1'] == .5
    assert event_results('oredge', rows, predictions, meta)[0]['gated_top1'] is None
    with pytest.raises(ValueError, match='Prediction order'):
        event_results('teacher', rows, predictions[::-1], meta)


def test_three_fold_summary_and_duplicate_test_event(tmp_path):
    for fold in range(1, 4):
        root = tmp_path / f'fold-{fold}'
        root.mkdir()
        write_csv(root / 'events.csv', [dict(event_id=i, split=SPLITS[(i + fold) % 3]) for i in range(3)])
        metrics = dict.fromkeys(DETECTION + ('forward_seconds', 'train_seconds', 'test_seconds'), fold / 10)
        write_csv(root / 'comparison.csv', [
            dict(model=name, **metrics, **dict.fromkeys(RANKING, None if name == 'oredge' else fold / 10))
            for name in MODELS])
    summary(tmp_path)
    with (tmp_path / 'summary.csv').open() as stream:
        results = {r['model']: r for r in csv.DictReader(stream)}
    assert results['teacher']['test_events'] == '3'
    assert float(results['teacher']['gated_top1_mean']) == pytest.approx(.2)
    assert float(results['teacher']['gated_top1_std']) == pytest.approx(.1)
    assert results['oredge']['gated_top1_mean'] == ''
    (tmp_path / 'fold-3/events.csv').write_bytes((tmp_path / 'fold-1/events.csv').read_bytes())
    with pytest.raises(ValueError, match='multiple folds'):
        summary(tmp_path)
