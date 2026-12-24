import csv
from collections import Counter
from copy import deepcopy

import pytest

from scripts.fault_event_report import DETECTION, MODELS, RANKING, event_results, fault_deltas, summary, write_csv
from teacher.data import event_windows, matched_windows, protocol_config, window_identity
from teacher.event_split import EQUAL, FAULTS, HOLDOUT, POLICY, SPLITS, audit_events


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


@pytest.mark.parametrize('app,n_runs,expected', [('TT', 9, (57, 8, 16)), ('SN', 4, (25, 4, 7))])
def test_five_fold_event_coverage(app, n_runs, expected):
    runs, services = [data(app)[1]], []
    for i in range(n_runs):
        run = data(app)[0]
        run['name'] = f'r{i}'
        names = [f'service-{i}-{k}' for k in range(3)]
        if app == 'SN' and i == 0:
            names[-1] = 'nginx-thrift'
        services.extend(n for n in names if n != 'nginx-thrift')
        for j, record in enumerate(run['meta']['faults']):
            record['name'] = names[j // 3]
        runs.append(run)
    tested = Counter()
    normal_tests = []
    for fold in range(1, 6):
        cfg = protocol_config(dict(app=app, seed=42, event_fold=fold, event_ratio=HOLDOUT), 'eadro')
        windows, segments, _, events, audit = event_windows(runs, services, cfg, 0)
        assert events == event_windows(runs[::-1], services, cfg, 0)[3]
        train, val, test = expected
        assert audit['event_counts'] == dict(train=train - (fold == 5), val=val, test=test + (fold == 5))
        assert audit['mapped_roots']['train'] == len(services)
        assert all(set(audit['mapped_events_by_type'][s]) == set(FAULTS) for s in SPLITS)
        for k, event in events.items():
            if event['split'] != 'train':
                assert set(audit['training_types_by_root'][event['service']]) == set(FAULTS) - {event['fault']}
            if event['split'] == 'test':
                tested[k] += 1
        assert not audit['test_windows_overlapping_train']
        normal_tests.extend((lo, hi) for s, lo, hi in segments['n'] if s == 'test')
        rows = [r for group in windows.values() for r in group]
        source = dict(services=services, source_windows=window_identity(rows), split_policy=POLICY,
                      smoke_limit_per_group=0, event_assignments=events)
        assert matched_windows(runs, services, cfg, source, rows)[:2] == (windows, segments)
        with pytest.raises(ValueError, match='Unequal'):
            audit_events(windows, events, services, EQUAL)
    assert tested == Counter(events.keys())
    assert normal_tests == [(start, start + 40) for start in range(500, 700, 40)]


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


def test_gate_diagnostics_follow_the_labeled_root_even_when_missed():
    meta = dict(services=['a', 'b'], event_assignments={'r:0': dict(service='b')})
    rows = [dict(run='r', end=i, y=1, target=1, event_ids=['r:0']) for i in (1, 2)]
    preds = [dict(window_id=f'r:{i}.000', y=1, target=1, alert=i == 1, ranking=['a', 'b'],
                  local_gate={'a': .1, 'b': .4 * i}, graph_gate={'a': .2, 'b': .2 * i}) for i in (1, 2)]
    event = event_results('F3-residual', rows, preds, meta)[0]
    assert event['root_local_gate'] == pytest.approx(.6)
    assert event['root_graph_gate'] == pytest.approx(.3)
    assert event['top1'] == 0 and event['top5'] == 1
    assert event['gated_top5'] == .5 and event['gated_mrr'] == .25


def test_fault_deltas_pair_mapped_injections_and_count_ties():
    def row(key, value):
        return dict(event_id=key, gated_top1=value, top1=value, gated_top5=value, gated_mrr=value)

    groups = {('D0', 'network_loss'): [row('a', '0'), row('b', '0.5'), row('c', '')],
              ('D2', 'network_loss'): [row('b', '0.5'), row('c', ''), row('a', '1')]}
    result, = fault_deltas(groups, 'D0')
    assert result['localization_events'] == 2 and result['gated_top1_delta'] == .5
    assert (result['improved'], result['tied'], result['declined']) == (1, 1, 0)
    groups['D2', 'network_loss'].pop()
    with pytest.raises(ValueError, match='Unpaired'):
        fault_deltas(groups, 'D0')


@pytest.mark.parametrize('ratio,folds', [(EQUAL, 3), (HOLDOUT, 5)])
def test_fold_summary_and_duplicate_test_event(tmp_path, ratio, folds):
    for fold in range(1, folds + 1):
        root = tmp_path / f'fold-{fold}'
        root.mkdir()
        write_csv(root / 'events.csv', [dict(event_id=i, split='test' if i == fold else 'train')
                                        for i in range(1, folds + 1)])
        write_csv(root / 'event_results.csv', [
            dict(model=name, event_id=fold, fault='cpu_load', detected=fold > 1,
                 window_recall=.5, gated_top1=None if name == 'oredge' else int(fold > 1),
                 gated_mrr=None if name == 'oredge' else .5)
            for name in MODELS])
        metrics = dict.fromkeys(DETECTION + ('forward_seconds', 'train_seconds', 'test_seconds'), fold / 10)
        write_csv(root / 'comparison.csv', [
            dict(model=name, event_ratio=ratio, **metrics, **dict.fromkeys(RANKING, None if name == 'oredge' else fold / 10))
            for name in MODELS])
        if fold == 3:
            summary(tmp_path)
    summary(tmp_path)
    with (tmp_path / 'summary.csv').open() as stream:
        results = {r['model']: r for r in csv.DictReader(stream)}
    assert results['teacher']['test_events'] == str(folds)
    assert float(results['teacher']['gated_top1_mean']) == pytest.approx((folds + 1) / 20)
    assert float(results['teacher']['gated_top1_std']) == pytest.approx(.1 if folds == 3 else .025 ** .5)
    assert results['oredge']['gated_top1_mean'] == ''
    with (tmp_path / 'fault_summary.csv').open() as stream:
        results = {r['model']: r for r in csv.DictReader(stream) if r['fault'] == 'cpu_load'}
    assert float(results['teacher']['gated_top1']) == pytest.approx(1 - 1 / folds)
    assert results['oredge']['gated_mrr'] == ''
    (tmp_path / 'fold-3/events.csv').write_bytes((tmp_path / 'fold-1/events.csv').read_bytes())
    with pytest.raises(ValueError, match='multiple folds'):
        summary(tmp_path)


def test_local_graph_discovery_filters_partial_smoke_and_legacy_runs(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from scripts.compare_local_graph import source_dir
    from teacher.data import dump

    monkeypatch.chdir(tmp_path)
    args = SimpleNamespace(app='tt', source='auto', folds=[1, 5], limit_per_group=0)
    for name, folds, limit, ratio in [('smoke', [1, 5], 6, HOLDOUT), ('old', [1, 5], 0, EQUAL),
                                      ('partial', [1], 0, HOLDOUT), ('complete', [1, 5], 0, HOLDOUT)]:
        for fold in folds:
            cache = tmp_path / 'artifacts' / f'tt-fault-event.{name}' / f'fold-{fold}' / 'cache'
            cache.mkdir(parents=True)
            dump(cache / 'metadata.json', dict(config=dict(event_ratio=ratio), smoke_limit_per_group=limit))
    assert source_dir(args).name == 'tt-fault-event.complete'
    args.folds = [1]
    with pytest.raises(ValueError, match='Choose --source'):
        source_dir(args)
