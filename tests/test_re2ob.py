import csv
import json
from collections import Counter
from copy import deepcopy
from types import SimpleNamespace

import pytest

from scripts.compare_local_graph import source_dir
from scripts.fault_event_report import check, re2ob_events
from student.data import manifest_hash
from teacher import re2ob
from teacher.data import dump, make_graph, node_feature_names, protocol_config, window_identity


def test_local_graph_case_cache_and_event_audit(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    cfg = protocol_config(dict(app=re2ob.APP, seed=42, re2ob_smoke_groups=1,
                               log_features='levels', kpi_normalization='service-zscore',
                               window_seconds=10, slice_seconds=1, stride_seconds=1), 're2ob')
    runs = [dict(name=f're2ob_checkoutservice_delay_{i}', inject=i * 500, split=split,
                 meta=dict(start=i * 500 - 180, end=i * 500 + 180, faults=[dict(name='checkoutservice')]))
            for i, split in enumerate(('train', 'val', 'test'), start=1)]
    services = list(re2ob.SERVICES)
    windows, cases, _ = re2ob.plan_windows(runs, services, cfg, 0)
    rows = [dict(r, file=f'{i}.pt') for i, r in enumerate(r for block in windows.values() for r in block)]
    meta = dict(config=cfg, services=services, source_windows=window_identity(rows), smoke_limit_per_group=0)
    cache = tmp_path / 'artifacts/re2ob-comparison.example/teacher-cache'
    cache.mkdir(parents=True)
    dump(cache / 'metadata.json', meta)
    dump(cache / 'manifest.json', rows)
    dump(cache / 'audit.json', dict(segments=cases, summary={}))
    args = SimpleNamespace(app='re2ob', source='auto', folds=[1], limit_per_group=0, re2ob_smoke_groups=0)
    with pytest.raises(ValueError, match='Choose --source'):
        source_dir(args)
    args.re2ob_smoke_groups = 1
    source = source_dir(args)
    assert source.resolve() == cache.parent
    loaded, test, events = check(tmp_path, source, 're2ob', 1, 0, teacher_only=True)
    assert loaded == meta and len(test) == 341 and sum(r['y'] for r in test) == 171
    assert events['re2ob_checkoutservice_delay_3:0']['fault'] == 'delay'
    assert len(events) == 3
    modalities, graphs = source / 'eadro-cache', source / 'art-graphs'
    modalities.mkdir()
    graphs.mkdir()
    shared = dict(app=re2ob.APP, split_policy=re2ob.POLICY, services=services,
                  source_windows=meta['source_windows'], smoke_limit_per_group=0)
    dump(modalities / 'metadata.json', shared)
    dump(modalities / 'manifest.json', rows)
    dump(graphs / 'metadata.json', dict(format='art_prefix_v1', manifest_sha256=manifest_hash(cache),
                                         source_windows=meta['source_windows']))
    assert check(tmp_path, source, 're2ob', 1, 0) == (loaded, test, events)
    dump(modalities / 'metadata.json', dict(shared, services=services[::-1]))
    with pytest.raises(ValueError, match='Mismatched'):
        check(tmp_path, source, 're2ob', 1, 0)
    with pytest.raises(ValueError, match='single fixed'):
        check(tmp_path, source, 're2ob', 2, 0, teacher_only=True)
    with pytest.raises(ValueError, match='seed and fold'):
        re2ob_events(dict(meta, config=dict(cfg, re2ob_fold=1)), cases, rows)
    broken = deepcopy(cases)
    broken[runs[-1]['name']][0] = ('train', 1320, 1499)
    with pytest.raises(ValueError, match='case intervals'):
        re2ob_events(meta, broken, rows)
    with pytest.raises(ValueError, match='manifest differs'):
        re2ob_events(meta, cases, rows[:-1])


def test_case_balanced_splits_and_window_boundaries(tmp_path):
    for rep in (1, 2, 3):
        inject = 200 + 100 * rep
        folder = tmp_path / f're2ob_checkoutservice_cpu_{rep}'
        folder.mkdir()
        (folder / 'inject_time.txt').write_text(str(inject))
        (folder / 'metrics.json').write_text(json.dumps({
            'checkoutservice_cpu': [[inject - 20, 1.], [inject + 20, 2.]],
        }))
        (folder / 'logs.csv').touch()
        (folder / 'traces.csv').touch()
    cfg = protocol_config(dict(app=re2ob.APP, data_root=str(tmp_path), window_seconds=10,
                               slice_seconds=1, stride_seconds=1, re2ob_horizon_seconds=20), 're2ob')
    runs = re2ob.discover(cfg)
    windows, _, _ = re2ob.plan_windows(runs, list(re2ob.SERVICES), cfg, 0)
    assert {run['split'] for run in runs} == {'train', 'val', 'test'}
    for run in runs:
        rows = windows[run['name']]
        assert Counter(row['y'] for row in rows) == {0: 10, 1: 11}
        for row in rows:
            assert row['split'] == run['split']
            if row['y']:
                assert row['start'] >= run['inject']
                assert re2ob.SERVICES[row['target']] == 'checkoutservice'
            else:
                assert row['end'] < run['inject']
                assert row['target'] == -1 and not row['event_ids']
    rotated = [re2ob.discover(dict(cfg, re2ob_fold=i)) for i in (1, 2, 3)]
    assert rotated[0] == runs
    for run in runs:
        assert {r['split'] for fold in rotated for r in fold if r['name'] == run['name']} == {'train', 'val', 'test'}
    repeated, _, _ = re2ob.plan_windows(re2ob.discover(cfg), list(re2ob.SERVICES), cfg, 0)
    assert window_identity(r for rows in windows.values() for r in rows) == window_identity(
        r for rows in repeated.values() for r in rows)


def test_trace_parent_completion_alias_and_dynamic_feature_layout(tmp_path):
    fields = ('traceID', 'spanID', 'parentSpanID', 'serviceName', 'startTime', 'duration', 'statusCode')
    with (tmp_path / 'traces.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(fields)
        writer.writerows([
            ('x', 'parent', '', 'frontendservice', 10_000_000, 3_000_000, '0.0'),
            ('x', 'child', 'parent', 'checkoutservice', 10_100_000, 1000, '4.0'),
            ('x', 'child', 'parent', 'checkoutservice', 10_100_000, 1000, '4.0'),
            ('y', 'unmatched', 'parent', 'checkoutservice', 10_100_000, 1000, ''),
        ])
    run = dict(path=tmp_path, meta=dict(start=9, end=15))
    audit = Counter()
    calls = re2ob.read_calls(run, {'frontend': 0, 'checkoutservice': 1}, audit)
    assert calls == [(13., 0, 1, 1., 1., 1., 'x:child')]
    assert audit['duplicate_span'] == audit['parent_unavailable'] == 1
    cfg = dict(app=re2ob.APP, slice_seconds=1, bidirectional=True)
    early, _ = make_graph(9, 12, {}, {}, calls, 2, cfg)
    graph, _ = make_graph(9, 13, {}, {}, calls, 2, cfg)
    names = node_feature_names(cfg)
    assert early.original_edge_index.numel() == 0
    assert graph.x.shape == (2, 4, 2 * len(names))
    assert graph.edge_index.tolist() == [[0, 1], [1, 0]]
    assert graph.x[1, -1, names.index('in_count')] > 0
    assert graph.edge_attr[0, 4:8].tolist() == [1., 1., 1., 1.]
    assert re2ob.span_status('') == (None, None)


def test_re2ob_rotation_preserves_original_shuffle_and_group_balance():
    groups = [[f're2ob_{service}_{fault}_{i}' for i in (1, 2, 3)]
              for fault in ('cpu', 'loss') for service in ('adservice', 'frontend')]
    names = [name for group in groups for name in group]
    folds = [re2ob.case_roles(reversed(names), 42, fold) for fold in (1, 2, 3)]
    # Seed 42 originally assigned repetition 2 to training for the first pair.
    assert [fold[names[1]] for fold in folds] == ['train', 'test', 'val']
    for group in groups:
        for fold in folds:
            assert {fold[name] for name in group} == {'train', 'val', 'test'}
    for name in names:
        assert {fold[name] for fold in folds} == {'train', 'val', 'test'}
    with pytest.raises(ValueError, match='fold'):
        re2ob.case_roles(names, 42, 4)
    with pytest.raises(ValueError, match='three repetitions'):
        re2ob.case_roles(names[:-1], 42, 1)
