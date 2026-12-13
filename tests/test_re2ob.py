import csv
import json
from collections import Counter

from teacher import re2ob
from teacher.data import make_graph, node_feature_names, protocol_config, window_identity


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
