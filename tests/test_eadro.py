import numpy as np
import pytest
import torch

from eadro.cli import report_metrics
from eadro.data import (Windows, audit_split, plan_eadro_windows, telemetry_series,
                        upstream_split, window_identity)
from eadro.hawkes import likelihood_baseline
from eadro.model import Eadro, joint_loss
from teacher.data import dump, matched_windows


def test_public_shuffle_keeps_upstream_test_membership():
    windows = {'first': [{'id': i} for i in range(50)],
               'second': [{'id': i} for i in range(50, 101)]}
    assert upstream_split(windows, 42, .3) == 1
    upstream = np.arange(101)
    np.random.RandomState(42).shuffle(upstream)
    rows = [row for group in windows.values() for row in group]
    assert {r['id'] for r in rows if r['split'] == 'test'} == set(upstream[70:100])
    assert {r['id'] for r in rows if r['split'] == 'val'} == set(upstream[63:70])
    assert {r['id'] for r in rows if r['split'] == 'train'} == set(upstream[:63])
    assert [row['id'] for row in rows] == sorted(row['id'] for row in rows)


def test_split_audit_counts_shared_events_and_true_interval_overlap():
    rows = {'r': [dict(start=0, end=10, split='train', event_ids=['a']),
                  dict(start=1, end=11, split='test', event_ids=['a']),
                  dict(start=10, end=20, split='test', event_ids=['b'])],
            'other': [dict(start=1, end=11, split='test', event_ids=['c'])]}
    assert audit_split(rows) == {'test_windows_overlapping_train': 1,
                                 'test_events_shared_with_train': 1}


def test_run_temporal_shares_a_crossing_event_but_not_its_telemetry():
    runs = [
        dict(name='fault', normal=False,
             meta=dict(start=1000., end=1099., faults=[dict(name='service', start=1059., duration=18)])),
        dict(name='normal', normal=True, meta=dict(start=2000., end=2099., faults=[])),
    ]
    cfg = dict(app='TT', window_seconds=3, stride_seconds=1, positive_overlap=1.)
    services = ['service']
    windows, _ = plan_eadro_windows(runs, services, cfg, 2, 'run-temporal', .3)
    rows = [r for group in windows.values() for r in group]
    assert {r['split'] for r in windows['fault']} == {'train', 'val', 'test'}
    assert audit_split(windows, include_validation=True) == {
        'test_windows_overlapping_train': 0, 'test_events_shared_with_train': 1,
        'validation_events_shared_with_train': 1, 'test_events_shared_with_validation': 1,
    }
    meta = dict(services=services, source_windows=window_identity(rows), split_policy='run-temporal',
                requested_test_ratio=.3, smoke_limit_per_group=2)
    matched, segments, _ = matched_windows(runs, services, cfg, meta, rows)
    assert segments['fault'] == [('train', 1000., 1063), ('val', 1063, 1070), ('test', 1070, 1099.)]
    assert matched == windows
    for run, group in matched.items():
        bounds = {name: (lo, hi) for name, lo, hi in segments[run]}
        for row in group:
            lo, hi = bounds[row['split']]
            assert lo <= row['start'] < row['end'] < hi


@pytest.mark.parametrize('attention', ['public', 'dot-product'])
def test_eadro_batch_separation_and_joint_training(attention):
    torch.manual_seed(42)
    model = Eadro(3, 10, 4, [[0, 1], [1, 2]], graph_hidden=8, attention=attention).eval()
    inputs = [torch.randn(2, 3, 10, 7), torch.randn(2, 3, 10, 1), torch.randn(2, 3, 4)]
    with torch.no_grad():
        det, loc = model(*inputs)
        assert (det.shape, loc.shape) == ((2, 2), (2, 3))
        for i in (0, 1):
            for expected, actual in zip((det, loc), model(*(x[i:i+1] for x in inputs)), strict=True):
                torch.testing.assert_close(expected[i:i+1], actual)
    model.train()
    det, loc = model(*inputs)
    joint_loss(det, loc, torch.tensor([1, 0]), torch.tensor([2, -1]), .5).backward()
    assert model.locate[-1].weight.grad.abs().sum() > 0
    assert model.detect[-1].weight.grad.abs().sum() > 0
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)


def test_unmapped_root_does_not_enter_localization_loss():
    det = torch.tensor([[0., 1.], [1., 0.]], requires_grad=True)
    loc = torch.randn(2, 3, requires_grad=True)
    joint_loss(det, loc, torch.tensor([1, 0]), torch.tensor([-1, -1]), .5).backward()
    assert det.grad.abs().sum() > 0 and loc.grad.abs().sum() == 0


def test_telemetry_uses_callee_and_completed_second():
    metrics = {0: np.array([[0., *[1.]*7], [1., *[2.]*7], [1., *[4.]*7]])}
    calls = [(1.1, 0, 1, 10., None, None, 'a'), (2., 0, 1, 30., None, None, 'b')]
    _, kpi, seen, traces = telemetry_series(dict(meta=dict(start=0., end=3.)), metrics, calls, 2)
    assert seen[0, 1].all() and not seen[1].any()
    np.testing.assert_array_equal(kpi[0, 1], np.full(7, 3.))
    np.testing.assert_array_equal(traces[1, :, 0], [0., 0., 20., 0.])
    assert not traces[0].any()


def test_window_hawkes_baseline_fits_observed_marks():
    np.testing.assert_allclose(likelihood_baseline(np.array([2.]), np.array([1]), 3, 10),
                               [0., .1, 0.])
    separated = likelihood_baseline(np.array([2., 8.]), np.array([0, 0]), 2, 10)
    clustered = likelihood_baseline(np.array([2., 2.002]), np.array([0, 0]), 2, 10)
    assert np.isfinite(clustered).all() and 0 < clustered[0] < separated[0]


def test_shard_reads_window_from_manifest(tmp_path):
    row = dict(run='r', start=2., end=12., split='train', y=1, target=2,
               event_ids=['r:0'], offset=3, log_row=0)
    dump(tmp_path / 'manifest.json', [row])
    dump(tmp_path / 'metadata.json', dict(format='eadro_v1', steps=10,
                                          source_windows=window_identity([row])))
    kpi = torch.arange(3 * 16 * 7).reshape(3, 16, 7)
    torch.save(dict(kpi=kpi, traces=torch.zeros(3, 16, 1), logs=torch.ones(1, 3, 2)),
               tmp_path / 'r.pt')
    x, _, logs, y, target = Windows(tmp_path, 'train')[0]
    assert torch.equal(x, kpi[:, 3:13])
    assert logs.shape == (3, 2) and (y, target) == (1, 2)


def test_rank_metric_denominator_includes_missed_alerts():
    rows = [dict(y=1, target=1, probability=.2, ranking=[1, 0]),
            dict(y=1, target=1, probability=.9, ranking=[0, 1]),
            dict(y=0, target=-1, probability=.1, ranking=[0, 1])]
    report = report_metrics(rows, .5)
    assert report['localization_denominator'] == 2
    assert report['top1'] == .5 and report['gated_top1'] == 0
    assert report['gated_top3'] == .5
    assert report['gated_ndcg3'] == pytest.approx(.5 / np.log2(3))
