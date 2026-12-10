import json

import numpy as np
import pytest
import torch

from teacher.data import FEATURES, WindowDataset, fit_log_features, make_graph, train_intervals
from teacher.log_features import Drain, LogFeatures, log_tokens


def test_drain_generalizes_and_frozen_matching_keeps_unknown():
    miner = Drain()
    a = ('connect', 'failed', 'host-a')
    b = ('connect', 'failed', 'host-b')
    idx = miner.match(a, training=True)
    assert miner.match(b, training=True) == idx
    assert miner.templates == [('connect', 'failed', '*')]
    assert miner.match(('connect', 'failed', 'host-c')) == idx
    assert miner.match(('connect', 'succeeded', 'host-a')) is None
    assert len(miner.templates) == 1
    assert log_tokens('[2022-Apr-17 10:12:50.477409] <warning>: User alice already existed.', 'SN') == (
        log_tokens('[2022-Apr-17 10:13:10.477409] <warning>: User bob already existed.', 'SN')
    )


def test_log_fit_reads_only_union_of_training_window_intervals(monkeypatch):
    runs = [{'name': 'mixed'}, {'name': 'test'}]
    windows = {'mixed': [dict(split='train', start=0, end=3), dict(split='train', start=1, end=4),
                         dict(split='val', start=4, end=8)],
               'test': [dict(split='test', start=1, end=4)]}
    seen = []

    def fake_logs(run, *args, **kwargs):
        seen.append(run['name'])
        return {0: [(1., 'ERROR', ('train',)), (3., 'ERROR', ('train',)),
                    (5., 'ERROR', ('validation',))]}, {}

    monkeypatch.setattr('teacher.data.read_logs', fake_logs)
    features = fit_log_features(runs, windows, ['svc'], {}, None)
    assert train_intervals(windows['mixed']) == [(0, 4)]
    assert set(seen) == {'mixed'}
    assert features.counts == [0, 2]
    assert features.category(('validation',)) == 0
    assert np.isfinite(features.baseline).all()
    assert np.isfinite(features.excitation).all()


def test_intensity_is_causal_and_dynamic_width_keeps_legacy_channels():
    model = LogFeatures()
    model.size = 2
    model.baseline = np.array([0., 1.])
    model.excitation = np.array([[.1, 0.], [.3, .5]])
    events = [(0., 'ERROR', 0), (.5, 'INFO', 0), (2., 'ERROR', 1), (3., 'ERROR', 1)]
    values, observed = model.intensities(0, np.array([.25, 1., 2.]), events)
    np.testing.assert_array_equal(observed, [False, True, True])
    assert values[1, 1] == pytest.approx(1 + .9 * np.exp(-1.5))
    assert values[2, 1] == pytest.approx(1 + .9 * np.exp(-4.5) + 1.5)
    cfg = {'slice_seconds': 1}
    old, _ = make_graph(0, 2, {}, {0: events}, [], 2, cfg)
    new, _ = make_graph(0, 2, {}, {0: events}, [], 2, cfg, log_model=model)
    f = len(FEATURES)
    assert new.x.shape == (2, 2, 2 * (f + 2))
    torch.testing.assert_close(old.x[..., :f], new.x[..., :f])
    torch.testing.assert_close(old.x[..., f:], new.x[..., f+2:2*f+2])
    assert not new.x[1].any()


def test_legacy_random_window_cache_is_rejected(tmp_path):
    (tmp_path / 'metadata.json').write_text(json.dumps({'config': {'protocol': 'eadro'}}))
    (tmp_path / 'manifest.json').write_text('[]')
    with pytest.raises(ValueError, match='Legacy randomized Eadro cache'):
        WindowDataset(tmp_path, 'train')
