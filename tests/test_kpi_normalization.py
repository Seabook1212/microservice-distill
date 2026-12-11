import numpy as np
import torch

from teacher.data import FEATURES, METRICS, make_graph, train_intervals
from teacher.normalization import NodeNormalizer, ServiceKPIStats


def test_service_kpi_stats_fit_raw_train_samples_once():
    stats = ServiceKPIStats(2, 2)
    rows = [dict(start=0, end=2, split='train'), dict(start=1, end=3, split='train'),
            dict(start=3, end=4, split='val')]
    raw = {
        0: np.array([[0, 900, 900], [1, 10, np.nan], [2, 12, 20], [3, 14, 22], [4, 500, 500]]),
        1: np.array([[1, 100, 200], [2, 120, 220], [3, 140, 240], [4, 5000, 5000]]),
    }
    stats.update(raw, train_intervals(rows))
    stats.update({0: np.array([[1, 16, 24]])}, [(0, 1)])
    np.testing.assert_array_equal(stats.count, [[4, 3], [3, 3]])
    np.testing.assert_allclose(stats.mean, [[13, 22], [120, 220]])
    np.testing.assert_allclose(stats.metadata()['std'][0], [np.std([10, 12, 14, 16]), np.std([20, 22, 24])])


def test_service_normalization_preserves_non_kpi_values_and_applies_service_ids():
    k, f = len(METRICS), len(FEATURES)
    metrics = {i: np.array([[1., value, *([float('nan')] * (k - 1))]])
               for i, value in enumerate((11., 120.))}
    args = (0, 1, metrics, {0: [(1., 'INFO')]}, [(1., 0, 1, 5., 0., None, 'call')], 2)
    baseline, _ = make_graph(*args, dict(slice_seconds=1))
    service, _ = make_graph(*args, dict(slice_seconds=1, kpi_normalization='service-zscore'))
    assert torch.equal(service.x[:, 0, 0], torch.tensor([11., 120.]))
    torch.testing.assert_close(baseline.x[..., k:], service.x[..., k:])
    metadata = dict(config=dict(kpi_normalization='service-zscore'),
                    mean=[0.] * f, std=[1.] * f,
                    kpi_statistics=dict(mean=[[10.] * k, [100.] * k],
                                        std=[[2.] * k, [20.] * k], count=[[1] * k, [1] * k]))
    # Node-only inference can provide services in a different order than the cache.
    actual = NodeNormalizer(metadata)(service.x.flip(0), torch.tensor([1, 0]))
    torch.testing.assert_close(actual[:, 0, 0], torch.tensor([1., .5]))
    assert not actual[..., 1:k].any()
    torch.testing.assert_close(actual.flip(0)[..., k:], baseline.x[..., k:])
