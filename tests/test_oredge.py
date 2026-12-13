from types import SimpleNamespace

import torch

from eadro.data import TRACE_FEATURES, Windows, telemetry_series
from oredge.cli import TrainingWindows, model_inputs
from oredge.model import OrEdge, loss_fn
from teacher.data import dump, window_identity


def test_oredge_preserves_time_axis_and_scores_each_window_independently():
    torch.manual_seed(42)
    model = OrEdge(10, 7, 3, 2)
    kpi = torch.randn(2, 3, 10, 7)
    logs = torch.rand(2, 3, 3)
    traces = torch.randn(2, 3, 10, 2)
    output = model(kpi, logs, traces)
    scores = output['service_logits'].softmax(-1)[..., 1]
    assert output['errors'].shape == (2, 3, 12)
    torch.testing.assert_close(output['probability'], scores.max(-1).values)
    torch.testing.assert_close(output['probability'][:1], model(kpi[:1], logs[:1], traces[:1])['probability'])
    permutation = [1, 2, 0]
    reordered = model(kpi[:, permutation], logs[:, permutation], traces[:, permutation])
    torch.testing.assert_close(scores[:, permutation], reordered['service_logits'].softmax(-1)[..., 1])
    residual = torch.zeros_like(traces)
    residual[0, 1, 2, 0] = 1.  # Only one service and channel can gain spectral error.
    error = model.error_features(residual)
    assert error[0, 1, 0] > 0 and error.count_nonzero() == 1


def test_oredge_updates_core_and_classifier_with_partial_labels_and_missing_telemetry():
    torch.manual_seed(42)
    model = OrEdge(10, 2, 1, 2)
    inputs = (torch.rand(2, 2, 10, 2), torch.zeros(2, 2, 1), torch.zeros(2, 2, 10, 2))
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001)
    for labels, expected_cls in [(torch.full((2, 2), -1), False),
                                  (torch.tensor([[0, 1], [-1, 0]]), True)]:
        optimizer.zero_grad()
        output = model(*inputs)
        loss, reconstruction, classification = loss_fn(output, labels, .5)
        assert torch.isfinite(loss) and reconstruction > 0
        assert bool(classification > 0) == expected_cls
        loss.backward()
        assert all(torch.isfinite(p.grad).all() for p in model.parameters())
        if expected_cls:
            core = model.core.project.weight.detach().clone()
            classifier = model.classifier[-1].weight.detach().clone()
            optimizer.step()
            assert not torch.equal(core, model.core.project.weight)
            assert not torch.equal(classifier, model.classifier[-1].weight)


def test_unmapped_abnormal_window_never_becomes_negative_service_supervision():
    windows = SimpleNamespace(meta=dict(steps=10, services=['a', 'b']),
                              rows=[dict(y=0, target=-1), dict(y=1, target=1), dict(y=1, target=-1)])
    labels = TrainingWindows(windows, .5).labels
    assert labels.tolist() == [[0, 0], [0, 1], [-1, -1]]


def test_optional_trace_counts_use_completed_calls_and_preserve_eadro_reader(tmp_path):
    run = dict(meta=dict(start=0., end=3.))
    calls = [(1.1, 0, 1, 10., None, None, 'a'), (2., 0, 1, 30., None, None, 'b'),
             (2.1, 1, 0, 90., None, None, 'c')]
    _, kpi, _, full = telemetry_series(run, {}, calls, 2, trace_count=True)
    _, _, _, latency = telemetry_series(run, {}, calls, 2)
    assert (full[..., :1] == latency).all()
    assert full[1, 2].tolist() == [20., 2.]
    assert full[0, 3].tolist() == [90., 1.]
    assert not full[:, :2].any()
    rows = [dict(run='r', start=0., end=2., split='train', y=0, target=-1,
                 event_ids=[], offset=1, log_row=0)]
    dump(tmp_path / 'manifest.json', rows)
    dump(tmp_path / 'metadata.json', dict(format='eadro_v1', steps=2, source_windows=window_identity(rows),
                                          trace_with_count_features=list(TRACE_FEATURES)))
    torch.save(dict(kpi=torch.from_numpy(kpi), traces=torch.from_numpy(latency),
                    trace_with_count=torch.from_numpy(full), logs=torch.zeros(1, 2, 1)), tmp_path / 'r.pt')
    native = Windows(tmp_path, 'train')[0]
    extended = Windows(tmp_path, 'train', trace_count=True)[0]
    torch.testing.assert_close(native[1], extended[1][..., :1])
    batch = tuple(value.unsqueeze(0) for value in native[:3])
    _, _, padded = model_inputs(batch, torch.device('cpu'), 'latency-zero')
    torch.testing.assert_close(padded[..., :1], batch[1])
    assert padded.shape == (1, 2, 2, 2) and not padded[..., 1].any()
