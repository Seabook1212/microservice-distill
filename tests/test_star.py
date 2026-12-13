import torch

from art.model import deviations
from star.model import STAR, SpatialAdaptiveNormalization, diagnose


def test_star_forecast_ignores_target_and_other_windows():
    torch.manual_seed(7)
    model = STAR(3, 4, hidden=8, graph_hidden=8, graph_output=8).eval()
    data = torch.randn(6, 4, 8)
    data[..., 4:] = 1
    edges = torch.tensor([[1, 2, 3], [0, 0, 4]])
    prediction = model(data, edges)
    changed = data.clone()
    changed[:, -1] += 42
    torch.testing.assert_close(prediction, model(changed, edges))
    torch.testing.assert_close(prediction[:3], model(data[:3], edges[:, :2]))
    torch.testing.assert_close(prediction[3:], model(data[3:], edges[:, 2:] - 3))

    data[0, -1, 4] = 0
    errors, observed = deviations(prediction, data)
    assert errors[0, 0] == 0 and observed.sum() == 23
    errors.mean().backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    assert model.regressor.weight.grad.abs().sum() > 0
    assert model.temporal_normalization.filters[0].weight.grad.abs().sum() > 0
    assert model.graph.normalization.embedding.weight.grad.abs().sum() > 0


def test_spatial_adaptive_normalization_handles_singleton_and_missing_edges():
    module = SpatialAdaptiveNormalization(2)
    torch.testing.assert_close(module(torch.ones(1, 1, 2), torch.zeros(1, 1, dtype=torch.long)),
                               torch.zeros(1, 1, 2))
    model = STAR(1, 2, hidden=4, graph_hidden=4, graph_output=4).eval()
    model.temporal_normalization.mix.detach().zero_()
    result = model(torch.zeros(1, 2, 4), torch.empty(2, 0, dtype=torch.long))
    assert result.shape == (1, 2) and torch.isfinite(result).all()


def test_star_sums_top_service_deviation_without_art_weighting():
    deviation = torch.tensor([[[2., 0.], [0., 1.], [0., 0.]]])
    system, score = diagnose(deviation, top_services=2)
    torch.testing.assert_close(system, torch.tensor([[2., 1.]]))
    assert score.argsort(descending=True).tolist() == [[0, 1, 2]]
