import numpy as np
import torch

from art.cli import evt_threshold
from art.data import prefix_adjacency
from art.model import ART, deviations, diagnose
from art.triage import fit_tree, predict_type


def test_art_edges_include_only_completed_prefix_calls_and_reverse_call_direction():
    rows = [dict(start=0., end=10.), dict(start=1., end=11.)]
    calls = [(0., 0, 1), (1., 0, 1), (9., 0, 2), (9.1, 1, 2), (10., 1, 2)]
    adj = prefix_adjacency(rows, calls, 3, 1)
    assert set(map(tuple, adj[0].nonzero().tolist())) == {(1, 0), (2, 0)}
    assert set(map(tuple, adj[1].nonzero().tolist())) == {(2, 0), (2, 1)}


def test_art_forecast_has_no_target_slice_and_no_batch_interaction():
    torch.manual_seed(42)
    model = ART(3, 2, hidden=8, graph_hidden=8).eval()
    x = torch.randn(6, 4, 4)
    x[..., 2:] = 1
    edges = torch.tensor([[1, 4], [0, 3]])
    first = model(x, edges)
    altered = x.clone()
    altered[:, -1] += 100
    torch.testing.assert_close(first, model(altered, edges))
    torch.testing.assert_close(first[:3], model(x[:3], edges[:, :1]))
    x[0, -1, 2] = 0
    error, observed = deviations(first, x)
    assert error[0, 0] == 0 and observed.sum() == 11
    error.mean().backward()
    assert model.regressor.weight.grad.abs().sum() > 0


def test_weighted_sld_cosine_and_evt_fallback():
    sld, ranking = diagnose(torch.tensor([[[2., 0.], [0., 1.], [0., 0.]]]), 2)
    torch.testing.assert_close(sld, torch.tensor([[4., 1.]]))
    assert ranking.argsort(descending=True).tolist() == [[0, 1, 2]]
    threshold, method = evt_threshold([.5, .5, .5])
    assert np.isfinite(threshold) and threshold > .5 and method == 'empirical'


def test_art_triage_can_split_and_merge_on_deviation_channels():
    vectors = [[3., 0.], [2., 0.], [0., 2.], [0., 3.]]
    labels = ['cpu', 'cpu', 'loss', 'loss']
    tree = fit_tree(vectors, labels, max_clusters=2)
    assert predict_type(tree, [1., 0.]) == ('cpu', [0])
    assert predict_type(tree, [0., 1.]) == ('loss', [0])
    assert predict_type(fit_tree(vectors, labels, max_clusters=1), [0., 3.]) == ('cpu', [])
