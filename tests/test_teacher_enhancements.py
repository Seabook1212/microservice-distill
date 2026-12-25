import pytest
import torch
from torch_geometric.data import Batch, Data

from scripts.compare_teacher import effects, variants
from teacher.model import Teacher, loss_fn
from teacher.shortcut import window_statistics


def graph(n):
    edges = torch.tensor([[0], [1]])
    x = torch.randn(n, 4, 6)
    x[:, :, 3:] = 1
    x[0, 0, :3] = torch.tensor([1.e5, -3000., 55.])
    return Data(x=x, edge_index=edges, edge_attr=torch.ones(1, 9), original_edge_index=edges,
                service_id=torch.arange(n), window_id=str(n), candidate=torch.ones(n, dtype=torch.bool),
                y=torch.ones(1), target=torch.tensor([0]))


def test_masked_statistics_and_midrank_only_use_peers_in_the_same_window():
    first = graph(4)
    first.x[:, :, 0] = torch.tensor([[1., 5., 3., 99.], [3., 3., 3., 3.],
                                     [5., 5., 5., 5.], [10., 10., 10., 10.]])
    first.x[0, -1, 3] = 0
    first.x[-1, :, 3] = 0
    second = graph(2)
    second.x[1, :, 3] = 0
    stats = window_statistics(Batch.from_data_list([first, second]), 1)
    torch.testing.assert_close(stats[:4], window_statistics(Batch.from_data_list([first]), 1))
    assert stats[0, :5].sinh().tolist() == pytest.approx([3., 5., (8 / 3) ** .5, 3., 4.])
    assert stats[:, 5].tolist() == [-.5, -.5, 1., 0., 0., 0.]
    assert stats[:, 6].tolist() == [1., 1., 1., 0., 1., 0.]
    assert not stats[[3, 5]].any()
    supported = torch.tensor([[True], [True], [False], [True]])
    restricted = window_statistics(Batch.from_data_list([first]), 1, supported)
    assert not restricted[2].any()
    assert restricted[:, 5].tolist() == [0., 0., 0., 0.]


@pytest.mark.parametrize('name,options', variants(20.).items())
def test_factorial_teacher(name, options):
    torch.manual_seed(12)
    batch = Batch.from_data_list([graph(4), graph(3)])
    original = batch.x.clone()
    cfg = dict(node_dim=6, edge_dim=9, hidden=16, context_localization=True, localization_mode='concat')
    torch.manual_seed(42)
    reference = Teacher(**cfg).eval()
    rng = torch.get_rng_state()
    torch.manual_seed(42)
    model = Teacher(**cfg, kpi_width=2, **options).eval()
    assert torch.equal(rng, torch.get_rng_state())
    if name == 'D0':
        model.load_state_dict(reference.state_dict(), strict=True)
    clipped = original.clone()
    if options['input_clip']:
        clipped[..., :2].clamp_(-20, 20)
    torch.testing.assert_close(model.gru_input(batch.x), clipped)
    controlled = batch.clone()
    controlled.x = clipped
    base, out = reference(controlled), model(batch)
    for key in ('h_teacher', 'h_local', 'detection_logits'):
        torch.testing.assert_close(base[key], out[key])
    state = None
    for x in batch.x.unbind(1):
        local, state = model.step(x, state)
    torch.testing.assert_close(local, out['h_local'])
    torch.testing.assert_close(original, batch.x)
    expected = model.node_mlp(local) if options['node_mlp'] else local
    torch.testing.assert_close(out['h_localization'][:, :16], expected)
    if options['statistical_shortcut']:
        torch.testing.assert_close(out['h_localization'][:, 32:], model.shortcut(window_statistics(batch, 2)))
        torch.testing.assert_close(model.localization[0].weight.view(8, 3, 48)[:, :, :32],
                                   reference.localization[0].weight.view(8, 3, 32))
    else:
        assert out['h_localization'].size(1) == 32
    if name == 'D0':
        torch.testing.assert_close(out['localization_logits'], base['localization_logits'])
    loss_fn(out, batch)[0].backward()
    for layer in (model.node_mlp, model.shortcut):
        if layer is not None:
            assert all(p.grad is not None and p.grad.isfinite().all() for p in layer.parameters())
            assert layer[0].weight.grad.abs().sum() > 0


def test_marginal_effects_pair_only_matching_folds_and_other_switches():
    rows = []
    for fold in (1, 2):
        for name, options in variants(20).items():
            score = .1 * fold + .01 * bool(options['input_clip']) + .04 * options['node_mlp']
            rows.append(dict(app='tt', fold=str(fold), model=name, validation_gated_top1=score,
                             validation_f1=.9, f1=.8, top1=score, gated_top1=score, gated_top5=.99,
                             gated_mrr=score, forward_seconds=1.))
    pairs, averages = effects(rows)
    assert len(pairs) == 24
    assert all(r['pairs'] == 8 for r in averages)
    assert {r['factor']: r['gated_top1_pp'] for r in averages} == pytest.approx(
        {'clip': 1., 'mlp': 4., 'stats': 0.})
    with pytest.raises(ValueError, match='Incomplete'):
        effects(rows[:-1])


def test_invalid_switches():
    with pytest.raises(ValueError, match='input_clip'):
        Teacher(34, 9, input_clip=float('nan'))
    with pytest.raises(ValueError, match='kpi_width'):
        Teacher(34, 9, input_clip=20.)
    with pytest.raises(ValueError, match='concat'):
        Teacher(34, 9, node_mlp=True)
