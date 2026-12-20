import pytest
import torch
from torch_geometric.data import Batch

from student import temporal
from student.ablation import TEMPORAL, configuration
from student.distill import objective, temporal_loss
from student.model import Student
from teacher.data import make_graph
from teacher.model import Teacher
from teacher.topology import TTTopology, TT_DEPENDENCIES


def test_student_snapshots_match_independent_prefixes_and_keep_inference():
    model = Student(5, 8, 6, context_localization=True).eval()
    x = torch.randn(5, 4, 5)
    groups = torch.tensor([0, 0, 1, 1, 1])
    steps = (1, 2, 4)
    reference = model(x, groups)
    out = model(x, groups, temporal_steps=steps)
    assert out.keys() - reference.keys() == {'temporal_states'}
    assert out['temporal_states'].shape == (5, 3, 6)
    for k in reference:
        torch.testing.assert_close(out[k], reference[k])
    for j, t in enumerate(steps):
        torch.testing.assert_close(out['temporal_states'][:, j], model(x[:, :t], groups)['h_student'])
    for bad in [(4,), (0, 4), (2, 1, 4), (2, 2, 4), (1, 3), (2.5, 4)]:
        with pytest.raises(ValueError, match='1-based'):
            model(x, groups, temporal_steps=bad)


@pytest.mark.parametrize('mode,expected,count', [('state', .5, 2), ('delta', 2., 1)])
def test_temporal_math_and_mask(mode, expected, count):
    s = torch.tensor([[[1., 0.], [0., 2.]], [[0., 3.], [1., 0.]]], requires_grad=True)
    t = torch.tensor([[[0., 2.], [0., 3.]], [[1., 0.], [0., 1.]]], requires_grad=True)
    valid = torch.tensor([True, False])
    loss, n = temporal_loss(s, t, valid, mode)
    assert n == count and loss.item() == pytest.approx(expected)
    loss.backward()
    assert t.grad is None and s.grad[0].norm() > 0 and s.grad[1].norm() == 0
    zero, n = temporal_loss(s, t, valid & False, mode)
    assert n == 0 and zero.item() == 0
    # Different constant states have the same changes.
    a, b = s[:, :1].expand_as(s), t[:, :1].expand_as(t)
    assert temporal_loss(a, b, valid, 'delta')[0] == 0
    assert temporal_loss(a, b, valid, 'state')[0] > 0


@pytest.mark.parametrize('edge_gru', [False, True])
def test_prefix_rebuild_excludes_future_and_restores_static_prior(edge_gru):
    names = sorted({name for src, dsts in TT_DEPENDENCIES.items() for name in (src, *dsts)})
    topology = TTTopology([f'ts-{s}-service' for s in names], True)
    i, j = topology.edges[:, 0].tolist()
    cfg = dict(slice_seconds=1, bidirectional=True, edge_sequences=edge_gru)
    calls = [(0, i, j, 8, 0, 0, 'start'), (1, j, i, 11, None, None, 'a'),
             (2, j, i, 21, 1, 0, 'b'), (3, j, i, 900, 0, 1, 'c'),
             (4, i, j, 30, 1, 0, 'future')]
    full = topology(make_graph(0, 4, {}, {}, calls, len(names), cfg)[0])
    full.window_id = 'tt'
    full.x[:, 2:] = 999
    early = temporal.prefix_graph(full, 0, 2, calls, cfg, topology)
    expected = topology(make_graph(0, 2, {}, {}, calls[:3], len(names), cfg)[0])
    assert early.original_edge_index.tolist() == [[j], [i]]
    assert early.edge_attr[:, -1].sum() == full.edge_attr[:, -1].sum() + 2
    for key in ('x', 'edge_index', 'edge_attr', 'edge_sequence', 'edge_sequence_id'):
        if key in expected:
            torch.testing.assert_close(early[key], expected[key])
    assert temporal.prefix_graph(full, 0, 1, [], cfg, None).edge_index.shape == (2, 0)


@pytest.mark.parametrize('mode', ['state', 'delta'])
def test_cache_shuffle_frozen_teacher_and_training(tmp_path, monkeypatch, mode):
    cfg = dict(window_seconds=4, slice_seconds=1, edge_sequences=True)
    calls = [(1, 0, 1, 7, 0, None, 'a'), (3, 0, 1, 50, 1, None, 'b')]
    monkeypatch.setattr(temporal, 'discover', lambda *_: [dict(name='run')])
    monkeypatch.setattr(temporal, 'read_run_calls', lambda *_: calls)

    class Windows(list):
        root, topology = tmp_path, None
        meta = dict(config=cfg, services=['a', 'b'])

    ds = Windows()
    ds.rows = []
    (tmp_path / 'manifest.json').write_text('[]')
    for start in [0, 4]:
        g, evidence = make_graph(start, start+4, {}, {}, calls, 2, cfg)
        g.window_id = f'run:{start+4:.3f}'
        g.y, g.target = torch.zeros(1), torch.tensor([-1])
        ds.append(g)
        ds.rows.append(dict(run='run', start=start, end=start+4, edges=evidence, split='train'))
    model_cfg = dict(node_dim=34, edge_dim=9, hidden=8, heads=2, edge_gru_hidden=4)
    teacher = Teacher(**model_cfg).requires_grad_(False).eval()
    steps = (1, 2, 4)
    args = (ds, tmp_path / 'cache', teacher, dict(model_config=model_cfg))
    ds.rows[0]['edges'][0]['count'] = 3
    with pytest.raises(ValueError, match='trace/cache mismatch'):
        temporal.TemporalDataset(*args, 'digest', steps, 2, 'cpu')
    ds.rows[0]['edges'][0]['count'] = 2
    temporal.TemporalDataset(*args, 'digest', steps, 2, 'cpu')
    monkeypatch.setattr(temporal, 'discover', lambda *_: pytest.fail('Unexpected raw read'))
    cached = temporal.TemporalDataset(*args, 'digest', steps, 2, 'cpu')
    for digest, points in [('changed', steps), ('digest', (1, 3, 4))]:
        with pytest.raises(ValueError, match='cache mismatch'):
            temporal.TemporalDataset(*args, digest, points, 2, 'cpu')
    batch = Batch.from_data_list([cached[1], cached[0]])
    for j, t in enumerate(steps[:-1]):
        prefix = Batch.from_data_list([temporal.prefix_graph(ds[i], 4*i, t, calls, cfg, None)
                                       for i in (1, 0)])
        torch.testing.assert_close(batch.teacher_prefix[:, j], teacher(prefix)['h_teacher'])
    student = Student(34, 8, 8)
    out = student(batch.x, batch.batch, temporal_steps=steps)
    weights = dict(lambda_loc=1, lambda_repr=0, lambda_rel=0, lambda_temporal=.1)
    total, terms, counts = objective(out, batch, weights, teacher(batch), temporal_mode=mode)
    assert counts['localization'] == 0 and counts['temporal'] == (12 if mode == 'state' else 8)
    torch.testing.assert_close(total, terms['detection'] + .1 * terms['temporal'])
    terms['temporal'].backward()
    assert torch.isfinite(total) and student.gru.weight_ih_l0.grad.norm() > 0
    assert all(p.grad is None for p in teacher.parameters())


def test_temporal_ablation_changes_only_temporal_options():
    baseline, a, b = [configuration(mode, 42) for mode in TEMPORAL]
    assert baseline['influence'] == 'topology'
    for config, mode in [(a, 'state'), (b, 'delta')]:
        assert config.pop('temporal_mode') == mode
        assert config.pop('temporal_steps') == [3, 6, 10]
        assert config.pop('lambda_temporal') == .1
        assert config == baseline
