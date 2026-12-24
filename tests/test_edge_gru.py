import math

import pytest
import torch
from torch_geometric.data import Batch

from teacher.data import make_graph
from teacher.edge_gru import EdgeGRU, OBSERVED
from teacher.model import Teacher, loss_fn
from teacher.topology import TTTopology, TT_DEPENDENCIES


def graph(calls=(), nodes=3, *, sequences=True, reverse=True):
    cfg = dict(slice_seconds=1, bidirectional=reverse, edge_sequences=sequences)
    data, _ = make_graph(0, 4, {}, {}, calls, nodes, cfg)
    data.y = torch.tensor([float(bool(calls))])
    data.target = torch.tensor([1 if calls else -1])
    data.window_id = str(nodes)
    return data


CALLS = [(1, 0, 1, 10, None, None, 'a'), (2, 2, 1, 5, 0, None, 'b'),
         (3, 0, 1, 300, 1, 0, 'c'), (4, 1, 0, 4, 0, 1, 'd')]


def test_edge_bins_masks_gap_and_legacy_features():
    calls = [(0, 2, 1, 2, 1, 1, 'excluded'), (.5, 0, 1, 30, 0, None, 'e'),
             *CALLS, (4.01, 1, 2, 8, 1, 0, 'future')]
    data = graph(calls)
    legacy = graph(calls, sequences=False)
    assert 'edge_sequence' not in legacy
    for key in ('x', 'edge_attr', 'edge_index', 'original_edge_index'):
        assert torch.equal(data[key], legacy[key])
    assert data.original_edge_index.tolist() == [[0, 1, 2], [1, 0, 1]]
    assert data.edge_sequence.shape == (3, 4, 9)
    assert data.edge_sequence_id.tolist() == [0, 1, 2, 0, 1, 2]
    assert data.edge_sequence[0, 0].tolist() == pytest.approx(
        [math.log1p(2), math.log1p(20), math.log1p(29), 0, 0, 1, 1, 0, 0])
    assert data.edge_sequence[0, 1].count_nonzero() == 0
    assert data.edge_sequence[0, 2, 3:].tolist() == pytest.approx([1, 0, 1, 1, 1, math.log1p(2)])
    assert data.edge_sequence[1, 3, 4] == 1
    assert graph(calls, reverse=False).edge_sequence_id.tolist() == [0, 1, 2]


def test_masked_gru_matches_only_observed_steps_and_static_links():
    names = sorted({name for src, dsts in TT_DEPENDENCIES.items() for name in (src, *dsts)})
    services = [f'ts-{name}-service' for name in names]
    topology = TTTopology(services, True)
    src, dst = topology.edges[:, 0].tolist()
    observed = topology(graph([(2, src, dst, 7, None, None, 'a'),
                               (4, src, dst, 2, None, None, 'b')], len(names)))
    empty = topology(graph(nodes=len(names)))
    encoder = EdgeGRU(8)
    batch = Batch.from_data_list([empty, observed, empty, observed])
    states = encoder(batch)
    seq = observed.edge_sequence[:, [1, 3]]
    _, expected = encoder.gru(encoder.project(seq))
    assert states[batch.edge_attr[:, -1] == 1].count_nonzero() == 0
    torch.testing.assert_close(states[batch.edge_attr[:, -1] == 0], expected[0].expand(4, -1))
    assert encoder(Batch.from_data_list([empty])).count_nonzero() == 0


@pytest.mark.parametrize('mode,width', [('graph', 16), ('concat', 8), ('concat', 16), ('concat', 32)])
def test_edge_gru_isolation_order_gradients_and_reload(tmp_path, mode, width):
    torch.manual_seed(42)
    cfg = dict(node_dim=34, edge_dim=9, edge_gru_hidden=width, dropout=0,
               context_localization=True, localization_mode=mode)
    model = Teacher(**cfg).eval()
    first, empty, last = graph(CALLS), graph(nodes=2), graph(CALLS[:2], nodes=4)
    mixed = Batch.from_data_list([first, empty, last])
    out = model(mixed)
    assert out['h_teacher'].shape == (9, 64)
    if mode == 'concat':
        torch.testing.assert_close(out['h_localization'], torch.cat((out['h_local'], out['h_teacher']), dim=1))
        assert model.localization[0].in_features == 384
    assert torch.equal(out['original_edge_index'], mixed.original_edge_index)
    states = model.edge_gru(mixed)
    torch.testing.assert_close(states[:3], states[3:6])
    assert not torch.allclose(states[0], states[1])  # Actual reciprocal call.
    for i, window in enumerate((first, empty, last)):
        single = model(Batch.from_data_list([window]))
        torch.testing.assert_close(out['h_teacher'][mixed.batch == i], single['h_teacher'])
        torch.testing.assert_close(out['detection_logits'][i], single['detection_logits'][0])
    # Change the order of latencies on one edge only, holding x and window summaries fixed.
    swapped = mixed.clone()
    swapped.edge_sequence[0, [0, 2], 1:3] = mixed.edge_sequence[0, [2, 0], 1:3]
    assert not torch.allclose(model(swapped)['h_teacher'][:3], out['h_teacher'][:3])
    torch.testing.assert_close(model(swapped)['h_local'], out['h_local'])
    padded = mixed.clone()
    padded.edge_sequence[..., 1][padded.edge_sequence[..., OBSERVED] == 0] = 999
    torch.testing.assert_close(model(padded)['h_teacher'], out['h_teacher'])
    loss, _, _, count = loss_fn(out, mixed)
    assert count == 2 and torch.isfinite(loss)
    opt = torch.optim.AdamW(model.parameters())
    recurrent = model.edge_gru.gru.weight_hh_l0
    before = recurrent.detach().clone()
    loss.backward()
    assert torch.isfinite(recurrent.grad).all() and recurrent.grad.norm() > 0
    opt.step()
    assert not torch.equal(recurrent, before)
    path = tmp_path / 'best.pt'
    torch.save(dict(model=model.state_dict(), model_config=cfg), path)
    state = torch.load(path, weights_only=False)
    loaded = Teacher(**state['model_config']).eval()
    loaded.load_state_dict(state['model'])
    torch.testing.assert_close(loaded(mixed)['localization_logits'], model(mixed)['localization_logits'])


@pytest.mark.parametrize('mode,width', [('graph', 16), ('concat', 8), ('concat', 16), ('concat', 32)])
def test_pair_preserves_baseline_initialization_and_rng(mode, width):
    torch.manual_seed(42)
    baseline = Teacher(34, 9, localization_mode=mode, context_localization=True)
    expected = torch.get_rng_state()
    torch.manual_seed(42)
    variant = Teacher(34, 9, localization_mode=mode, context_localization=True, edge_gru_hidden=width)
    assert torch.equal(torch.get_rng_state(), expected)
    for name, weight in baseline.named_parameters():
        other = variant.get_parameter(name)
        if name.endswith('lin_edge.weight'):
            other = other[:, :9]
        assert torch.equal(other, weight)
    batch = Batch.from_data_list([graph()])
    torch.testing.assert_close(baseline.eval()(batch)['h_teacher'], variant.eval()(batch)['h_teacher'])


def test_edge_gru_disabled_empty_and_incompatible_inputs():
    plain = Batch.from_data_list([graph(CALLS, sequences=False)])
    baseline = Teacher(34, 9).eval()
    assert not any('edge_gru' in name for name in baseline.state_dict())
    torch.testing.assert_close(baseline(plain)['h_teacher'],
                               baseline(Batch.from_data_list([graph(CALLS)]))['h_teacher'])
    model = Teacher(34, 9, edge_gru_hidden=8)
    with pytest.raises(ValueError, match='edge-sequences'):
        model(plain)
    with pytest.raises(ValueError, match='gatv2'):
        Teacher(34, 9, graph_encoder='gdt', edge_gru_hidden=8)
    empty = Batch.from_data_list([graph()])
    loss, _, loc, count = loss_fn(model(empty), empty)
    assert torch.isfinite(loss) and loc == 0 and count == 0
    loss.backward()
