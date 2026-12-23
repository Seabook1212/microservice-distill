import pytest
import torch
from torch_geometric.data import Batch, Data

from teacher.graph_encoders import dense_nodes, shortest_hops
from teacher.model import LOCALIZATION_MODES, Teacher, loss_fn
from teacher.temporal import MambaSL, TemporalTransformer


def window(n, pairs, size=9, label=1, target=0):
    edge_index = torch.tensor(pairs, dtype=torch.long).reshape(-1, 2).T.contiguous()
    attr = torch.zeros(edge_index.size(1), size)
    attr[:, 0] = 2
    attr[:, 8] = 1
    return Data(
        x=torch.randn(n, 4, 34), edge_index=edge_index, edge_attr=attr,
        original_edge_index=edge_index.clone(), num_nodes=n,
        service_id=torch.arange(n), candidate=torch.ones(n, dtype=torch.bool),
        y=torch.tensor([label], dtype=torch.float), target=torch.tensor([target]), window_id=str(n),
    )


@pytest.mark.parametrize("temporal,graph", [
    ("gru", "gatv2"), ("mambasl", "gatv2"), ("transformer", "gatv2"),
    ("gru", "gdt"), ("gru", "dune"), ("gru", "dsnn"),
])
def test_encoders_preserve_node_order_and_isolate_windows(temporal, graph):
    torch.manual_seed(42)
    first = window(3, [(0, 1)])
    second = window(2, [], label=0, target=-1)
    mixed = Batch.from_data_list([first, second])
    model = Teacher(34, 9, hidden=16, dropout=0, context_localization=True,
                    temporal_encoder=temporal, graph_encoder=graph).eval()
    with torch.no_grad():
        output = model(mixed)
        for i, sample in enumerate((first, second)):
            single = model(Batch.from_data_list([sample]))
            rows = mixed.batch == i
            for name in ("h_local", "h_teacher", "localization_logits"):
                torch.testing.assert_close(output[name][rows], single[name])
            torch.testing.assert_close(output["detection_logits"][i:i + 1], single["detection_logits"])

    assert output["h_local"].shape == (5, 16)
    assert output["h_teacher"].shape == (5, 16)
    assert torch.equal(output["service_id"], mixed.service_id)
    assert torch.equal(output["node_to_window"], mixed.batch)
    assert output["window_ids"] == ["3", "2"]
    assert torch.equal(output["original_edge_index"], mixed.original_edge_index)
    model.train()
    opt = torch.optim.AdamW(model.parameters())
    before = model.detection[0].weight.detach().clone()
    loss, _, _, count = loss_fn(model(mixed), mixed)
    assert count == 1 and torch.isfinite(loss)
    loss.backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    opt.step()
    assert not torch.equal(before, model.detection[0].weight)
    empty = Batch.from_data_list([second])
    loss, _, localization, count = loss_fn(model(empty), empty)
    assert count == 0 and localization == 0 and torch.isfinite(loss)


@pytest.mark.parametrize("graph", ["gdt", "dune", "dsnn"])
def test_graphs_use_trace_attributes_and_call_orientation(graph):
    torch.manual_seed(31)
    first = window(4, [(0, 1), (1, 2)], size=10)
    first.edge_attr[1, 9] = 1  # Static-edge type remains part of the feature vector.
    model = Teacher(34, 10, hidden=16, graph_encoder=graph, dropout=0).eval()
    with torch.no_grad():
        base = model(Batch.from_data_list([first]))
        changed = first.clone()
        changed.edge_attr[0, 0] += 3
        different = model(Batch.from_data_list([changed]))
        assert not torch.allclose(base["h_teacher"], different["h_teacher"])
        reversed_call = first.clone()
        reversed_call.edge_index = first.edge_index.flip(0)
        reversed_call.original_edge_index = reversed_call.edge_index.clone()
        assert not torch.allclose(
            base["h_teacher"], model(Batch.from_data_list([reversed_call]))["h_teacher"]
        )
        if graph in ("dune", "dsnn"):
            with_reverse = first.clone()
            reverse = first.edge_attr.clone()
            reverse[:, 8] = -1
            with_reverse.edge_index = torch.cat((first.edge_index, first.edge_index.flip(0)), dim=1)
            with_reverse.edge_attr = torch.cat((first.edge_attr, reverse))
            torch.testing.assert_close(
                base["h_teacher"], model(Batch.from_data_list([with_reverse]))["h_teacher"]
            )
            torch.testing.assert_close(base["h_teacher"][3], base["h_local"][3])


def test_gdt_bias_uses_callee_query_and_caller_key():
    sample = window(3, [(0, 1), (1, 0)])
    sample.edge_attr[1, 8] = -1
    batch = Batch.from_data_list([sample])
    model = Teacher(34, 9, hidden=8, heads=2, graph_encoder="gdt")
    graph = model.graph
    with torch.no_grad():
        for projection in (graph.edge_bias, graph.reverse_bias):
            projection.weight.zero_()
            projection.bias.zero_()
            projection.weight[:, 8] = 1
    nodes, valid, pos = dense_nodes(torch.ones(3, 8), batch)
    bias = graph.biases(nodes, valid, pos, batch)
    assert (bias[0, :, 1, 0] == 1).all()
    assert (bias[0, :, 0, 1] == -1).all()
    assert (bias[0, :, 1, 2] == 0).all()
    adjacency = torch.tensor([[[0, 0, 0], [1, 0, 0], [0, 1, 0]]], dtype=torch.bool)
    assert shortest_hops(adjacency, 2).tolist() == [[[0, 3, 3], [1, 0, 3], [2, 1, 0]]]


def test_dune_propagation_is_unitary():
    model = Teacher(34, 9, hidden=8, graph_encoder="dune")
    block = model.graph.blocks[0]
    nodes = torch.zeros(1, 4, 4, dtype=torch.complex64)
    attr = window(4, [(0, 1), (1, 2)]).edge_attr
    operator = block.operator(nodes, torch.tensor([4, 9]), attr)
    torch.testing.assert_close(operator.mH @ operator, torch.eye(4, dtype=operator.dtype)[None],
                               atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("encoder", [TemporalTransformer(8, dropout=0), MambaSL(8, 8, dropout=0)])
def test_temporal_padding_values_do_not_affect_readout(encoder):
    encoder.eval()
    x = torch.randn(3, 5, 8)
    valid = torch.tensor([[True, True, True, False, False],
                          [True, False, True, False, True],
                          [False, False, False, False, False]])
    expected = encoder(x, valid)
    x[~valid] = float("nan")
    torch.testing.assert_close(encoder(x, valid), expected)
    assert torch.isfinite(expected).all()
    assert (expected[2] == 0).all()
    torch.testing.assert_close(expected[0], encoder(x[:1, :3])[0])


@pytest.mark.parametrize('mode', LOCALIZATION_MODES)
@pytest.mark.parametrize('context', [False, True])
def test_localization_readout_and_gradients(mode, context, tmp_path):
    torch.manual_seed(8)
    samples = [window(3, [(0, 1), (2, 1), (1, 0)]), window(2, [], 9, 0, -1)]
    batch = Batch.from_data_list(samples)
    config = dict(node_dim=34, edge_dim=9, hidden=16, context_localization=context)
    torch.manual_seed(42)
    baseline = Teacher(**config).eval()
    ref = baseline(batch)
    rng = torch.get_rng_state()
    torch.manual_seed(42)
    model = Teacher(**config, localization_mode=mode).eval()
    if mode == 'graph':
        model.load_state_dict(baseline.state_dict(), strict=True)
    out = model(batch)
    assert torch.equal(rng, torch.get_rng_state())
    for key in ('h_local', 'h_teacher', 'detection_logits'):
        torch.testing.assert_close(out[key], ref[key])
    local, graph = out['h_local'], out['h_teacher']
    if mode == 'graph':
        torch.testing.assert_close(out['localization_logits'], ref['localization_logits'])
        expected = graph
    elif mode == 'local':
        expected = local
        changed = batch.clone()
        changed.edge_index, changed.edge_attr = batch.edge_index[:, :0], batch.edge_attr[:0]
        changed_out = model(changed)
        assert not torch.allclose(changed_out['h_teacher'], graph)
        torch.testing.assert_close(changed_out['localization_logits'], out['localization_logits'])
    elif mode == 'concat':
        expected = torch.cat([local, graph], dim=1)
    else:
        gate, other = out['local_gate'], out['graph_gate']
        for g in (gate, other):
            assert g.shape == (5, 16) and ((g > 0) & (g < 1)).all()
        if mode in ('gated', 'complementary'):
            torch.testing.assert_close(other, 1 - gate)
        else:
            assert not torch.allclose(other, 1 - gate)
            assert not torch.allclose(other, gate)
        if mode == 'gated':
            expected = gate * local + (1 - gate) * graph
        elif mode == 'residual':
            expected = torch.cat([(1 + gate) * local, (1 + other) * graph], dim=1)
        else:
            expected = torch.cat([gate * local, other * graph], dim=1)
    torch.testing.assert_close(out['h_localization'], expected)
    for i, sample in enumerate(samples):
        selected = batch.batch == i
        features = expected[selected]
        if context:
            pooled = torch.cat([features.mean(0), features.amax(0)])
            features = torch.cat([features, pooled.expand(len(features), -1)], dim=1)
        logits = model.localization(features).flatten()
        torch.testing.assert_close(out['localization_logits'][selected], logits)
        single = model(Batch.from_data_list([sample]))
        torch.testing.assert_close(single['localization_logits'], logits)

    total, _, loc, count = loss_fn(out, batch)
    assert count == 1 and torch.isfinite(total)
    loc.backward(retain_graph=True)
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.gats.parameters()) == (mode != 'local')
    if mode in ('gated', 'complementary', 'independent', 'residual'):
        assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in model.local_gate.parameters())
    if mode in ('independent', 'residual'):
        assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in model.graph_gate.parameters())
    model.zero_grad()
    total.backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.gats.parameters())
    torch.optim.AdamW(model.parameters()).step()
    path = tmp_path / 'model.pt'
    torch.save(model.state_dict(), path)
    restored = Teacher(**config, localization_mode=mode).eval()
    restored.load_state_dict(torch.load(path, weights_only=True))
    torch.testing.assert_close(restored(batch)['localization_logits'], model(batch)['localization_logits'])


def test_fusion_controls_share_initial_parameters():
    models = {}
    for mode in ('concat', 'complementary', 'independent', 'residual'):
        torch.manual_seed(42)
        models[mode] = Teacher(34, 9, context_localization=True, localization_mode=mode)
    reference = models['independent'].state_dict()
    assert models['residual'].state_dict().keys() == reference.keys()
    for model in models.values():
        for key, value in model.state_dict().items():
            torch.testing.assert_close(value, reference[key])


def test_reject_unknown_localization_mode():
    with pytest.raises(ValueError, match='localization mode'):
        Teacher(34, 9, localization_mode='unknown')
