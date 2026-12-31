from argparse import Namespace

import pytest
import torch
from torch_geometric.data import Batch, Data

from scripts.compare_teacher_ablation import ABF, abf_effects, training_plans
from teacher.model import Teacher, localization_loss, loss_fn, window_context


def batch():
    windows = []
    for size, y, target in [(4, 1, 1), (3, 1, -1), (2, 0, -1)]:
        x = torch.randn(size, 4, 6)
        x[:, :, 3:] = 1.
        x[0, 1:, 3] = 0.
        edges = torch.tensor([[0, 1], [1, 0]])
        attrs = torch.zeros(2, 9)
        attrs[:, 8] = torch.tensor([1., -1.])
        windows.append(Data(x=x, edge_index=edges, edge_attr=attrs, original_edge_index=edges[:, :1],
                            service_id=torch.arange(size), candidate=torch.arange(size) != 0,
                            window_id=str(size), y=torch.tensor([float(y)]), target=torch.tensor([target])))
    return Batch.from_data_list(windows)


def build(active=''):
    torch.manual_seed(42)
    return Teacher(6, 9, hidden=16, heads=2, node_mlp=True, statistical_shortcut=True,
                   localization_mode='concat', context_localization=True, kpi_width=2, direction_aware=True,
                   **{key: flag in active for flag, key in ABF.items()}).eval()


@pytest.mark.parametrize('active', ['A', 'B', 'AB', 'ABF'])
def test_detection_reuses_local_and_stats_pooling_without_changing_initial_scores(active):
    data = batch()
    baseline = build()
    rng = torch.get_rng_state()
    model = build(active)
    assert torch.equal(rng, torch.get_rng_state())
    captured = []
    model.detection.register_forward_pre_hook(lambda _, inputs: captured.append(inputs[0]))
    out = model(data)
    local, graph, stats = out['h_localization'].split([16, 16, 16], dim=-1)
    streams = [graph] + ([local] if 'A' in active else []) + ([stats] if 'B' in active else [])
    expected = torch.cat([window_context(h, data.batch) for h in streams], dim=-1)
    torch.testing.assert_close(captured[0], expected)
    ref = baseline(data)
    torch.testing.assert_close(out['detection_logits'], ref['detection_logits'])
    if 'F' not in active:
        torch.testing.assert_close(out['localization_logits'], ref['localization_logits'])
    out['detection_logits'].sum().backward()
    assert model.detection[0].weight.grad[:, 32:].abs().sum() > 0


def test_graph_correction_starts_local_and_both_paths_train():
    data = batch()
    model = build('F')
    original = model(data)
    torch.testing.assert_close(original['local_logits'], original['localization_logits'])
    assert torch.all(original['graph_gate'] == .5)
    aux, count = localization_loss(original['local_logits'], data)
    main, _, loc, n = loss_fn(original, data)
    assert count == n == 1
    torch.testing.assert_close(aux, loc)
    torch.testing.assert_close(aux, -original['local_logits'][1:4].log_softmax(0)[0])
    (main + .3 * aux).backward()
    for head in [model.local_head, model.localization]:
        assert head[-1].weight.grad.abs().sum() > 0
    with torch.no_grad():
        model.localization[-1].weight.normal_()
    model.zero_grad()
    out = model(data)
    expected = out['local_logits'] + out['correction_logits'] * out['graph_gate'].flatten()
    torch.testing.assert_close(out['localization_logits'], expected)
    loss = localization_loss(out['localization_logits'], data)[0]
    loss.backward()
    for layer in (model.correction_gate, model.direction_fusion):
        assert layer.weight.grad.abs().sum() > 0
    data.edge_index = data.edge_index[:, :0]
    data.edge_attr = data.edge_attr[:0]
    data.original_edge_index = data.original_edge_index[:, :0]
    torch.testing.assert_close(model(data)['local_logits'], original['local_logits'])
    data.target.fill_(-1)
    empty, count = localization_loss(model(data)['local_logits'], data)
    assert count == 0 and empty.item() == 0.
    empty.backward()


@pytest.mark.parametrize('flag', ABF.values())
def test_missing_branch_rejected(flag):
    with pytest.raises(ValueError):
        Teacher(6, 9, **{flag: True})


def test_six_abf_variants_and_paired_deltas():
    args = Namespace(study='abf', epochs=20, seed=42, batch_size=16, tolerance=.005,
                     lambda_local=.3, lambda_loc=2., ema_decay=.99)
    rows = []
    for cfg, policies in training_plans('re2ob', args):
        name = policies[False]
        active = name.partition('-')[2]
        assert cfg['model']['direction_aware'] and not cfg['model']['edge_conditioned']
        assert not cfg['lambda_rank'] and cfg['lambda_loc'] == 1. and not cfg['static_topology']
        assert 'relative_f1_tolerance' not in cfg and not cfg['ema_decay']
        assert cfg['lambda_local'] == (.3 if 'F' in active else 0.)
        assert all(cfg['model'][key] == (flag in active) for flag, key in ABF.items())
        for fold in (1, 2):
            rows.append(dict(app='re2ob', fold=fold, model=name, validation_f1=.8, validation_gated_top1=.7,
                             validation_gated_mrr=.75, precision=.9, recall=.7, f1=.8, top1=.9,
                             gated_top1=.6 + .01 * len(active), gated_top3=.7, gated_top5=.8,
                             gated_mrr=.7 + .02 * len(active), forward_seconds=1.))
    pairs, averages = abf_effects(rows)
    assert len(rows) == 12 and len(pairs) == 18 and len(averages) == 9
    contrasts = {(r['off'], r['on']): r for r in averages}
    assert contrasts['direction', 'direction-ABF']['gated_top1_pp'] == pytest.approx(3.)
    assert contrasts['direction-AB', 'direction-ABF']['gated_mrr_delta'] == pytest.approx(.02)
    with pytest.raises(ValueError):
        abf_effects(rows[:-1])
