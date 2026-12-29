import json
from argparse import Namespace
from types import SimpleNamespace

import pytest
import torch
from torch_geometric.data import Batch, Data

from scripts.compare_teacher import effects
from scripts.compare_teacher_ablation import FACTORS, MODELS, configuration, verify_checkpoint
from teacher import cli
from teacher.model import Teacher
from teacher.training import ModelEMA, lr_factor, relative_epoch


def test_relative_selection_uses_final_peak_and_handles_no_mapped_roots():
    history = [dict(validation=dict(f1=f1, gated_mrr=mrr)) for f1, mrr in
               [(.930, .99), (.933, .96), (.937, .91), (.937, .90)]]
    assert relative_epoch(history, .005) == 1
    assert relative_epoch(history, 0.) == 2
    for entry in history:
        entry['validation']['gated_mrr'] = None
    assert relative_epoch(history, .005) == 2
    with pytest.raises(ValueError):
        relative_epoch(history, -.001)


def test_warmup_and_ema():
    schedule = [lr_factor(i, 10, 3) for i in range(10)]
    assert schedule[:4] == pytest.approx([1/3, 2/3, 1., 1.])
    assert schedule[3:] == sorted(schedule[3:], reverse=True)
    assert schedule[-1] == pytest.approx(.1)
    model = torch.nn.Linear(1, 1, bias=False)
    ema = ModelEMA(model, .5)
    for value in (2., 4., 7.):
        with torch.no_grad():
            model.weight.fill_(value)
        ema.update(model)
    assert ema.model.weight.item() == pytest.approx(5.)
    assert model.weight.item() == 7. and not ema.model.weight.requires_grad


def graph(width):
    edges = torch.tensor([[0, 1, 1, 2], [1, 0, 2, 1]])
    attrs = torch.zeros(4, width)
    attrs[:, 8] = torch.tensor([1., -1., 1., -1.])
    if width == 10:
        attrs[2:, 9] = 1.
    return Data(x=torch.randn(3, 3, 6), edge_index=edges, edge_attr=attrs, service_id=torch.arange(3),
                original_edge_index=edges[:, ::2], window_id='case', y=torch.ones(1),
                target=torch.tensor([1]), candidate=torch.ones(3, dtype=torch.bool))


@pytest.mark.parametrize('width', [9, 10])
def test_direction_streams_route_calls_and_tt_static_edges(width):
    batch = Batch.from_data_list([graph(width)])
    torch.manual_seed(42)
    model = Teacher(6, width, hidden=8, heads=2, direction_aware=True, dropout=0.)
    assert model.gats[0].lin_l.weight.data_ptr() != model.reverse_gats[0].lin_l.weight.data_ptr()
    messages = []
    for gat in (model.gats[0], model.reverse_gats[0]):
        gat.register_forward_pre_hook(lambda _, inputs: messages.append(inputs[1]))
    output = model(batch)
    assert torch.equal(messages[0], batch.original_edge_index)
    assert torch.equal(messages[1], batch.original_edge_index.flip(0))
    assert output['h_teacher'].shape == (3, 8)
    output['localization_logits'].sum().backward()
    for stream in (model.gats, model.reverse_gats):
        assert stream[0].lin_l.weight.grad.abs().sum() > 0
    batch.edge_attr = batch.edge_attr[:0]
    batch.edge_index = batch.edge_index[:, :0]
    assert model(batch)['h_teacher'].isfinite().all()


def test_comparison_matches_each_factor_and_keeps_current_teacher():
    args = Namespace(epochs=20, seed=42, batch_size=16, tolerance=.005, lambda_loc=2., ema_decay=.99)
    cfg = configuration('tt', False, False, args)
    assert cfg['static_topology'] and not cfg['cosine_lr'] and cfg['lambda_loc'] == 1.
    assert cfg['model']['input_clip'] == 20 and cfg['model']['statistical_shortcut'] and cfg['model']['node_mlp']
    stable = configuration('re2ob', True, True, args)
    assert not stable['static_topology'] and stable['cosine_lr'] and stable['lambda_loc'] == 2.
    assert stable['model']['direction_aware'] and stable['ema_decay'] == .99
    rows = [dict(app='tt', fold=1, model=m, validation_f1=.95, validation_gated_top1=.9, f1=.9,
                 top1=.9, gated_top1=.7 + (.05 if 'direction' in m else 0.), gated_top5=.99,
                 gated_mrr=.9, forward_seconds=1.) for m in MODELS]
    pairs, averages = effects(rows, FACTORS)
    assert len(rows) == 8 and len(pairs) == 12
    assert {r['factor']: r['gated_top1_pp'] for r in averages} == pytest.approx(
        {'direction': 5., 'relative': 0., 'stable': 0.})


def test_paired_training_restores_exact_ema_and_threshold(tmp_path, monkeypatch):
    meta = dict(config=dict(bidirectional=True))
    sample = graph(9)

    class Cache(list):
        def __init__(self, path, split, static):
            super().__init__([sample])
            self.meta = meta
            self.normalizer = SimpleNamespace(mode='fixture')
            assert split in ('train', 'val')

    stored = []
    def predict(model, *_):
        stored.append({k: v.clone() for k, v in model.state_dict().items()})
        return len(stored), 0.

    monkeypatch.setattr(cli, 'WindowDataset', Cache)
    monkeypatch.setattr(cli, 'predict', predict)
    monkeypatch.setattr(cli, 'threshold_from', lambda i: i / 10)
    monkeypatch.setattr(cli, 'metrics', lambda i, threshold: dict(
        f1=[.930, .933, .937][i-1], gated_mrr=[.99, .96, .91][i-1], threshold=threshold))
    args = Namespace(epochs=3, output=tmp_path, cache='unused')
    cfg = dict(model=dict(direction_aware=True, hidden=8), epochs=3, relative_f1_tolerance=.005,
               min_validation_f1=.995, cosine_lr=True, warmup_epochs=1, ema_decay=.99, lambda_loc=2.)
    cli.train(args, cfg, torch.device('cpu'))
    history = json.loads((tmp_path / 'history.json').read_text())
    for name, epoch in [('fixed.pt', 2), ('best.pt', 1)]:
        path = tmp_path / name
        selected, _ = verify_checkpoint(path, cfg, meta, history, name == 'best.pt')
        assert selected == epoch
        state = torch.load(path, map_location='cpu', weights_only=False)
        assert state['threshold'] == (epoch+1) / 10
        restored = Teacher(**state['model_config'])
        restored.load_state_dict(state['model'])
        for k, v in restored.state_dict().items():
            torch.testing.assert_close(v, stored[epoch][k])


def test_validation_scores_give_equal_weight_to_three_and_five_folds(tmp_path):
    from scripts.fusion_report import validation_scores

    folds = {'tt': range(1, 6), 're2ob': range(1, 4)}
    runs = {app: tmp_path / app for app in folds}
    for app, indices in folds.items():
        for i in indices:
            folder = runs[app] / f'fold-{i}' / 'model'
            folder.mkdir(parents=True)
            (folder / 'selection.json').write_text(json.dumps(dict(
                validation_gated_top1=.7 if app == 'tt' else .9, validation_gated_mrr=.9,
                validation_f1=.98)))
    score, = validation_scores(runs, folds, ['model'])
    assert score['macro_validation_gated_top1'] == pytest.approx(.8)
