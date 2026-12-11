import json

import pytest
import torch
from torch_geometric.data import Batch, Data

from teacher.data import FEATURES
from tvdiag.cli import decoded, scores
from tvdiag.data import IncidentCache, IncidentWindows
from tvdiag.model import DiagnosisLoss, TVDiag, drop_non_root, task_contrast


def make_graph(services, root, fault_type):
    ids = torch.tensor(services)
    x = torch.randn(len(ids), 2, 6)
    edges = torch.empty((2, 0), dtype=torch.long)
    return Data(x=x, edge_index=edges, service_id=ids, candidate=torch.ones_like(ids, dtype=torch.bool),
                root=ids == root, root_label=torch.tensor([root]), type_label=torch.tensor([fault_type]),
                window_id=str(root), num_nodes=len(ids))


def test_augmented_batches_preserve_culprits_and_window_isolation():
    torch.manual_seed(3)
    a = make_graph([4, 2, 0], 2, 0)
    b = make_graph([4, 0], 0, 1)
    c = make_graph([0, 2], 2, 0)
    augmented = drop_non_root(a, 0.5)
    assert a.num_nodes == 3 and augmented.num_nodes == 2
    assert augmented.service_id[augmented.root].tolist() == [2]
    assert augmented.edge_index.shape[1] == 2

    model = TVDiag(dict(metric=[0, 3], trace=[1, 4], log=[2, 5]), steps=2, classes=2,
                   embedding=8, hidden=8, graph_out=4)
    batch = Batch.from_data_list([a, b, c, augmented])
    assert torch.equal(batch.batch[batch.edge_index[0]], batch.batch[batch.edge_index[1]])
    model.eval()
    output = model(batch)
    single = model(Batch.from_data_list([a]))
    torch.testing.assert_close(output[0][:3], single[0])
    torch.testing.assert_close(output[1][:1], single[1])

    model.train()
    objective = DiagnosisLoss()
    optimizer = torch.optim.Adam([*model.parameters(), *objective.parameters()])
    before = model.locator[-1].weight.detach().clone()
    loss, terms = objective(model(batch), batch)
    assert torch.isfinite(loss)
    assert terms['root_labels'] == terms['type_labels'] == 4
    assert terms['task_contrast'] > 0 and terms['cross_modal'] > 0
    loss.backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters())
    optimizer.step()
    assert not torch.equal(before, model.locator[-1].weight)


def test_missing_root_and_empty_contrast_are_finite():
    model = TVDiag(dict(metric=[0, 3], trace=[1, 4], log=[2, 5]), steps=2, classes=2)
    batch = Batch.from_data_list([make_graph([1, 0], -1, 1)])
    loss, terms = DiagnosisLoss()(model(batch), batch)
    assert torch.isfinite(loss)
    assert terms['rcl'] == terms['root_labels'] == terms['task_contrast'] == 0
    assert terms['fti'] > 0
    loss.backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    embeddings = torch.randn(2, 3, requires_grad=True)
    for ids in ([1, 2], [1, 1], [-1, -1]):
        contrast = task_contrast(embeddings, torch.tensor(ids), 0.3)
        assert contrast == 0
        contrast.backward()
        assert torch.isfinite(embeddings.grad).all()


@pytest.mark.parametrize('app,service,instance', [
    ('TT', 'ts-food-service', 'dockercomposemanifests_ts-food-service_1'),
    ('SN', 'text-service', 'socialnetwork-text-service-1'),
])
def test_cache_selects_incidents_and_preserves_service_names(tmp_path, app, service, instance):
    inputs = tmp_path / 'inputs'
    inputs.mkdir()
    raw = tmp_path / 'raw' / 'data'
    raw.mkdir(parents=True)
    run = f'{app}.first'
    record = raw / f'{app}.fault-first.json'
    record.write_text(json.dumps(dict(faults=[
        dict(name=instance, fault='cpu_load', start=0, duration=2),
        dict(name='unmapped', fault='network_loss', start=3, duration=2),
    ])))
    rows = [dict(file='train.pt', run=run, split='train', start=0, end=2, y=1, target=1, event_ids=[f'{run}:0']),
            dict(file='test.pt', run=run, split='test', start=3, end=5, y=1, target=-1, event_ids=[f'{run}:1']),
            dict(file='normal.pt', run=run, split='test', start=5, end=7, y=0, target=-1, event_ids=[])]
    width = len(FEATURES)
    metadata = dict(config=dict(app=app, window_seconds=2, slice_seconds=1, data_root=str(raw.parent)),
                    services=['other', service], features=FEATURES, mean=[0] * width, std=[1] * width)
    (inputs / 'metadata.json').write_text(json.dumps(metadata))
    (inputs / 'manifest.json').write_text(json.dumps(rows))
    graph = Data(x=torch.ones(2, 2, 2 * width), edge_index=torch.empty(2, 0, dtype=torch.long),
                 candidate=torch.tensor([True, False]), service_id=torch.tensor([1, 0]), num_nodes=2)
    torch.save(graph, inputs / 'train.pt')
    torch.save(graph, inputs / 'test.pt')

    cache = IncidentCache(inputs)
    assert cache.classes == ['cpu_load']
    assert len(IncidentWindows(cache, 'test')) == 1
    assert cache.audit()['splits']['test']['excluded_windows'] == 1
    assert IncidentWindows(cache, 'test')[0].type_label.item() == -1
    train = IncidentWindows(cache, 'train')[0]
    assert train.root.tolist() == [True, False]
    assert train.edge_index.tolist() == [[0, 1], [0, 1]]
    record.unlink()
    inference = IncidentCache(inputs, with_labels=False).graph('train.pt')
    assert 'root' not in inference and 'type_label' not in inference
    batch = Batch.from_data_list([inference])
    ranking = next(decoded((torch.tensor([1., 99.]), torch.tensor([[2.]]), {}),
                           batch, cache.services, cache.classes, 5))
    assert ranking['ranking'] == [1]
    assert ranking['top_k'][0]['service'] == service
    assert ranking['predicted_type'] == 'cpu_load'


def test_evaluation_counts_unseen_roots_and_types_separately():
    rows = [dict(event_id='a', rank=1, actual_root='seen', actual_type='cpu', predicted_type='cpu'),
            dict(event_id='b', rank=2, actual_root='unseen', actual_type='loss', predicted_type='cpu'),
            dict(event_id='b', rank=None, actual_root=None, actual_type='loss', predicted_type='cpu')]
    report = scores(rows, ['cpu'], ['seen'])
    assert report['independent_events'] == 2
    assert report['localization']['denominator'] == 2
    assert report['localization']['mrr'] == 0.75
    assert report['unseen_root']['top1'] == 0
    assert report['failure_type']['denominator'] == 3
    assert report['failure_type']['unseen_type_windows'] == 2
    assert report['failure_type']['accuracy'] == pytest.approx(1 / 3)
