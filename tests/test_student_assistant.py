from types import SimpleNamespace

import pytest
import torch
from torch_geometric.data import Batch, Data

from scripts import compare_student_clip as clip
from student.cli import assistant_targets, load_assistant, parameter_digest
from student.distill import objective
from student.model import Student


def checkpoint(tmp_path):
    cfg = dict(node_dim=34, hidden=64, output_dim=64, context_localization=True)
    state = dict(kind='student', model_config=cfg, model=Student(**cfg).state_dict(),
                 config=dict(lambda_logits=1, lambda_context=1, lambda_rel=1),
                 metadata={'fold': 1}, manifest_sha256='train-1', teacher_checkpoint='teacher/best.pt')
    path = tmp_path / 'best.pt'
    torch.save(state, path)
    nodes = SimpleNamespace(meta=state['metadata'], export_meta={'source_manifest_sha256': 'train-1'})
    return path, nodes, state


def test_assistant_produces_lcr_targets_and_stays_frozen(tmp_path):
    torch.manual_seed(42)
    path, nodes, _ = checkpoint(tmp_path)
    teacher, _ = load_assistant(path, nodes, 'cpu')
    assert not teacher.training and not any(p.requires_grad for p in teacher.parameters())
    digest = parameter_digest(teacher)
    graphs = [Data(x=torch.randn(3, 10, 34), num_nodes=3, candidate=torch.tensor([True, True, False]),
                   valid_node=torch.tensor([True, True, False]), service_id=torch.arange(3),
                   original_edge_index=torch.tensor([[0, 1], [1, 2]]), y=torch.tensor([1.]),
                   target=torch.tensor([0]), window_id=str(i)) for i in range(2)]
    batch = Batch.from_data_list(graphs)
    target = assistant_targets(teacher, batch)
    raw = teacher(batch.x, batch.batch, batch.valid_node)
    torch.testing.assert_close(target['h_teacher'], raw['h_student'])
    torch.testing.assert_close(target['localization_logits'], raw['localization_logits'])
    assert target['window_ids'] == batch.window_id and target['h_teacher'].shape == (6, 64)
    student = Student(34, 16, 16, context_localization=True)
    adapter = torch.nn.Linear(16, 64)
    optimizer = torch.optim.AdamW([*student.parameters(), *adapter.parameters()])
    before = parameter_digest(student)
    out = student(batch.x, batch.batch, batch.valid_node)
    weights = dict(lambda_loc=1., lambda_repr=0., lambda_context=1., lambda_logits=1., lambda_rel=1.)
    loss, terms, counts = objective(out, batch, weights, target, context_projection=adapter)
    for key in ('logits', 'context', 'relation'):
        assert counts[key] == 2 and torch.isfinite(terms[key])
    loss.backward()
    optimizer.step()
    assert parameter_digest(student) != before and adapter.weight.grad.norm() > 0
    assert parameter_digest(teacher) == digest and all(p.grad is None for p in teacher.parameters())


@pytest.mark.parametrize('change', ['fold', 'manifest', 'supervised', 'cascade', 'wrong_width', 'no_context'])
def test_rejects_incompatible_assistant(tmp_path, change):
    path, nodes, state = checkpoint(tmp_path)
    if change == 'fold':
        nodes.meta = {'fold': 2}
    elif change == 'manifest':
        nodes.export_meta['source_manifest_sha256'] = 'other'
    elif change == 'supervised':
        state['teacher_checkpoint'] = None
    elif change == 'cascade':
        state['assistant_checkpoint'] = 'other.pt'
    elif change == 'wrong_width':
        state['model_config'].update(hidden=16, output_dim=16)
        state['model'] = Student(**state['model_config']).state_dict()
    else:
        state['config']['lambda_context'] = 0
    torch.save(state, path)
    with pytest.raises(ValueError):
        load_assistant(path, nodes, 'cpu')


def test_assistant_training_uses_only_one_teacher_and_neither_for_inference(tmp_path):
    args = SimpleNamespace(device='cpu', batch_size=16, epochs=20, clip_bound=20)
    train, test = clip.commands(clip.KD, tmp_path / 'new', tmp_path, 'tt', tmp_path / 'best.pt',
                                args, assistant=True)
    assert '--teacher-checkpoint' not in train and '--cache' in train
    assert train[train.index('--assistant-checkpoint') + 1] == tmp_path / 'best.pt'
    assert not {'--cache', '--teacher-checkpoint', '--assistant-checkpoint'}.intersection(test)
