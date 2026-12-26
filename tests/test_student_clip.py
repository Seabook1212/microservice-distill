from types import SimpleNamespace

import pytest
import torch

from scripts.compare_student_clip import KD, SUP, commands, paired_delta
from student.cli import load_student
from student.model import Student
from teacher.data import dump


@pytest.mark.parametrize('width,dim,params', [(7, 34, 50050), (8, 36, 50178)])
def test_student_clip_is_parameter_free_and_preserves_shared_inputs(tmp_path, width, dim, params):
    config = dict(node_dim=dim, context_localization=True, input_clip=20., kpi_width=width)
    model = Student(**config).eval()
    control = Student(dim, context_localization=True).eval()
    control.load_state_dict(model.state_dict())
    assert sum(p.numel() for p in model.parameters()) == params
    x = torch.randn(4, 10, dim)
    x[..., 0] = -10000
    x[..., width - 1] = 40000
    x[..., width] = 25
    saved = x.clone()
    expected = x.clone()
    expected[..., :width].clamp_(-20., 20.)
    torch.testing.assert_close(model.gru_input(x), expected)
    membership = torch.tensor([0, 0, 1, 1])
    output = model(x, membership)
    reference = control(expected, membership)
    for key in ('h_local_student', 'localization_logits', 'detection_logits'):
        torch.testing.assert_close(output[key], reference[key])
    hidden = None
    for step in x.unbind(1):
        local, hidden = model.step(step, hidden)
    torch.testing.assert_close(local, output['h_local_student'])
    torch.testing.assert_close(x, saved)
    path = tmp_path / 'model.pt'
    torch.save(dict(kind='student', model_config=config, model=model.state_dict()), path)
    restored, _ = load_student(path, 'cpu')
    torch.testing.assert_close(restored(x, membership)['localization_logits'], reference['localization_logits'])


@pytest.mark.parametrize('bound,width', [(float('nan'), 7), (float('inf'), 7), (-1, 7), (20, 0), (20, 18)])
def test_student_clip_rejects_invalid_options(bound, width):
    with pytest.raises(ValueError):
        Student(34, input_clip=bound, kpi_width=width)


def test_clip_runs_only_use_teacher_for_lcr_training(tmp_path):
    args = SimpleNamespace(device='cpu', batch_size=16, epochs=20, clip_bound=20)
    for name in (SUP, KD):
        train, test = commands(name, tmp_path / name, tmp_path, 'tt', tmp_path / 'best.pt', args)
        assert train[train.index('--input-clip') + 1] == 20
        assert ('--teacher-checkpoint' in train) == ('--cache' in train) == (name == KD)
        assert not {'--cache', '--teacher-checkpoint', '--input-clip'}.intersection(test)
        assert train[train.index('--nodes') + 1] == test[test.index('--nodes') + 1]


def test_clip_deltas_distinguish_historical_control_and_paired_kd(tmp_path):
    args = SimpleNamespace(epochs=2, batch_size=16, device='cpu')
    old = tmp_path / 'students/supervised'
    for folder, score in ((old, .5), (tmp_path / 'supervised', .7), (tmp_path / 'lcr', .8)):
        (folder / 'results').mkdir(parents=True)
        stats = dict.fromkeys(('f1', 'top1', 'gated_top1', 'gated_top3', 'gated_top5', 'gated_mrr'), score)
        dump(folder / 'results/evaluation.json', dict(**stats, source_manifest_sha256='same',
             parameters=50050, context_localization=True, device='cpu', batch_size=16))
    (old / 'model').mkdir()
    dump(old / 'model/training_audit.json', dict(teacher_used=False))
    dump(old / 'model/history.json', [{}, {}])
    delta = paired_delta(tmp_path, tmp_path, 'sn', 1, args)
    assert delta['clip_gated_top1_delta_pp'] == pytest.approx(20)
    assert delta['lcr_gated_top1_delta_pp'] == pytest.approx(10)
    assert delta['lcr_gated_mrr_delta'] == pytest.approx(.1)
    args.epochs = 1
    assert paired_delta(tmp_path, tmp_path, 'sn', 1, args)['clip_gated_top1_delta_pp'] is None
