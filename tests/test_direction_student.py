from types import SimpleNamespace

import pytest
import torch

from scripts.compare_direction_student import controls, direction_checkpoint
from teacher.data import dump


@pytest.mark.parametrize('filename', ['best.pt', 'fixed.pt'])
def test_uses_selected_direction_checkpoint_and_checks_actual_weights(tmp_path, filename):
    folder = tmp_path / 'direction'
    (folder / 'results').mkdir(parents=True)
    path = tmp_path / 'training/direction' / filename
    path.parent.mkdir(parents=True)
    selection = dict(checkpoint=str(path), shared_training='direction', direction=True,
                     relative=False, stable=False, seed=42)
    dump(folder / 'selection.json', selection)
    model = dict(direction_aware=True)
    report = dict(source_windows='same', selection_policy='fixed', checkpoint_epoch=3,
                  threshold=.73, model_config=model)
    dump(folder / 'results/evaluation.json', report)
    state = dict(selection_policy='fixed', epoch=3, threshold=.73, model_config=model,
                 config=dict(seed=42, min_validation_f1=.995, ema_decay=0, cosine_lr=False, lambda_loc=1.))
    torch.save(state, path)
    assert direction_checkpoint(tmp_path, 'same') == path
    with pytest.raises(ValueError):
        direction_checkpoint(tmp_path, 'wrong')
    for key in ('lambda_rank', 'edge_conditioned', 'stable', 'relative'):
        dump(folder / 'selection.json', {**selection, key: True})
        with pytest.raises(ValueError):
            direction_checkpoint(tmp_path, 'same')
    dump(folder / 'selection.json', selection)
    torch.save(dict(state, selection_policy='relative'), path)
    with pytest.raises(ValueError):
        direction_checkpoint(tmp_path, 'same')


def test_re2ob_uses_rotated_student_controls_not_legacy_single_fold(tmp_path):
    args = SimpleNamespace(student_run=tmp_path / 'legacy', smoke=False)
    prepared = tmp_path / 'rotation/re2ob/fold-3'
    assert controls(args, prepared, 're2ob', 3) == (prepared / 'students', prepared / 'teacher/model/best.pt')
    args.student_run.mkdir()
    dump(args.student_run / 'settings.json', dict(teacher='clip-mlp-stats', smoke=False,
                                                 teacher_run=str(tmp_path / 'old')))
    assert controls(args, prepared, 'tt', 2) == (
        args.student_run / 'tt/fold-2', tmp_path / 'old/tt/fold-2/clip-mlp-stats/model/best.pt')
