import csv
import sys
from types import SimpleNamespace

import pytest

from scripts import compare_cases as cases


def option(command, flag):
    return command[command.index(flag) + 1]


@pytest.mark.parametrize('app', cases.APPS)
def test_case_commands_use_d0_and_one_shared_student_input(tmp_path, app):
    args = SimpleNamespace(device='cpu', batch_size=16, epochs=20, modify_lr=.001)
    prepared = tmp_path / 'inputs'
    cache, modalities, graphs = cases.case_inputs(prepared, app)
    commands = {m: cases.commands(m, app, tmp_path, prepared, args) for m in cases.MODELS}
    teacher, _ = commands['teacher']
    assert option(teacher, '--temporal-encoder') == 'gru'
    assert option(teacher, '--graph-encoder') == 'gatv2'
    assert option(teacher, '--localization-mode') == 'concat'
    assert option(teacher, '--edge-gru-hidden') == 0
    assert ('--static-topology' in teacher) == (app == 'tt')
    for model, (train, test) in commands.items():
        assert option(test, '--checkpoint') == option(train, '--output') / 'best.pt'
        assert ('--teacher-checkpoint' in train) == (model in (cases.LCR, cases.TOPOLOGY))
        if model.startswith('student-'):
            assert option(train, '--cache') == cache
            assert option(train, '--nodes') == option(test, '--nodes') == tmp_path / 'students/nodes'
            assert '--teacher-checkpoint' not in test and '--cache' not in test
        else:
            expected = modalities if model in ('eadro', 'modify', 'oredge') else cache
            assert option(train, '--cache') == option(test, '--cache') == expected
            if model in ('art', 'star'):
                assert option(train, '--graphs') == option(test, '--graphs') == graphs
    kd = commands['student-distilled'][0]
    assert option(kd, '--teacher-checkpoint') == option(teacher, '--output') / 'best.pt'
    assert option(kd, '--config') == 'configs/student_lcr.json'
    weighted = commands[cases.TOPOLOGY][0]
    assert option(weighted, '--influence') == 'topology'
    assert option(weighted, '--influence-strength') == 2.
    assert option(weighted, '--output') != option(kd, '--output')
    assert option(kd, '--influence') == 'off'
    assert ['off' if arg == 'topology' else arg for arg in weighted[:-1]] == kd[:-1]
    assert option(commands['student-supervised'][0], '--config') == 'configs/student_supervised.json'


def test_case_resume_retries_only_unfinished_phases(tmp_path, monkeypatch):
    args = SimpleNamespace(device='cpu', batch_size=16, epochs=2, modify_lr=.001)
    phases = []

    def run(log, *command):
        phases.append(command[1])
        output = option(command, '--output')
        output.mkdir()
        log.write_text('run')
        if command[1] == 'train':
            (output / 'best.pt').touch()
        else:
            (output / 'evaluation.json').touch()
            (output / 'predictions.json').touch()
        if len(phases) in (1, 3):
            raise RuntimeError('interrupt')
        return 1.

    monkeypatch.setattr(cases, 'run_cli', run)
    for _ in range(2):
        with pytest.raises(RuntimeError, match='interrupt'):
            cases.run_model('modify', 'tt', tmp_path, tmp_path, args)
    for _ in range(2):
        cases.run_model('modify', 'tt', tmp_path, tmp_path, args)
    assert phases == ['train', 'train', 'evaluate', 'evaluate']
    assert len(list(tmp_path.glob('modify/incomplete.*/model/best.pt'))) == 1


@pytest.mark.parametrize('failure', ['teacher', 'modify'])
def test_failed_model_keeps_independent_runs_and_blocks_summary(tmp_path, monkeypatch, failure):
    runs = []

    def run_model(name, *_):
        runs.append(name)
        if name == failure:
            raise RuntimeError('interrupted')

    monkeypatch.setattr(cases, 'prepare', lambda *_: (tmp_path, cases.HOLDOUT, {}))
    monkeypatch.setattr(cases, 'run_model', run_model)
    failures = cases.compare(tmp_path, 'tt', SimpleNamespace(folds=[5]))
    assert failures == [('tt', 5, [failure])]
    assert 'student-supervised' in runs and 'oredge' in runs
    assert ('student-distilled' in runs) == (failure != 'teacher')
    assert (cases.TOPOLOGY in runs) == (failure != 'teacher')
    assert not (tmp_path / 'tt/summary.csv').exists()


def stub_schedule(monkeypatch, variant):
    runs = []

    def prepare(root, app, fold, args):
        if args.three_fold:
            order = ['train', 'val', 'test']
            cases.write_csv(root / 'events.csv', [dict(event_id=i, split=order[(i-fold) % 3]) for i in range(3)])
        return root, cases.EQUAL if app == 're2ob' else cases.HOLDOUT, {}

    def summarize(directory, models):
        cases.write_csv(directory / 'summary.csv', [dict(model=m) for m in models])
        metrics = dict.fromkeys(('validation_f1', 'validation_gated_top1', 'validation_gated_mrr',
                                 'f1', 'top1', 'gated_top3', 'gated_top5'), .75)
        cases.write_csv(directory / 'comparison.csv', [
            dict(app=a, fold=f, model=m, variant=cases.CLIP_VARIANTS.get(m, m),
                 relation_pairs_per_epoch=10, relation_mean_abs_weight_change=.1,
                 gated_top1=.8 if m == variant else .75, gated_mrr=.85 if m == variant else .9,
                 **metrics) for a, f, m in runs if a == directory.name])

    monkeypatch.setattr(cases, 'prepare', prepare)
    monkeypatch.setattr(cases, 'run_model', lambda m, a, root, *_: runs.append((a, root.name, m)))
    monkeypatch.setattr(cases, 'verify_students', lambda *_: None)
    monkeypatch.setattr(cases, 'record_selection', lambda *_: None)
    monkeypatch.setattr(cases, 'collect', lambda *args, **kwargs: None)
    monkeypatch.setattr(cases, 'summary', summarize)
    return runs


def test_all_case_schedule_and_resume_settings(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, 'argv', ['compare_cases', 'all'])
    runs = stub_schedule(monkeypatch, cases.TOPOLOGY)
    cases.main()
    assert len(runs) == len(set(runs)) == 99
    assert len(cases.BASE_MODELS) == 8
    assert {fold for app, fold, _ in runs if app == 're2ob'} == {'fold-1'}
    out, = (tmp_path / 'artifacts').iterdir()
    with (out / 'summary.csv').open() as stream:
        assert len(list(csv.DictReader(stream))) == 27
    with (out / 'comparison.csv').open() as stream:
        assert len(list(csv.DictReader(stream))) == 99
    with (out / 'topology_deltas.csv').open() as stream:
        deltas = list(csv.DictReader(stream))
    assert len(deltas) == 11
    assert all(float(r['gated_top1_delta_pp']) == pytest.approx(5) for r in deltas)
    assert all(float(r['gated_mrr_delta']) == pytest.approx(-.05) for r in deltas)
    monkeypatch.setattr(sys, 'argv', ['compare_cases', 'all', '--resume', str(out), '--epochs', '3'])
    with pytest.raises(SystemExit):
        cases.main()


def test_re2ob_three_fold_models_use_same_fold_teacher_and_nodes(tmp_path):
    args = SimpleNamespace(device='cpu', batch_size=16, epochs=20, modify_lr=.001, three_fold=True)
    root = tmp_path / 'fold-2'
    commands = {m: cases.commands(m, 're2ob', root, root, args)[0] for m in cases.BASE_MODELS}
    teacher = commands['teacher']
    assert '--node-mlp' in teacher and '--statistical-shortcut' in teacher
    assert option(teacher, '--input-clip') == 20
    assert '--static-topology' not in teacher
    assert option(commands[cases.LCR], '--teacher-checkpoint') == root / 'teacher/model/best.pt'
    assert '--teacher-checkpoint' not in commands['student-supervised']
    for name in (cases.LCR, 'student-supervised'):
        train = commands[name]
        assert option(train, '--nodes') == root / 'students/nodes'
        assert option(train, '--input-clip') == 20
        assert option(train, '--influence') == 'off'
        assert '--node-mlp' not in train and '--statistical-shortcut' not in train


def test_re2ob_rotation_audits_all_roles(tmp_path):
    def save(fold, roles):
        root = tmp_path / f'fold-{fold}'
        root.mkdir(exist_ok=True)
        cases.write_csv(root / 'events.csv', [dict(event_id=i, split=r) for i, r in enumerate(roles)])

    save(1, ['train', 'val', 'test'])
    save(2, ['val', 'test', 'train'])
    save(3, ['test', 'train', 'val'])
    cases.audit_rotation(tmp_path)
    with (tmp_path / 'case_rotation.csv').open() as stream:
        assert len(list(csv.DictReader(stream))) == 3
    # Test partitions are still disjoint, but two cases repeat their training/validation roles.
    save(3, ['test', 'val', 'train'])
    with pytest.raises(ValueError, match='each role'):
        cases.audit_rotation(tmp_path)


@pytest.mark.parametrize('argv', [['tt'], ['re2ob', '--folds', '1'], ['re2ob', '--source', 'single']])
def test_three_fold_rejects_partial_schedules_and_single_caches(monkeypatch, argv):
    monkeypatch.setattr(sys, 'argv', ['compare_cases', '--three-fold', *argv])
    with pytest.raises(SystemExit):
        cases.main()


def test_re2ob_three_fold_schedule_and_paired_deltas(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, 'argv', ['compare_cases', 're2ob', '--three-fold', '--device', 'cpu'])
    runs = stub_schedule(monkeypatch, cases.LCR)
    cases.main()
    assert len(runs) == 24
    assert set(runs) == {('re2ob', f'fold-{f}', m) for f in (1, 2, 3) for m in cases.BASE_MODELS}
    out, = (tmp_path / 'artifacts').iterdir()
    assert not (out / 'topology_deltas.csv').exists()
    with (out / 'student_deltas.csv').open() as stream:
        deltas = list(csv.DictReader(stream))
    assert len(deltas) == 3
    assert all(float(r['gated_top1_delta_pp']) == pytest.approx(5) for r in deltas)
    assert all(float(r['gated_mrr_delta']) == pytest.approx(-.05) for r in deltas)
