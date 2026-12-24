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
        assert ('--teacher-checkpoint' in train) == (model == 'student-distilled')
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
    assert not (tmp_path / 'tt/summary.csv').exists()


def test_all_case_schedule_and_resume_settings(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, 'argv', ['compare_cases', 'all'])
    runs = []

    def prepare(root, app, fold, args):
        return root, cases.EQUAL if app == 're2ob' else cases.HOLDOUT, {}

    def summarize(directory):
        cases.write_csv(directory / 'summary.csv', [dict(model=m) for m in cases.MODELS])
        cases.write_csv(directory / 'comparison.csv', [dict(app=a, fold=f, model=m)
                                                        for a, f, m in runs if a == directory.name])

    monkeypatch.setattr(cases, 'prepare', prepare)
    monkeypatch.setattr(cases, 'run_model', lambda m, a, root, *_: runs.append((a, root.name, m)))
    monkeypatch.setattr(cases, 'verify_students', lambda *_: None)
    monkeypatch.setattr(cases, 'record_selection', lambda *_: None)
    monkeypatch.setattr(cases, 'collect', lambda *args, **kwargs: None)
    monkeypatch.setattr(cases, 'summary', summarize)
    cases.main()
    assert len(runs) == len(set(runs)) == 88
    assert {fold for app, fold, _ in runs if app == 're2ob'} == {'fold-1'}
    out, = (tmp_path / 'artifacts').iterdir()
    with (out / 'summary.csv').open() as stream:
        assert len(list(csv.DictReader(stream))) == 24
    with (out / 'comparison.csv').open() as stream:
        assert len(list(csv.DictReader(stream))) == 88
    monkeypatch.setattr(sys, 'argv', ['compare_cases', 'all', '--resume', str(out), '--epochs', '3'])
    with pytest.raises(SystemExit):
        cases.main()
