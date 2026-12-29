"""Distill each fixed Direction-Aware Teacher into a clipped LCR Student."""
import argparse
import csv
import tempfile
from pathlib import Path

import torch

from scripts import compare_student_clip as clip
from scripts import compare_teacher_ablation as teachers
from scripts.compare_cases import CLIP_BOUND, run_phases, student_deltas
from scripts.fault_event_report import collect, read, summary, write_csv
from teacher.cli import device_for
from teacher.data import dump

TEACHER, NEW = 'direction', 'direction-lcr'
MODELS = (TEACHER, clip.SUP, clip.KD, NEW)
VALIDATION = ('validation_f1', 'validation_gated_top1', 'validation_gated_mrr')


def direction_checkpoint(folder, source_windows):
    """Use the fixed selection from either ablation, excluding stable, rank and edge variants."""
    selection = read(folder / 'direction/selection.json')
    path = Path(selection['checkpoint'])
    report = read(folder / 'direction/results/evaluation.json')
    if (selection['shared_training'] != TEACHER or not selection['direction'] or selection['relative']
            or selection['stable'] or selection['seed'] != 42 or selection.get('lambda_rank', 0)
            or selection.get('edge_conditioned') or path.parent.resolve() != (folder / 'training/direction').resolve()
            or report['source_windows'] != source_windows or report['selection_policy'] != 'fixed'):
        raise ValueError(f'Expected the fixed direction baseline in {folder}')
    state = torch.load(path, map_location='cpu', weights_only=False)
    cfg = state['config']
    if (state['selection_policy'] != 'fixed' or cfg['seed'] != 42 or cfg['min_validation_f1'] != .995
            or cfg['ema_decay'] or cfg['cosine_lr'] or cfg['lambda_loc'] != 1
            or state['epoch'] != report['checkpoint_epoch'] or state['threshold'] != report['threshold']
            or state['model_config'] != report['model_config']):
        raise ValueError(f'Unexpected training or threshold in {folder}')
    return path


def controls(args, prepared, app, fold):
    if app == 're2ob':
        return prepared / 'students', prepared / 'teacher/model/best.pt'
    settings = read(args.student_run / 'settings.json')
    sub = Path(app) / f'fold-{fold}'
    if settings['teacher'] != clip.TEACHER or settings['smoke'] != args.smoke:
        raise ValueError('Expected matching clipped Student controls')
    return args.student_run / sub, Path(settings['teacher_run']) / sub / clip.TEACHER / 'model/best.pt'


def prepare(args, settings, app, fold):
    prepared, _, limit, meta = teachers.inputs(argparse.Namespace(**settings), app, fold)
    prepared = prepared.resolve()
    folder = args.teacher_run / app / f'fold-{fold}'
    windows = settings['source_windows'][f'{app}/{fold}']
    if windows != meta['source_windows']:
        raise ValueError(f'Changed source windows in {prepared}')
    path = direction_checkpoint(folder, windows)
    identity = clip.inputs(prepared, app, path, meta, CLIP_BOUND, direction=True)
    previous, old_path = controls(args, prepared, app, fold)
    old = clip.inputs(prepared, app, old_path, meta, CLIP_BOUND)
    refs = {TEACHER: folder / TEACHER, **{k: previous / v for k, v in clip.MODELS.items()}}
    # Reduced historical controls used one epoch on TT/SN and two on RE2-OB.
    epochs = len(read(refs[clip.KD] / 'model/history.json')) if args.smoke else args.epochs
    budget = argparse.Namespace(device=args.device, epochs=epochs, batch_size=args.batch_size, clip_bound=CLIP_BOUND)
    architectures = [clip.verify(refs[k], k, budget, *old, write_selection=False) for k in clip.MODELS]
    if architectures[0] != architectures[1] or old[0] == identity[0]:
        raise ValueError(f'Mismatched control runs in {previous}')
    ratio = teachers.RATIO[app]
    with tempfile.TemporaryDirectory() as tmp:
        collect(Path(tmp), prepared, app, fold, limit, ratio, models=refs, teacher_only=True,
                selection_keys=VALIDATION)
    print(f'Checked {app} fold {fold}, {epochs} Student epochs, Teacher {identity[0][:12]}', flush=True)
    return argparse.Namespace(prepared=prepared, limit=limit, ratio=ratio, refs=refs, path=path,
                              identity=identity, old_digest=old[0], control=architectures[0], budget=budget)


def run_fold(root, plan, app, fold):
    run = root / NEW
    commands = clip.commands(clip.KD, run, plan.prepared, app, plan.path, plan.budget)
    run_phases(run, f'{app} fold {fold} {NEW}', *commands)
    if clip.verify(run, clip.KD, plan.budget, *plan.identity) != plan.control:
        raise ValueError(f'Student architecture or update count changed in {run}')
    collect(root, plan.prepared, app, fold, plan.limit, plan.ratio, models={**plan.refs, NEW: run},
            teacher_only=True, selection_keys=VALIDATION)
    pairs = read(run / 'selection.json')['relation_pairs_per_epoch']
    if pairs != read(plan.refs[clip.KD] / 'selection.json')['relation_pairs_per_epoch']:
        raise ValueError(f'Observed relation pairs changed in {run}')
    with (root / 'comparison.csv').open() as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        row['variant'] = row['model']
        row['relation_pairs_per_epoch'] = pairs if row['model'] in (clip.KD, NEW) else 0
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('app', choices=(*teachers.APPS, 'all'))
    parser.add_argument('--teacher-run', type=Path, required=True, help='Completed Teacher ablation directory')
    parser.add_argument('--student-run', type=Path, help='Clipped Student comparison for TT/SN')
    parser.add_argument('--device', choices=['cpu', 'cuda'], help='Defaults to the Teacher device')
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--check-only', action='store_true')
    parser.add_argument('--resume', type=Path)
    args = parser.parse_args()
    args.teacher_run = args.teacher_run.resolve()
    settings = read(args.teacher_run / 'settings.json')
    apps = teachers.APPS if args.app == 'all' else (args.app,)
    if args.app != 're2ob' and not args.student_run:
        parser.error('TT and SN require --student-run')
    if args.student_run:
        args.student_run = args.student_run.resolve()
    args.device = args.device or settings['device']
    if (settings['smoke'] != args.smoke or settings['device'] != args.device or settings['seed'] != 42
            or settings['batch_size'] != args.batch_size or (not args.smoke and settings['epochs'] != args.epochs)):
        parser.error('Match the Teacher device, training budget, smoke setting and seed 42')
    if args.epochs < 1 or args.batch_size < 1:
        parser.error('Expected positive epochs and batch size')
    if not args.check_only:
        device_for(args.device)
    folds = {a: [1] if args.smoke else list(range(1, 4 if a == 're2ob' else 6)) for a in apps}
    if any(settings['folds'].get(a) != folds[a] for a in apps):
        parser.error('Expected all requested case folds')
    plans = {(a, f): prepare(args, settings, a, f) for a in apps for f in folds[a]}
    if args.check_only:
        return
    config = dict(app=args.app, teacher_run=str(args.teacher_run),
                  student_run=str(args.student_run) if args.student_run else None,
                  device=args.device, smoke=args.smoke, batch_size=args.batch_size, folds=folds,
                  lcr=read(Path('configs/student_lcr.json')),
                  sources={f'{a}/{f}': dict(checkpoint=str(p.path), teacher_digest=p.identity[0],
                           previous_digest=p.old_digest, manifest=p.identity[1], epochs=p.budget.epochs)
                           for (a, f), p in plans.items()})
    if args.resume:
        out = args.resume.resolve()
        if read(out / 'settings.json') != config:
            parser.error('Resume requires the same inputs, weights and training settings')
    else:
        out = Path(tempfile.mkdtemp(prefix=f'{args.app}-direction-student.', dir='artifacts')).resolve()
        dump(out / 'settings.json', config)
    print(f'Direction Student comparison in {out}', flush=True)
    rows, summaries = [], []
    for app in apps:
        for fold in folds[app]:
            root = out / app / f'fold-{fold}'
            rows.extend(run_fold(root, plans[app, fold], app, fold))
            write_csv(out / 'paired_deltas.csv', [d for base in (clip.SUP, clip.KD)
                                                  for d in student_deltas(rows, base, NEW)])
        summary(out / app, models=MODELS, baseline=clip.SUP)
        with (out / app / 'summary.csv').open() as stream:
            summaries.extend(dict(app=app, **r) for r in csv.DictReader(stream))
    write_csv(out / 'comparison.csv', rows)
    write_csv(out / 'summary.csv', summaries)
    print(f'All comparisons completed in {out}', flush=True)


if __name__ == '__main__':
    main()
