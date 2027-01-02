"""Pair supervised and A+B LCR Students at multiple widths on fixed case folds."""
import argparse
import csv
import tempfile
from pathlib import Path
from statistics import mean, stdev

from scripts import compare_student_clip as clip
from scripts import compare_teacher_ablation as teachers
from scripts.compare_cases import CLIP_BOUND, run_phases, student_deltas
from scripts.fault_event_report import collect, read, summary, write_csv
from teacher.cli import device_for
from teacher.data import dump

TEACHER = 'direction-AB'
WIDTHS = (32, 16, 8, 64)
VALIDATION = ('validation_f1', 'validation_gated_top1', 'validation_gated_mrr')


def student_name(width, method):
    return f'student-{width}-{clip.MODELS[method]}'


def summarize_deltas(deltas):
    """Count wins within matched folds, independently for each dataset and width."""
    result = []
    for app, width in dict.fromkeys((row['app'], row['width']) for row in deltas):
        rows = [r for r in deltas if r['app'] == app and r['width'] == width]
        entry = dict(app=app, width=width, folds=len(rows))
        for key in rows[0]:
            if key.endswith(('_delta', '_delta_pp')):
                values = [r[key] for r in rows if r[key] is not None]
                entry[key + '_mean'] = mean(values) if values else None
                entry[key + '_std'] = stdev(values) if len(values) > 1 else None
                entry[key + '_wins'] = sum(x > 0 for x in values)
        result.append(entry)
    return result


def prepare(args, settings, app, fold):
    prepared, _, limit, meta = teachers.inputs(argparse.Namespace(**settings), app, fold)
    prepared = prepared.resolve()
    folder = args.teacher_run / app / f'fold-{fold}'
    teacher = folder / TEACHER
    model = folder / 'training' / TEACHER
    path = model / 'best.pt'
    cfg, _ = teachers.abf_plan(app, argparse.Namespace(**settings), 'AB')
    epoch, val = teachers.verify_checkpoint(path, cfg, meta, read(model / 'history.json'), False)
    selection, report = read(teacher / 'selection.json'), read(teacher / 'results/evaluation.json')
    if (settings['source_windows'][f'{app}/{fold}'] != meta['source_windows']
            or selection['shared_training'] != TEACHER or selection['relative']
            or Path(selection['checkpoint']).resolve() != path.resolve()
            or report['checkpoint_epoch'] != epoch or report['threshold'] != val['threshold']
            or report['selection_policy'] != 'fixed' or report['seed'] != 42
            or report['device'] != args.device or report['batch_size'] != args.batch_size
            or report['model_config']['hidden'] != 64
            or any(report['model_config'].get(k) != v for k, v in cfg['model'].items())):
        raise ValueError(f'Expected the selected A+B Teacher in {folder}')
    identity = clip.inputs(prepared, app, path, meta, CLIP_BOUND, direction=True)
    refs = {TEACHER: teacher}
    if args.reuse_supervised64:
        # The historical all-student-clip run used only one RE2-OB split.
        base = prepared / 'students' if app == 're2ob' else args.reuse_supervised64 / app / folder.name
        control = base / 'supervised'
        clip.verify(control, clip.SUP, args, *identity, write_selection=False, student_width=64)
        refs[student_name(64, clip.SUP)] = control
    with tempfile.TemporaryDirectory() as tmp:
        collect(Path(tmp), prepared, app, fold, limit, teachers.RATIO[app], models=refs,
                teacher_only=True, selection_keys=VALIDATION)
    print(f'Checked {app} fold {fold}, {TEACHER} checkpoint epoch {epoch + 1}', flush=True)
    return argparse.Namespace(prepared=prepared, limit=limit, path=path, refs=refs, identity=identity)


def run_fold(root, plan, args, app, fold):
    root.mkdir(parents=True, exist_ok=True)
    models, pairs = {TEACHER: plan.refs[TEACHER]}, {}
    for width in args.widths:
        controls = []
        for method in (clip.SUP, clip.KD):
            name = student_name(width, method)
            run = models[name] = plan.refs.get(name, root / name)
            if name not in plan.refs:
                train, test = clip.commands(method, run, plan.prepared, app, plan.path, args)
                train.extend(['--width', width])
                run_phases(run, f'{app} fold {fold} {name}', train, test)
            controls.append(clip.verify(run, method, args, *plan.identity, student_width=width,
                                        write_selection=name not in plan.refs))
            pairs[name] = read(run / 'selection.json')['relation_pairs_per_epoch']
        if controls[0] != controls[1]:
            raise ValueError(f'Unmatched Student architecture or update count at width {width}')
    collect(root, plan.prepared, app, fold, plan.limit, teachers.RATIO[app], models=models,
            teacher_only=True, selection_keys=VALIDATION)
    with (root / 'comparison.csv').open() as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        name = row['model']
        row.update(variant=name, reused=name in plan.refs, relation_pairs_per_epoch=pairs.get(name, 0))
    write_csv(root / 'comparison.csv', rows)
    return rows


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('app', choices=(*teachers.APPS, 'all'))
    p.add_argument('--teacher-run', type=Path, required=True, help='Completed seed 42 ABF sweep')
    p.add_argument('--widths', type=int, nargs='+', choices=WIDTHS, default=list(WIDTHS))
    p.add_argument('--reuse-supervised64', type=Path, help='Clipped TT/SN controls. RE2-OB uses the rotated caches.')
    p.add_argument('--epochs', type=int, default=20)
    p.add_argument('--batch-size', type=int, default=16)
    p.add_argument('--device', choices=['cpu', 'cuda'])
    p.add_argument('--smoke', action='store_true')
    p.add_argument('--check-only', action='store_true')
    p.add_argument('--resume', type=Path)
    args = p.parse_args()
    if len(set(args.widths)) != len(args.widths) or args.epochs < 1 or args.batch_size < 1:
        p.error('Provide distinct widths and positive epochs and batch size')
    if args.reuse_supervised64:
        if 64 not in args.widths:
            p.error('--reuse-supervised64 requires width 64')
        args.reuse_supervised64 = args.reuse_supervised64.resolve()
    args.teacher_run = args.teacher_run.resolve()
    args.clip_bound = CLIP_BOUND
    return args


def main():
    args = parse_args()
    settings = read(args.teacher_run / 'settings.json')
    apps = teachers.APPS if args.app == 'all' else (args.app,)
    args.device = args.device or settings['device']
    folds = {a: [1] if args.smoke else list(range(1, 4 if a == 're2ob' else 6)) for a in apps}
    if (settings.get('study') != 'abf' or settings['seed'] != 42 or settings['smoke'] != args.smoke
            or settings['device'] != args.device or settings['batch_size'] != args.batch_size
            or any(settings['folds'].get(a) != folds[a] for a in apps)):
        raise ValueError('Match the seed 42 ABF run, device, batch size, smoke setting and case folds')
    if not args.check_only:
        device_for(args.device)
    plans = {(a, f): prepare(args, settings, a, f) for a in apps for f in folds[a]}
    configs = {m: read(Path(f'configs/student_{m}.json')) for m in clip.MODELS.values()}
    config = dict(teacher_run=str(args.teacher_run), teacher=TEACHER, folds=folds, widths=args.widths,
                  epochs=args.epochs, batch_size=args.batch_size, device=args.device, smoke=args.smoke,
                  reuse_supervised64=str(args.reuse_supervised64) if args.reuse_supervised64 else None,
                  clip_bound=args.clip_bound, configs=configs,
                  sources={f'{a}/{f}': dict(checkpoint=str(p.path), teacher_digest=p.identity[0],
                                             manifest=p.identity[1]) for (a, f), p in plans.items()})
    if args.resume:
        out = args.resume.resolve()
        if read(out / 'settings.json') != config:
            raise ValueError('Resume requires the same Teacher, caches, widths, controls and budget')
    count = len(plans) * (2 * len(args.widths) - int(bool(args.reuse_supervised64)))
    print(f'{len(plans)} folds, {count} Student training and test runs before resume', flush=True)
    if args.check_only:
        return
    if not args.resume:
        out = Path(tempfile.mkdtemp(prefix=f'{args.app}-student-capacity.', dir='artifacts')).resolve()
        dump(out / 'settings.json', config)
    print(f'Student capacity comparison in {out}', flush=True)
    rows, summaries, deltas = [], [], []
    names = [TEACHER, *(student_name(w, m) for w in args.widths for m in (clip.SUP, clip.KD))]
    for app in apps:
        for fold in folds[app]:
            group = run_fold(out / app / f'fold-{fold}', plans[app, fold], args, app, fold)
            rows.extend(group)
            for width in args.widths:
                delta, = student_deltas(group, student_name(width, clip.SUP), student_name(width, clip.KD))
                deltas.append(dict(width=width, **delta))
            write_csv(out / 'comparison.csv', rows)
            write_csv(out / 'paired_deltas.csv', deltas)
            print(f'Completed {len(rows) // len(names)}/{len(plans)} folds', flush=True)
        summary(out / app, models=names)
        write_csv(out / 'delta_summary.csv', summarize_deltas(deltas))
        with (out / app / 'summary.csv').open() as stream:
            summaries.extend(dict(app=app, **r) for r in csv.DictReader(stream))
        write_csv(out / 'summary.csv', summaries)
    print(f'All comparisons completed in {out}', flush=True)


if __name__ == '__main__':
    main()
