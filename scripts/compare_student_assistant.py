"""Compare supervised, direct A+B and A+B -> Student-64 -> Student-16 on paired folds."""
import argparse
import csv
import tempfile
from pathlib import Path

from scripts import compare_student_capacity as capacity
from scripts import compare_student_clip as clip
from scripts import compare_teacher_ablation as teachers
from scripts.compare_cases import CLIP_BOUND, run_phases, student_deltas
from scripts.fault_event_report import collect, read, summary, write_csv
from student.cli import load_assistant, parameter_digest
from student.data import NodeDataset
from teacher.cli import device_for
from teacher.data import dump

ASSISTANT = capacity.student_name(64, clip.KD)
SUP = capacity.student_name(16, clip.SUP)
DIRECT = capacity.student_name(16, clip.KD)
CASCADE = 'student-16-via-64-lcr'
MODELS = (capacity.TEACHER, ASSISTANT, SUP, DIRECT, CASCADE)


def prepare(args, source, settings, app, fold):
    plan = capacity.prepare(args, settings, app, fold)
    ref = source['sources'][f'{app}/{fold}']
    if (ref['teacher_digest'] != plan.identity[0] or ref['manifest'] != plan.identity[1]
            or Path(ref['checkpoint']).resolve() != plan.path):
        raise ValueError(f'Changed A+B Teacher or fold in {plan.prepared}')
    root = args.source / app / f'fold-{fold}'
    for name in (ASSISTANT, SUP, DIRECT):
        run = plan.refs[name] = root / name
        control = clip.verify(run, clip.SUP if name == SUP else clip.KD, args, *plan.identity,
                              student_width=64 if name == ASSISTANT else 16, write_selection=False)
        if name == SUP:
            plan.control = control
        elif name == DIRECT and control != plan.control:
            raise ValueError(f'Unmatched Student-16 controls in {root}')
    plan.assistant = plan.refs[ASSISTANT] / 'model/best.pt'
    model, state = load_assistant(plan.assistant, NodeDataset(plan.prepared / 'students/nodes', 'train'), 'cpu')
    if Path(state['teacher_checkpoint']).resolve() != plan.path:
        raise ValueError(f'Assistant was trained from a different Teacher in {root}')
    plan.digest = parameter_digest(model)
    with tempfile.TemporaryDirectory() as tmp:
        collect(Path(tmp), plan.prepared, app, fold, plan.limit, teachers.RATIO[app], models=plan.refs,
                teacher_only=True, selection_keys=capacity.VALIDATION)
    return plan


def run_fold(root, plan, args, app, fold):
    run = root / CASCADE
    train, test = clip.commands(clip.KD, run, plan.prepared, app, plan.assistant, args, assistant=True)
    train.extend(['--width', 16])
    run_phases(run, f'{app} fold {fold} {CASCADE}', train, test)
    control = clip.verify(run, clip.KD, args, plan.digest, *plan.identity[1:], student_width=16)
    audit = read(run / 'model/training_audit.json')
    if control != plan.control or audit['assistant_checkpoint'] != str(plan.assistant):
        raise ValueError(f'Unexpected Student-16 or assistant in {run}')
    direct = read(plan.refs[DIRECT] / 'model/history.json')
    assisted = read(run / 'model/history.json')
    if any(x['counts'] != y['counts'] for x, y in zip(direct, assisted, strict=True)):
        raise ValueError(f'Different supervised or LCR training sample counts in {run}')
    models = {**plan.refs, CASCADE: run}
    collect(root, plan.prepared, app, fold, plan.limit, teachers.RATIO[app], models=models,
            teacher_only=True, selection_keys=capacity.VALIDATION)
    with (root / 'comparison.csv').open() as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        name = row['model']
        selection = read(models[name] / 'selection.json')
        row.update(variant=name, reused=name != CASCADE,
                   relation_pairs_per_epoch=selection.get('relation_pairs_per_epoch', 0))
    write_csv(root / 'comparison.csv', rows)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('app', choices=(*teachers.APPS, 'all'))
    parser.add_argument('--source', type=Path, required=True, help='Completed Student capacity run')
    parser.add_argument('--device', choices=['cpu', 'cuda'], help='Defaults to the source device')
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--check-only', action='store_true')
    parser.add_argument('--resume', type=Path)
    args = parser.parse_args()
    args.source = args.source.resolve()
    source = read(args.source / 'settings.json')
    args.teacher_run = Path(source['teacher_run']).resolve()
    settings = read(args.teacher_run / 'settings.json')
    args.device = args.device or source['device']
    args.epochs, args.batch_size = source['epochs'], source['batch_size']
    args.clip_bound, args.reuse_supervised64 = CLIP_BOUND, None
    apps = teachers.APPS if args.app == 'all' else (args.app,)
    folds = {a: [1] if args.smoke else list(range(1, 4 if a == 're2ob' else 6)) for a in apps}
    if (source['teacher'] != capacity.TEACHER or settings.get('study') != 'abf' or settings['seed'] != 42
            or not {16, 64}.issubset(source['widths']) or source['clip_bound'] != CLIP_BOUND
            or any(s['device'] != args.device or s['smoke'] != args.smoke
                   or any(s['folds'].get(a) != folds[a] for a in apps) for s in (source, settings))
            or source['configs']['lcr'] != read(Path('configs/student_lcr.json'))):
        parser.error('Expected matching A+B Student capacity run with widths 16 and 64, device, folds and LCR config')
    if not args.check_only:
        device_for(args.device)
    plans = {(a, f): prepare(args, source, settings, a, f) for a in apps for f in folds[a]}
    config = dict(source=str(args.source), folds=folds, source_settings=source, variant=CASCADE,
                  assistants={f'{a}/{f}': dict(checkpoint=str(p.assistant), digest=p.digest)
                              for (a, f), p in plans.items()})
    if args.resume:
        out = args.resume.resolve()
        if read(out / 'settings.json') != config:
            raise ValueError('Resume requires unchanged source, folds and assistant checkpoints')
    print(f'Checked {len(plans)} assistants. One new Student-16 per fold, {args.epochs} epochs each.', flush=True)
    if args.check_only:
        return
    if not args.resume:
        out = Path(tempfile.mkdtemp(prefix=f'{args.app}-student-assistant.', dir='artifacts')).resolve()
        dump(out / 'settings.json', config)
    print(f'Student assistant comparison in {out}', flush=True)
    rows, summaries, deltas = [], [], []
    for app in apps:
        for fold in folds[app]:
            group = run_fold(out / app / f'fold-{fold}', plans[app, fold], args, app, fold)
            rows.extend(group)
            for baseline in (SUP, DIRECT):
                delta, = student_deltas(group, baseline, CASCADE)
                deltas.append(dict(width=16, **delta))
                print(f'{app} fold {fold} vs {baseline}: Gated Top-1 {delta["gated_top1_delta_pp"]:+.2f} pp')
            write_csv(out / 'comparison.csv', rows)
            write_csv(out / 'paired_deltas.csv', deltas)
            print(f'Completed {len(rows) // len(MODELS)}/{len(plans)} folds', flush=True)
        summary(out / app, models=MODELS)
        with (out / app / 'summary.csv').open() as stream:
            summaries.extend(dict(app=app, **r) for r in csv.DictReader(stream))
        write_csv(out / 'summary.csv', summaries)
        changes = []
        for base in (SUP, DIRECT):
            by_width = capacity.summarize_deltas([d for d in deltas if d['baseline'] == base])
            changes.extend(dict(baseline=base, variant=CASCADE, **r) for r in by_width)
        write_csv(out / 'delta_summary.csv', changes)
    print(f'All comparisons completed in {out}', flush=True)


if __name__ == '__main__':
    main()
