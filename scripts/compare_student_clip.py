"""Compare clipped, node-only Students with and without LCR on matched Teacher folds."""
import argparse
import csv
import math
import tempfile
from pathlib import Path

from scripts.compare_cases import APPS, run_phases
from scripts.fault_event_report import case_inputs, check, collect, read, summary, write_csv
from student.cli import load_student, load_teacher, parameter_digest
from student.data import manifest_hash
from teacher.cli import device_for
from teacher.data import dump
from teacher.event_split import EQUAL, HOLDOUT
from teacher.normalization import NodeNormalizer

TEACHER = 'clip-mlp-stats'
SUP, KD = 'clip-supervised', 'clip-lcr'
MODELS = {SUP: 'supervised', KD: 'lcr'}


def commands(name, run, prepared, app, checkpoint, args, *, assistant=False):
    common = ['--nodes', prepared / 'students/nodes', '--batch-size', args.batch_size, '--device', args.device]
    train = ['student.cli', 'train', *common, '--config', f'configs/student_{MODELS[name]}.json',
             '--epochs', args.epochs, '--input-clip', args.clip_bound, '--context-localization',
             '--min-validation-f1', .995, '--influence', 'off', '--output', run / 'model']
    if name == KD:
        flag = '--assistant-checkpoint' if assistant else '--teacher-checkpoint'
        train += ['--cache', case_inputs(prepared, app)[0], flag, checkpoint]
    test = ['student.cli', 'evaluate', *common, '--checkpoint', run / 'model/best.pt', '--output', run / 'results']
    return train, test


def inputs(prepared, app, checkpoint, meta, bound, *, direction=False):
    cache = case_inputs(prepared, app)[0]
    nodes = read(prepared / 'students/nodes/metadata.json')
    audit = read(prepared / 'validated.json')
    if (not audit['splits_disjoint'] or audit['source_windows'] != meta['source_windows']
            or nodes['source_metadata'] != meta or nodes['source_manifest_sha256'] != manifest_hash(cache)):
        raise ValueError(f'Inconsistent node export or case split in {prepared}')
    teacher, state = load_teacher(checkpoint, meta, 'cpu')
    model = state['model_config']
    width = NodeNormalizer(meta).kpi_width
    if (not width or model.get('kpi_width') != width or model.get('input_clip') != bound
            or model.get('direction_aware', False) != direction or model.get('edge_conditioned')
            or state['config'].get('lambda_rank', 0)
            or not model.get('node_mlp') or not model.get('statistical_shortcut')
            or not model.get('context_localization') or teacher.localization_mode != 'concat'
            or teacher.edge_gru is not None or teacher.temporal_encoder != 'gru'
            or teacher.graph_encoder != 'gatv2' or state['config'].get('static_topology', False) != (app == 'tt')):
        variant = 'direction' if direction else TEACHER
        raise ValueError(f'Expected matching {variant} Teacher in {checkpoint}')
    return parameter_digest(teacher), nodes['source_manifest_sha256'], width


def verify(run, name, args, digest, manifest, width, *, write_selection=True, student_width=None):
    kd = name == KD
    model, state = load_student(run / 'model/best.pt', 'cpu')
    audit = read(run / 'model/training_audit.json')
    report = read(run / 'results/evaluation.json')
    history = read(run / 'model/history.json')
    if student_width is not None:
        dims = state['model_config']
        if (dims['hidden'] != student_width or dims['output_dim'] != student_width
                or state['config']['min_validation_f1'] != .995
                or report['parameters'] != sum(p.numel() for p in model.parameters())
                or audit.get('context_projection_parameters', 0) != (
                    (student_width + 1) * 64 if kd and student_width != 64 else 0)):
            raise ValueError(f'Unexpected Student size or context projection in {run}')
    weights = [report['lambda_' + k] for k in ('logits', 'context', 'rel', 'repr', 'directed', 'temporal')]
    if (audit['teacher_used'] != kd or not audit['teacher_unchanged']
            or audit['teacher_digest'] != (digest if kd else None) or weights != [int(kd)] * 3 + [0] * 3
            or report['influence'] != 'off' or not model.context_localization
            or model.input_clip != args.clip_bound or model.kpi_width != width
            or report['input_clip'] != model.input_clip or report['kpi_width'] != width
            or state['manifest_sha256'] != manifest or report['source_manifest_sha256'] != manifest
            or len(history) != args.epochs or state['config']['seed'] != 42
            or report['batch_size'] != args.batch_size or report['device'] != args.device
            or report['threshold'] != state['threshold'] or report['checkpoint_epoch'] != state['epoch']):
        raise ValueError(f'Inconsistent Student training or checkpoint in {run}')
    if kd or student_width is not None:
        config = read(Path(f'configs/student_{MODELS[name]}.json'))
        if student_width is not None:
            config['model'].update(hidden=student_width, output_dim=student_width)
        if any(state['config'].get(k) != v for k, v in config.items() if k not in ('epochs', 'batch_size')):
            raise ValueError(f'{name} settings differ in {run}')
    if write_selection:
        val = state['validation']
        dump(run / 'selection.json', dict(input_clip=model.input_clip, kpi_width=width,
                                          teacher_digest=audit['teacher_digest'], seed=42,
                                          validation_f1=val['f1'], validation_gated_top1=val['gated_top1'],
                                          validation_gated_mrr=val['gated_mrr'],
                                          relation_pairs_per_epoch=history[0]['counts']['relation']))
    return state['model_config'], audit['optimizer_updates']


def paired_delta(root, prepared, app, fold, args):
    """Compare the two new runs and, when budgets match, the earlier unclipped control."""
    sup, kd = [read(root / folder / 'results/evaluation.json') for folder in MODELS.values()]
    original = prepared / 'students/supervised'
    ref = read(original / 'results/evaluation.json')
    if (ref['source_manifest_sha256'] != sup['source_manifest_sha256'] or ref.get('input_clip', 0)
            or read(original / 'model/training_audit.json')['teacher_used']
            or not ref['context_localization'] or ref['parameters'] != sup['parameters']
            or kd['parameters'] != sup['parameters']):
        raise ValueError(f'Unmatched supervised reference or parameter count in {root}')
    matched = (len(read(original / 'model/history.json')) == args.epochs
               and ref['batch_size'] == args.batch_size and ref['device'] == args.device)
    item = dict(app=app, fold=fold, reference_matched=matched)
    for key in ('f1', 'top1', 'gated_top1', 'gated_top3', 'gated_top5', 'gated_mrr'):
        scale = 1 if key.endswith('mrr') else 100
        suffix = '_delta' if scale == 1 else '_delta_pp'
        for label, value in [('original', ref[key] if matched else None), ('clip', sup[key]), ('lcr', kd[key])]:
            item[f'{label}_{key}'] = value
        for label, before, after in [('clip', item['original_' + key], sup[key]), ('lcr', sup[key], kd[key])]:
            item[label + '_' + key + suffix] = (None if before is None or after is None else scale * (after - before))
    return item


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('app', choices=(*APPS, 'all'))
    parser.add_argument('--teacher-run', type=Path, required=True, help='Completed compare_teacher run using --source')
    parser.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--smoke', action='store_true', help='Require a limited Teacher run and use its first fold')
    parser.add_argument('--check-only', action='store_true', help='Validate inputs and checkpoints without training')
    parser.add_argument('--resume', type=Path)
    args = parser.parse_args()
    settings = read(args.teacher_run / 'settings.json')
    if (settings.get('stage') != 'teacher-enhancements' or not settings.get('source')
            or settings['app'] not in ('all', args.app)):
        parser.error('Expected a matching Teacher comparison with a case cache source')
    limit = settings['limit_per_group']
    if bool(limit or settings['re2ob_smoke_groups']) != args.smoke:
        parser.error('Limited Teacher runs require --smoke and full runs require omitting it')
    args.clip_bound = settings['clip_bound']
    if args.epochs < 1 or args.batch_size < 1 or not 0 < args.clip_bound < math.inf:
        parser.error('Expected positive epochs, batch size and finite clip bound')
    args.device = str(device_for(args.device))
    apps = APPS if args.app == 'all' else [args.app]
    source = Path(settings['source']).resolve()
    plan = {}
    for app in apps:
        folds = [1] if app == 're2ob' or args.smoke else range(1, 6)
        for fold in folds:
            sub = Path(app) / f'fold-{fold}'
            prepared = source / sub
            checkpoint = args.teacher_run.resolve() / sub / TEACHER / 'model/best.pt'
            ratio = EQUAL if app == 're2ob' else HOLDOUT
            with tempfile.TemporaryDirectory() as temp:
                meta, _, _ = check(Path(temp), prepared, app, fold, limit, ratio, teacher_only=True)
            identity = inputs(prepared, app, checkpoint, meta, args.clip_bound)
            plan[app, fold] = (prepared, checkpoint, ratio, identity)
            print(f'Checked {sub} ({identity[2]} KPIs)', flush=True)
    if args.check_only:
        return
    config = dict(app=args.app, teacher_run=str(args.teacher_run.resolve()), source=str(source),
                  teacher=TEACHER, epochs=args.epochs, batch_size=args.batch_size, device=args.device,
                  clip_bound=args.clip_bound, smoke=args.smoke,
                  teacher_digests={f'{a}/{f}': v[-1][0] for (a, f), v in plan.items()})
    if args.resume:
        out = args.resume.resolve()
        if read(out / 'settings.json') != config:
            parser.error('Resume requires identical settings and Teachers')
    else:
        Path('artifacts').mkdir(exist_ok=True)
        out = Path(tempfile.mkdtemp(prefix=f'{args.app}-student-clip.', dir='artifacts')).resolve()
        dump(out / 'settings.json', config)
    print(f'Student comparison in {out}', flush=True)
    rows, summaries, pairs = [], [], []
    for app in apps:
        directory = out / app
        for (dataset, fold), (prepared, checkpoint, ratio, identity) in plan.items():
            if dataset != app:
                continue
            root = directory / f'fold-{fold}'
            controls = []
            for name, folder in MODELS.items():
                run = root / folder
                run_phases(run, f'{app} fold {fold} {name}', *commands(name, run, prepared, app, checkpoint, args))
                controls.append(verify(run, name, args, *identity))
            if controls[0] != controls[1]:
                raise ValueError(f'Student architectures or update counts differ in {root}')
            collect(root, prepared, app, fold, limit, ratio, models=MODELS, teacher_only=True)
            pairs.append(paired_delta(root, prepared, app, fold, args))
            write_csv(out / 'paired_deltas.csv', pairs)
        summary(directory, models=MODELS, baseline=SUP)
        with (directory / 'comparison.csv').open() as stream:
            rows.extend(csv.DictReader(stream))
        with (directory / 'summary.csv').open() as stream:
            summaries.extend(dict(app=app, **row) for row in csv.DictReader(stream))
    write_csv(out / 'comparison.csv', rows)
    write_csv(out / 'summary.csv', summaries)
    print(f'Results in {out}')


if __name__ == '__main__':
    main()
