"""Run the nine-model case comparison or the eight-model RE2-OB rotation."""
import argparse
import csv
import json
import tempfile
from pathlib import Path

import torch

from scripts.compare_local_graph import run_cli
from scripts.fault_event_report import MODELS as BASE_MODELS
from scripts.fault_event_report import case_inputs, check, collect, read, summary, write_csv
from student.cli import load_teacher, parameter_digest
from student.data import manifest_hash
from teacher import re2ob
from teacher.cli import device_for
from teacher.data import dump
from teacher.event_split import EQUAL, HOLDOUT

APPS = ('re2ob', 'sn', 'tt')
SUP = 'student-supervised'
LCR = 'student-distilled'
TOPOLOGY = 'student-distilled-topology'
STRENGTH = 2.0
CLIP_BOUND = 20.
CLIP_VARIANTS = {'teacher': 'clip-mlp-stats', SUP: 'clip-supervised', LCR: 'clip-lcr'}
# Keep the original shell comparison and its eight-model reports unchanged.
MODELS = {**BASE_MODELS, TOPOLOGY: 'students/lcr-topology'}


def archive_interrupted(directory, log):
    if directory.exists() or log.exists():
        archive = Path(tempfile.mkdtemp(prefix='incomplete.', dir=directory.parent))
        for path in (directory, log):
            if path.exists():
                path.rename(archive / path.name)


def prepare(root, app, fold, args):
    ob = app == 're2ob'
    ratio = EQUAL if ob else HOLDOUT
    prepared = root
    if args.source:
        prepared = Path(args.source)
        if not ob or getattr(args, 'three_fold', False):
            prepared = prepared / f'fold-{fold}'
    cache, modalities, graphs = case_inputs(prepared, app)
    nodes = root / 'students/nodes'
    config = f'configs/{app}.json'
    data = args.data_root
    if data and args.app == 'all':
        data = Path(data) / Path(read(Path(config))['data_root']).name
    raw = ['--data-root', data] if data else []
    if not args.source:
        split = (['--protocol', 're2ob', '--re2ob-smoke-groups', args.re2ob_smoke_groups] if ob else
                 ['--protocol', 'eadro', '--split-policy', 'fault-event', '--event-fold', fold,
                  '--event-ratio', ratio])
        if getattr(args, 'three_fold', False):
            split += ['--re2ob-fold', fold]
        if not (cache / 'audit.json').is_file():
            archive_interrupted(cache, root / 'preprocess.log')
            run_cli(root / 'preprocess.log', 'teacher.cli', 'preprocess', '--config', config,
                    '--cache', cache, *split, '--limit-per-group', args.limit_per_group,
                    '--log-features', 'levels', '--kpi-normalization', 'service-zscore', *raw)
        if not (modalities / 'metadata.json').is_file():
            # RE2-OB OrEdge consumes call counts as well as latency. Eadro and
            # MODIFy read the ordinary latency channel from the same shards.
            run_cli(root / 'modalities.log', 'oredge.cli' if ob else 'eadro.cli', 'preprocess',
                    '--config', config, '--cache', modalities, '--window-cache', cache,
                    '--max-templates', 32, '--hawkes-backend', 'scipy', *raw)
        if not (graphs / 'metadata.json').is_file():
            run_cli(root / 'graphs.log', 'art.cli', 'prepare', '--cache', cache, '--output', graphs, *raw)
    meta, _, _ = check(root, prepared, app, fold, args.limit_per_group, ratio)
    cfg = meta['config']
    if (cfg['seed'] != 42 or not cfg['bidirectional'] or cfg['window_seconds'] != 10
            or cfg['stride_seconds'] != 1 or cfg['slice_seconds'] != 1
            or (ob and cfg.get('re2ob_smoke_groups', 0) != args.re2ob_smoke_groups)):
        raise ValueError('Expected the requested seed 42 case split and 10 one-second slices')
    if getattr(args, 'three_fold', False) and cfg.get('re2ob_fold') != fold:
        raise ValueError('Use per-fold RE2-OB caches prepared with --re2ob-fold')
    if ob and not read(modalities / 'metadata.json').get('trace_with_count_features'):
        raise ValueError('RE2-OB OrEdge requires trace counts. Omit --source to build all inputs.')
    validation = root / 'validated.json'
    if not validation.exists():
        log = root / 'validate.log'
        run_cli(log, 'teacher.validate', cache)
        dump(validation, json.loads(log.read_text().splitlines()[-1]))
    audit = read(validation)
    if not audit.get('splits_disjoint') or audit['source_windows'] != meta['source_windows']:
        raise ValueError('Overlapping or changed case split')
    if not (nodes / 'metadata.json').is_file():
        run_cli(root / 'nodes.log', 'student.cli', 'export-nodes', '--cache', cache, '--output', nodes)
    exported = read(nodes / 'metadata.json')
    if exported['source_metadata'] != meta or exported['source_manifest_sha256'] != manifest_hash(cache):
        raise ValueError('Student and Teacher inputs differ')
    return prepared, ratio, meta


def commands(name, app, root, prepared, args):
    cache, modalities, graphs = case_inputs(prepared, app)
    common = ['--device', args.device, '--batch-size', args.batch_size]
    fit = ['--epochs', args.epochs]
    floor = ['--min-validation-f1', .995]
    module = name + '.cli'
    if name.startswith('student-'):
        module = 'student.cli'
        kd = name in (LCR, TOPOLOGY)
        common += ['--nodes', root / 'students/nodes']
        fit += ['--cache', cache, '--context-localization', *floor,
                '--influence', 'topology' if name == TOPOLOGY else 'off',
                '--config', 'configs/student_lcr.json' if kd else 'configs/student_supervised.json']
        if kd:
            fit += ['--teacher-checkpoint', root / 'teacher/model/best.pt', '--influence-strength', STRENGTH]
    else:
        fit += ['--seed', 42]
        common += ['--cache', cache if name in ('teacher', 'art', 'star') else modalities]
        if name == 'teacher':
            fit += ['--config', f'configs/{app}.json', '--temporal-encoder', 'gru', '--graph-encoder',
                    'gatv2', '--context-localization', '--localization-mode', 'concat', '--edge-gru-hidden', 0,
                    *floor]
            if app == 'tt':
                fit.append('--static-topology')
        elif name in ('art', 'star'):
            common += ['--graphs', graphs]
            fit += ['--threshold-policy', 'validation-f1']
            if name == 'star':
                fit += ['--config', 'configs/star.json']
        elif name == 'oredge':
            fit += ['--config', 'configs/oredge.json', '--trace-mode', 'auto']
        else:
            fit += [*floor, '--threshold-policy', 'validation-f1']
            if name == 'modify':
                fit += ['--lr', args.modify_lr]
    if getattr(args, 'three_fold', False):
        if name == 'teacher':
            fit += ['--input-clip', CLIP_BOUND, '--node-mlp', '--statistical-shortcut']
        elif name.startswith('student-'):
            fit += ['--input-clip', CLIP_BOUND]
    run = root / MODELS[name]
    train = [module, 'train', *common, *fit, '--output', run / 'model']
    test = [module, 'evaluate', *common, '--checkpoint', run / 'model/best.pt', '--output', run / 'results']
    return train, test


def run_model(name, app, root, prepared, args):
    run_phases(root / MODELS[name], f'{app} {root.name} {name}', *commands(name, app, root, prepared, args))


def run_phases(run, label, train, test):
    run.mkdir(parents=True, exist_ok=True)
    for phase, command in [('train', train), ('test', test)]:
        marker = run / f'{phase}.seconds'
        directory = run / ('model' if phase == 'train' else 'results')
        files = ('best.pt',) if phase == 'train' else ('evaluation.json', 'predictions.json')
        if marker.exists():
            if not all((directory / file).is_file() for file in files):
                raise ValueError(f'Completed {phase} has missing files in {directory}')
            continue
        print(f'{label} {phase}', flush=True)
        # Some baselines reject an existing best.pt after an interrupted epoch.
        log = run / f'{phase}.log'
        archive_interrupted(directory, log)
        seconds = run_cli(log, *command)
        marker.write_text(str(seconds))


def verify_students(root, meta, app, three_fold=False):
    teacher, state = load_teacher(root / 'teacher/model/best.pt', meta, 'cpu')
    if (teacher.localization_mode != 'concat' or teacher.edge_gru is not None
            or not teacher.context_localization or teacher.temporal_encoder != 'gru'
            or teacher.graph_encoder != 'gatv2' or state['config'].get('static_topology', False) != (app == 'tt')):
        raise ValueError('Expected a concat Teacher with TT-only static topology')
    if three_fold and (teacher.input_clip != CLIP_BOUND or teacher.node_mlp is None or teacher.shortcut is None
                       or teacher.kpi_width != len(re2ob.METRICS)):
        raise ValueError('Expected Clip + MLP + Stats Teacher')
    digest = parameter_digest(teacher)
    students = (SUP, LCR) if three_fold else (SUP, LCR, TOPOLOGY)
    for name in students:
        run = root / MODELS[name]
        audit = read(run / 'model/training_audit.json')
        report = read(run / 'results/evaluation.json')
        kd = name in (LCR, TOPOLOGY)
        influence = 'topology' if name == TOPOLOGY else 'off'
        losses = [report['lambda_' + key] for key in ('logits', 'context', 'rel', 'repr', 'directed', 'temporal')]
        if (audit['teacher_used'] != kd or not audit['teacher_unchanged']
                or audit['teacher_digest'] != (digest if kd else None)
                or losses != [int(kd)] * 3 + [0] * 3
                or any(r['influence'] != influence or (kd and r['influence_strength'] != STRENGTH)
                       for r in (audit, report))
                or (three_fold and (report['input_clip'] != CLIP_BOUND or report['kpi_width'] != teacher.kpi_width))
                or not report['context_localization']):
            raise ValueError(f'Unexpected Student supervision or Teacher identity in {run}')
    if three_fold:
        dump(root / 'distillation.json', dict(teacher='clip-mlp-stats', teacher_digest=digest,
                                             source_windows=meta['source_windows'], distillation='LCR',
                                             student_clip=CLIP_BOUND, influence='off'))
        return
    dump(root / 'distillation.json', dict(teacher='D0', teacher_digest=digest,
                                          source_windows=meta['source_windows'], distillation='LCR',
                                          baseline=LCR, topology=TOPOLOGY, influence_strength=STRENGTH))


def record_selection(root, args):
    paired = {}
    three_fold = getattr(args, 'three_fold', False)
    models = BASE_MODELS if three_fold else MODELS
    manifest = read(root / 'students/nodes/metadata.json')['source_manifest_sha256'] if three_fold else None
    for name, folder in models.items():
        run = root / folder
        state = torch.load(run / 'model/best.pt', map_location='cpu', weights_only=False)
        report = read(run / 'results/evaluation.json')
        seed = state.get('seed', state.get('config', {}).get('seed'))
        history = read(run / 'model/history.json')
        if (seed != 42 or report['device'] != args.device or len(history) != args.epochs
                or report['batch_size'] != args.batch_size or report['threshold'] != state['threshold']
                or report.get('checkpoint_epoch', report.get('epoch')) != state['epoch']):
            raise ValueError(f'Unexpected training budget or checkpoint in {run}')
        val = state['validation']
        pairs = change = None
        if three_fold and name in (SUP, LCR):
            if state['manifest_sha256'] != manifest or report['source_manifest_sha256'] != manifest:
                raise ValueError(f'Student inputs differ from the current fold in {run}')
            audit = read(run / 'model/training_audit.json')
            paired[name] = (state['model_config'], audit['optimizer_updates'])
            pairs = history[0]['counts']['relation']
        elif name in (LCR, TOPOLOGY):
            config = {k: v for k, v in state['config'].items() if k != 'influence'}
            counts = [entry['counts']['relation'] for entry in history]
            paired[name] = (config, state['model_config'], state['manifest_sha256'], counts)
            pairs = counts[0]
            if name == TOPOLOGY:
                change = history[state['epoch']]['mean_abs_weight_change']['relation']
                if not change:
                    print(f'{root}: no relation reweighting at selected epoch ({pairs} pairs)', flush=True)
        extra = dict(variant=CLIP_VARIANTS.get(name, name)) if three_fold else {}
        dump(run / 'selection.json', dict(**extra, seed=seed, validation_f1=val['f1'],
                                          influence=report.get('influence'),
                                          influence_strength=report.get('influence_strength'),
                                          relation_pairs_per_epoch=pairs, relation_mean_abs_weight_change=change,
                                          validation_gated_top1=val.get('gated_top1'),
                                          validation_gated_mrr=val.get('gated_mrr')))
    if three_fold and paired[SUP] != paired[LCR]:
        raise ValueError(f'Student architecture or optimizer update counts differ in {root}')
    if TOPOLOGY in models and paired[LCR] != paired[TOPOLOGY]:
        raise ValueError(f'LCR training settings, node inputs or relation counts differ in {root}')


def compare(out, app, args):
    directory = out / app
    three_fold = getattr(args, 'three_fold', False)
    models = BASE_MODELS if three_fold else MODELS
    folds = [1] if app == 're2ob' and not three_fold else args.folds
    failures = []
    for fold in folds:
        root = directory / f'fold-{fold}'
        root.mkdir(parents=True, exist_ok=True)
        prepared, ratio, meta = prepare(root, app, fold, args)
        failed = []
        for name in models:
            if name in (LCR, TOPOLOGY) and 'teacher' in failed:
                continue
            try:
                run_model(name, app, root, prepared, args)
            except RuntimeError as exc:
                failed.append(name)
                print(f'{app} fold {fold} {name}: {exc}', flush=True)
        if failed:
            failures.append((app, fold, failed))
            continue
        verify_students(root, meta, app, three_fold)
        record_selection(root, args)
        collect(root, prepared, app, fold, args.limit_per_group, ratio, models=models, include_selection=True)
    if not failures:
        if three_fold:
            audit_rotation(directory)
        summary(directory, models=models)
    return failures


def audit_rotation(directory):
    """Verify all roles across folds, including normal portions of the same cases."""
    folds = []
    for i in (1, 2, 3):
        with (directory / f'fold-{i}/events.csv').open() as stream:
            records = list(csv.DictReader(stream))
        roles = {r['event_id']: r['split'] for r in records}
        if not roles or len(roles) != len(records) or (folds and roles.keys() != folds[0].keys()):
            raise ValueError('RE2-OB event catalogs differ across folds')
        folds.append(roles)
    rows = []
    for event in sorted(folds[0]):
        assignment = [fold[event] for fold in folds]
        if sorted(assignment) != ['test', 'train', 'val']:
            raise ValueError(f'Expected each RE2-OB case once in each role: {event}')
        rows.append(dict(event_id=event, fold_1=assignment[0], fold_2=assignment[1], fold_3=assignment[2]))
    write_csv(directory / 'case_rotation.csv', rows)


def student_deltas(rows, baseline, variant):
    """Compare Students on the same split. Positive deltas favor the variant."""
    pairs = {}
    for row in rows:
        if row['model'] in (baseline, variant):
            pairs.setdefault((row['app'], row['fold']), {})[row['model']] = row
    result = []
    for (app, fold), group in pairs.items():
        base, candidate = group[baseline], group[variant]
        item = dict(app=app, fold=fold, relation_pairs_per_epoch=candidate['relation_pairs_per_epoch'])
        if variant == TOPOLOGY:
            item['relation_mean_abs_weight_change'] = candidate['relation_mean_abs_weight_change']
        else:
            item.update(baseline=base['variant'], variant=candidate['variant'])
        for metric in ('validation_f1', 'validation_gated_top1', 'validation_gated_mrr',
                       'f1', 'top1', 'gated_top1', 'gated_top3', 'gated_top5', 'gated_mrr'):
            rate = not metric.endswith('mrr')
            key = metric + ('_delta_pp' if rate else '_delta')
            item[key] = ((float(candidate[metric]) - float(base[metric])) * (100 if rate else 1)
                         if candidate[metric] and base[metric] else None)
        result.append(item)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('app', choices=(*APPS, 'all'))
    parser.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--modify-lr', type=float, default=.001)
    parser.add_argument('--three-fold', action='store_true', help='RE2-OB only: rotate cases for the five '
                        'baselines, Clip + MLP + Stats Teacher, Clip supervised and Clip LCR Students')
    parser.add_argument('--folds', nargs='+', type=int, choices=range(1, 6))
    parser.add_argument('--limit-per-group', type=int, default=0)
    parser.add_argument('--re2ob-smoke-groups', type=int, default=0)
    parser.add_argument('--data-root', help='Raw data path, or parent of TT Dataset, SN Dataset and data for all')
    parser.add_argument('--source', help='Read prepared input caches for one application')
    parser.add_argument('--resume', type=Path, help='Repeat the original arguments and supply the run root')
    args = parser.parse_args()
    if args.epochs < 2 or args.batch_size < 1 or not 0 < args.modify_lr < float('inf'):
        parser.error('Use at least two epochs for OrEdge and positive batch size and learning rate')
    if min(args.limit_per_group, args.re2ob_smoke_groups) < 0 or (args.re2ob_smoke_groups and args.app in ('tt', 'sn')):
        parser.error('Use nonnegative limits and reserve --re2ob-smoke-groups for RE2-OB')
    if args.source and (args.data_root or args.app == 'all'):
        parser.error('Use --source for one application without --data-root')
    if args.three_fold:
        if args.app != 're2ob' or args.folds not in (None, [1, 2, 3]):
            parser.error('--three-fold runs RE2-OB folds 1, 2 and 3 together')
        args.folds = [1, 2, 3]
        if args.source and not all((Path(args.source) / f'fold-{f}/teacher-cache/metadata.json').is_file()
                                   for f in args.folds):
            parser.error('--source must contain all three fold-N caches for the RE2-OB rotation')
    elif args.app == 're2ob' and args.folds not in (None, [1]):
        parser.error('RE2-OB uses one fixed case split')
    args.folds = args.folds or ([1] if args.app == 're2ob' else [1, 2, 3, 4, 5])
    if len(set(args.folds)) != len(args.folds):
        parser.error('Choose distinct folds')
    try:
        args.device = str(device_for(args.device))
    except RuntimeError as exc:
        parser.error(str(exc))
    settings = {k: v for k, v in vars(args).items() if k != 'resume'}
    if not args.three_fold:
        settings.pop('three_fold')  # Preserve the settings of existing nine-model runs.
    if args.resume:
        out = args.resume.resolve()
        if read(out / 'settings.json') != settings:
            parser.error('Resume requires matching settings')
    else:
        Path('artifacts').mkdir(exist_ok=True)
        prefix = 're2ob-three-fold.' if args.three_fold else f'{args.app}-cases.'
        out = Path(tempfile.mkdtemp(prefix=prefix, dir='artifacts')).resolve()
        dump(out / 'settings.json', settings)
    print(f'Case comparison in {out}', flush=True)
    apps = APPS if args.app == 'all' else [args.app]
    failures, rows, details = [], [], []
    for app in apps:
        failures.extend(compare(out, app, args))
    if failures:
        raise SystemExit(f'Incomplete comparisons {failures}. Repeat with --resume {out}')
    for app in apps:
        with (out / app / 'summary.csv').open() as stream:
            rows.extend(dict(app=app, **row) for row in csv.DictReader(stream))
        with (out / app / 'comparison.csv').open() as stream:
            details.extend(csv.DictReader(stream))
    write_csv(out / 'comparison.csv', details)
    if args.three_fold:
        write_csv(out / 'student_deltas.csv', student_deltas(details, SUP, LCR))
    else:
        write_csv(out / 'topology_deltas.csv', student_deltas(details, LCR, TOPOLOGY))
    write_csv(out / 'summary.csv', rows)
    print(f'All models completed. See {out / "summary.csv"}')


if __name__ == '__main__':
    main()
