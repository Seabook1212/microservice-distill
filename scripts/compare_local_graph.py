"""Compare local and graph localization on TT/SN event folds or the RE2-OB case split."""
import argparse
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import torch

from scripts.fault_event_report import check, collect, read, summary
from student.data import manifest_hash
from teacher.data import dump
from teacher import re2ob
from teacher.edge_gru import EDGE_SEQUENCE_FEATURES
from teacher.event_split import EQUAL, HOLDOUT

MODELS = {name: name for name in ('A-student', 'B-graph', 'C-local', 'D-concat', 'E-gated')}
BASELINES = {'A-student': 'students/supervised', 'B-graph': 'teacher'}
FUSION_BASELINES = ('D-concat', 'E-gated')
FUSION_MODELS = {name: name for name in (*FUSION_BASELINES, 'F1-complementary', 'F2-independent', 'F3-residual')}
EDGE_WIDTHS = {'D0': 0, 'D1': 8, 'D2': 16, 'D3': 32}


def edge_models(sweep):
    return {name: name for name in (EDGE_WIDTHS if sweep else ('D0', 'D2'))}


def input_paths(path, app, fold):
    if app == 're2ob':
        return path, path / 'teacher-cache'
    prepared = path / f'fold-{fold}'
    return prepared, prepared / 'cache'


def fusion_source(args):
    """Find an A–E experiment without inspecting its test scores."""
    paths = (sorted(Path('artifacts').glob(f'{args.app}-local-graph.*')) if args.source == 'auto'
             else [Path(args.source)])
    options = []
    for path in paths:
        if not (path / 'settings.json').is_file():
            continue
        prev = read(path / 'settings.json')
        keys = ['app', 'limit_per_group']
        if not args.retrain_de:
            keys.extend(['epochs', 'batch_size', 'min_validation_f1'])
        if (prev.get('stage', 'original') != 'original'
                or any(prev.get(k) != getattr(args, k) for k in keys)
                or prev.get('re2ob_smoke_groups', 0) != args.re2ob_smoke_groups
                or not set(args.folds).issubset(prev['folds'])):
            continue
        for fold in args.folds:
            root = path / f'fold-{fold}'
            if not (root / 'split.json').is_file():
                break
            if not args.retrain_de and not all(
                    (root / model / file).is_file() for model in FUSION_BASELINES
                    for file in ('model/best.pt', 'model/history.json', 'train.seconds')):
                break
        else:
            options.append(path)
    if len(options) != 1:
        raise ValueError(f'Found {options}. Choose --source artifacts/{args.app}-local-graph.<id> '
                         'for matching D/E checkpoints, --retrain-de to reuse only caches, or --source fresh.')
    return options[0]


def source_dir(args):
    if args.source == 'fresh':
        return None
    if args.source != 'auto':
        return Path(args.source)
    options = []
    pattern = 're2ob-comparison.*' if args.app == 're2ob' else f'{args.app}-fault-event.*'
    for path in sorted(Path('artifacts').glob(pattern)):
        for fold in args.folds:
            _, cache = input_paths(path, args.app, fold)
            file = cache / 'metadata.json'
            if not file.is_file():
                break
            meta = read(file)
            cfg = meta['config']
            if meta['smoke_limit_per_group'] != args.limit_per_group:
                break
            if args.app == 're2ob':
                if (cfg.get('split_strategy') != re2ob.STRATEGY or
                        cfg.get('re2ob_smoke_groups', 0) != args.re2ob_smoke_groups):
                    break
            elif cfg.get('event_ratio') != HOLDOUT:
                break
        else:
            options.append(path)
    if len(options) != 1:
        raise ValueError(f'Found {options}. Choose --source <comparison directory> or --source fresh.')
    return options[0]


def run_cli(log, *args):
    start = time.perf_counter()
    cmd = [sys.executable, '-m', *map(str, args)]
    with log.open('w') as stream:
        with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True) as proc:
            for line in proc.stdout:
                stream.write(line)
                stream.flush()
                if line.startswith('{"epoch":'):
                    entry = json.loads(line)
                    epoch = entry['epoch'] + int(args[0] in ('teacher.cli', 'student.cli'))
                    if 'validation' in entry:
                        val = entry['validation']
                        message = f"validation F1 {val['f1']:.5f}"
                        if val.get('gated_mrr') is not None:
                            message += f", gated MRR {val['gated_mrr']:.5f}"
                    else:
                        message = f"normal validation MSE {entry['normal_validation_mse']:.5f}"
                    print(f"Epoch {epoch}: {message}", flush=True)
                elif len(line) < 500 and not line.startswith('  '):
                    print(line, end='', flush=True)
        if proc.returncode:
            raise RuntimeError(f'Command failed. See {log}')
    return time.perf_counter() - start


def verify_model(path, mode, meta, args, edge_width=0, switches=None):
    state = torch.load(path / 'model/best.pt', map_location='cpu', weights_only=False)
    cfg, model = state['config'], state['model_config']
    history = read(path / 'model/history.json')
    if (state['metadata'] != meta or len(history) != args.epochs or not model['context_localization']
            or cfg.get('lambda_loc', 1.) != 1. or cfg.get('lr', .001) != .001
            or model['hidden'] != 64 or cfg['seed'] != 42 or cfg['min_validation_f1'] != args.min_validation_f1):
        raise ValueError(f'Incompatible model settings in {path}')
    if mode == 'student':
        audit = read(path / 'model/training_audit.json')
        if audit['teacher_used'] or state['teacher_checkpoint'] or model['output_dim'] != 64:
            raise ValueError('A requires the supervised Student')
    elif (model.get('localization_mode', 'graph') != mode or cfg['batch_size'] != args.batch_size
          or model.get('temporal_encoder', 'gru') != 'gru' or model.get('graph_encoder', 'gatv2') != 'gatv2'
          or model.get('edge_gru_hidden', 0) != edge_width
          or model['layers'] != 2 or model['heads'] != 4 or model['dropout'] != .1
          or cfg.get('static_topology', False) != (args.app == 'tt')):
        raise ValueError(f'Unexpected Teacher configuration in {path}')
    if switches is not None and any(model.get(k) != v for k, v in switches.items()):
        raise ValueError(f'Unexpected Teacher switches in {path}')
    return state['validation']


def validate_edges(root, cache, meta):
    if meta.get('edge_sequence_features') != EDGE_SEQUENCE_FEATURES:
        raise ValueError('D0–D3 require a shared edge-sequence cache. Use --source fresh.')
    audit = root / 'cache-validation.json'
    if not audit.exists():
        log = root / 'validate.log'
        run_cli(log, 'teacher.validate', cache)
        report = json.loads(log.read_text().splitlines()[-1])
        dump(audit, report)
    report = read(audit)
    if not report['splits_disjoint'] or report['source_windows'] != meta['source_windows']:
        raise ValueError('Edge cache audit failed or the split changed')
    return report['edge_sequence_coverage']['test']


def run_fold(out, source, fold, args, models, *, variants=None):
    root = out / f'fold-{fold}'
    root.mkdir(exist_ok=bool(args.resume))
    is_ob = args.app == 're2ob'
    ratio = EQUAL if is_ob else HOLDOUT
    fusion = args.stage == 'fusion'
    edge = args.stage == 'edge'
    if fusion and source:
        prior = source / f'fold-{fold}'
        split = read(prior / 'split.json')
        prepared = Path(split['prepared'])
        cache = prepared / ('teacher-cache' if is_ob else 'cache')
        if read(cache / 'metadata.json')['source_windows'] != split['source_windows']:
            raise ValueError(f'Window manifest differs from {prior}')
    else:
        prepared, cache = input_paths(source or out, args.app, fold)
    config = f'configs/{args.app}.json'
    if not source and not (cache / 'metadata.json').exists():
        raw = ['--data-root', args.data_root] if args.data_root else []
        split = (['--protocol', 're2ob', '--re2ob-smoke-groups', args.re2ob_smoke_groups] if is_ob else
                 ['--protocol', 'eadro', '--split-policy', 'fault-event', '--event-fold', fold, '--event-ratio', ratio])
        run_cli(root / 'preprocess.log', 'teacher.cli', 'preprocess', '--config', config,
                '--cache', cache, *split, '--limit-per-group', args.limit_per_group,
                '--log-features', 'levels', '--kpi-normalization', 'service-zscore', *raw,
                *(['--edge-sequences'] if edge else []))
    meta, _, _ = check(root, prepared, args.app, fold, args.limit_per_group, ratio, teacher_only=True)
    cfg = meta['config']
    if is_ob and cfg.get('re2ob_smoke_groups', 0) != args.re2ob_smoke_groups:
        raise ValueError('RE2-OB group limit differs from the requested experiment')
    if (cfg['seed'] != 42 or not cfg['bidirectional'] or cfg['window_seconds'] != 10
            or cfg['slice_seconds'] != 1 or cfg['stride_seconds'] != 1):
        raise ValueError('Expected bidirectional seed 42 event windows with 10 one-second slices and unit stride')
    if edge:
        coverage = validate_edges(root, cache, meta)
    if 'A-student' in models:
        nodes = prepared / 'students/nodes'
        if not (nodes / 'metadata.json').exists():
            nodes = root / 'nodes'
            run_cli(root / 'nodes.log', 'student.cli', 'export-nodes', '--cache', cache, '--output', nodes)
        exported = read(nodes / 'metadata.json')
        if exported['source_metadata'] != meta or exported['source_manifest_sha256'] != manifest_hash(cache):
            raise ValueError('Student node cache differs from the Teacher fold')

    common = ['--device', args.device, '--batch-size', args.batch_size]
    for name in models:
        run = root / name
        run.mkdir(exist_ok=bool(args.resume))
        switches = variants[name] if variants is not None else None
        mode = 'concat' if edge or switches is not None else name.split('-')[1]
        width = EDGE_WIDTHS[name] if edge else 0
        student = mode == 'student'
        trained = run
        if source and fusion and not args.retrain_de and name in FUSION_BASELINES:
            trained = prior / name
        elif source and not fusion and name in BASELINES and not args.retrain_ab:
            trained = prepared / BASELINES[name]
        reuse = trained != run
        if args.resume and (run / 'test.seconds').is_file():
            if switches is not None:
                verify_model(trained, mode, meta, args, width, switches)
            print(f'Fold {fold} {name} already evaluated', flush=True)
            continue
        print(f'Fold {fold} {name} ({"reuse" if reuse else "train"})', flush=True)
        if reuse:
            if not fusion:
                previous = read(trained / 'results/evaluation.json')
                if previous['batch_size'] != args.batch_size or previous['source_windows'] != meta['source_windows']:
                    raise ValueError('Baseline batch size or manifest mismatch. Use --retrain-ab.')
            seconds = float((trained / 'train.seconds').read_text().splitlines()[-1])
        else:
            train = ['--epochs', args.epochs, '--output', run / 'model', '--context-localization',
                     '--min-validation-f1', args.min_validation_f1, '--cache', cache, *common]
            if student:
                seconds = run_cli(run / 'train.log', 'student.cli', 'train', *train, '--nodes', nodes,
                                  '--config', 'configs/student_supervised.json')
            else:
                static = ['--static-topology'] if args.app == 'tt' else []
                if switches is not None:
                    train.extend(['--input-clip', switches['input_clip'],
                                  '--node-mlp' if switches['node_mlp'] else '--no-node-mlp',
                                  '--statistical-shortcut' if switches['statistical_shortcut']
                                  else '--no-statistical-shortcut'])
                seconds = run_cli(run / 'train.log', 'teacher.cli', 'train', *train, '--config', config,
                                  '--temporal-encoder', 'gru', '--graph-encoder', 'gatv2', '--seed', 42,
                                  '--edge-gru-hidden', width, '--localization-mode', mode, *static)
        (run / 'train.seconds').write_text(str(seconds))
        val = verify_model(trained, mode, meta, args, width, switches)
        selection = dict(validation_f1=val['f1'], validation_gated_mrr=val['gated_mrr'],
                         reused_checkpoint=reuse, checkpoint=str(trained / 'model/best.pt'))
        if switches is not None:
            selection.update(switches)
        if fusion or edge or switches is not None:
            selection['validation_gated_top1'] = val['gated_top1']
        if edge:
            selection.update(edge_gru_hidden=width, with_calls=coverage['with_calls'],
                             repeated_edge=coverage['repeated_edge'],
                             repeated_edge_rate=coverage['repeated_edge'] / coverage['windows'])
        dump(run / 'selection.json', selection)
        evaluate = (['student.cli', 'evaluate', '--nodes', nodes, *common] if student else
                    ['teacher.cli', 'evaluate', '--cache', cache, '--device', args.device])
        seconds = run_cli(run / 'test.log', *evaluate, '--checkpoint', trained / 'model/best.pt',
                          '--output', run / 'results')
        (run / 'test.seconds').write_text(str(seconds))
    collect(root, prepared, args.app, fold, args.limit_per_group, ratio, models=models, teacher_only=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('app', choices=['tt', 'sn', 're2ob'])
    parser.add_argument('--stage', choices=['original', 'fusion', 'edge'], default='original',
                        help='Original A–E, D/E/F1/F2/F3 fusion, or D-concat with Edge GRU (D0/D2)')
    parser.add_argument('--edge-sweep', action='store_true', help='Include D1 and D3 in the edge experiment')
    parser.add_argument('--source', default='auto', help='Previous comparison root, auto or fresh')
    parser.add_argument('--retrain-ab', action='store_true', help='Reuse caches but train A and B again')
    parser.add_argument('--retrain-de', action='store_true', help='Fusion stage only. Train D and E again')
    parser.add_argument('--resume', type=Path, help='Continue a local/graph comparison with the same arguments')
    parser.add_argument('--folds', nargs='+', type=int, choices=range(1, 6), help='TT/SN only, default all five')
    parser.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--min-validation-f1', type=float, default=.995)
    parser.add_argument('--limit-per-group', type=int, default=0)
    parser.add_argument('--data-root', help='Raw dataset for --source fresh')
    parser.add_argument('--re2ob-smoke-groups', type=int, default=0, help='Limit RE2-OB service/fault pairs')
    args = parser.parse_args()
    fusion = args.stage == 'fusion'
    edge = args.stage == 'edge'
    if args.edge_sweep and not edge:
        parser.error('--edge-sweep requires --stage edge')
    if (args.stage != 'original' and args.retrain_ab) or (not fusion and args.retrain_de):
        parser.error('Use --retrain-ab for the original stage and --retrain-de for fusion')
    if edge and args.source == 'auto':
        args.source = 'fresh'
    if args.app == 're2ob' and args.folds not in (None, [1]):
        parser.error('RE2-OB uses one fixed case-stratified split. Omit --folds.')
    if args.re2ob_smoke_groups < 0 or (args.app != 're2ob' and args.re2ob_smoke_groups):
        parser.error('--re2ob-smoke-groups must be nonnegative and applies only to RE2-OB')
    args.folds = args.folds or ([1] if args.app == 're2ob' else [1, 2, 3, 4, 5])
    if len(set(args.folds)) != len(args.folds) or args.epochs < 1 or args.batch_size < 1 or args.limit_per_group < 0:
        parser.error('Use distinct folds, positive epochs and batch size, and a nonnegative limit')
    if args.data_root and args.source != 'fresh':
        parser.error('--data-root requires --source fresh')
    if not 0 <= args.min_validation_f1 <= 1:
        parser.error('Expected a validation F1 floor in [0, 1]')
    source = fusion_source(args) if fusion and args.source != 'fresh' else source_dir(args)
    Path('artifacts').mkdir(exist_ok=True)
    settings = {k: v for k, v in vars(args).items() if k != 'resume'}
    if not edge:
        settings.pop('edge_sweep')
    if args.stage == 'original':  # Keep original A–E runs resumable.
        settings.pop('stage')
        settings.pop('retrain_de')
    if args.app != 're2ob':
        settings.pop('re2ob_smoke_groups')
    settings['prepared'] = str(source) if source else None
    if args.resume:
        out = args.resume
        previous = read(out / 'settings.json')
        if edge and previous.get('stage') == 'edge':
            # A finished D0/D2 run can be extended in place, never narrowed.
            settings['edge_sweep'] = args.edge_sweep or previous['edge_sweep']
            previous['edge_sweep'] = settings['edge_sweep']
        if previous != settings:
            parser.error('Resume requires the original arguments and source directory')
        if edge and args.edge_sweep:
            dump(out / 'settings.json', settings)
    else:
        label = {'original': 'local-graph', 'fusion': 'fusion', 'edge': 'concat-edge'}[args.stage]
        out = Path(tempfile.mkdtemp(prefix=f'{args.app}-{label}.', dir='artifacts'))
        dump(out / 'settings.json', settings)
    print(f'Local/graph comparison in {out}, inputs from {source or "raw telemetry"}', flush=True)
    models = FUSION_MODELS if fusion else MODELS
    if edge:
        models = edge_models(settings['edge_sweep'])
    for fold in args.folds:
        run_fold(out, source, fold, args, models)
    summary(out, models=models, baseline='D0' if edge else None)


if __name__ == '__main__':
    main()
