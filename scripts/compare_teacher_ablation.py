"""Compare Teacher variants on prepared case folds."""
import argparse
import csv
import tempfile
import time
from contextlib import redirect_stdout
from itertools import product
from pathlib import Path
from statistics import mean

import torch

from scripts.compare_teacher import effects
from scripts.fault_event_report import case_inputs, check, collect, read, summary, write_csv
from scripts.fusion_report import validation_scores
from teacher.cli import checkpoint_score, device_for, evaluate, train
from teacher.data import dump
from teacher.event_split import EQUAL, HOLDOUT
from teacher.training import relative_epoch

APPS = ('re2ob', 'sn', 'tt')
FACTORS = ('relative', 'direction', 'stable')
RANK_FACTORS = ('rank', 'edge')
ABF = {'A': 'local_detection', 'B': 'stats_detection', 'F': 'graph_correction'}
ABF_VARIANTS = ('', 'A', 'B', 'AB', 'F', 'ABF')
RATIO = {'re2ob': EQUAL, 'sn': HOLDOUT, 'tt': HOLDOUT}


def variant(relative, direction, stable):
    return '-'.join(k for k, on in zip(FACTORS, (relative, direction, stable)) if on) or 'D0'


MODELS = {variant(*flags): variant(*flags) for flags in product((False, True), repeat=3)}


def configuration(app, direction, stable, args):
    cfg = read(Path(f'configs/{app}.json'))
    cfg.update(epochs=args.epochs, seed=args.seed, batch_size=args.batch_size, static_topology=app == 'tt',
               min_validation_f1=.995, relative_f1_tolerance=args.tolerance,
               lambda_loc=args.lambda_loc if stable else 1., cosine_lr=stable,
               warmup_epochs=1 if stable else 0, ema_decay=args.ema_decay if stable else 0.)
    cfg['model'].update(temporal_encoder='gru', graph_encoder='gatv2', edge_gru_hidden=0,
                        context_localization=True, localization_mode='concat', input_clip=20.,
                        node_mlp=True, statistical_shortcut=True, direction_aware=direction)
    return cfg


def abf_plan(app, args, active):
    """Build one fixed-selection plan for both the ABF sweep and its seed repeats."""
    if active not in ABF_VARIANTS:
        raise ValueError(f'Unknown ABF variant {active}')
    cfg = configuration(app, True, False, args)
    cfg.pop('relative_f1_tolerance')
    cfg.update(lambda_rank=0., rank_margin=.5, lambda_local=args.lambda_local if 'F' in active else 0.)
    cfg['model'].update(edge_conditioned=False, **{key: flag in active for flag, key in ABF.items()})
    return cfg, {False: 'direction' + ('-' + active if active else '')}


def training_plans(app, args):
    """Each plan maps one training run to the selection policies evaluated on it."""
    if args.study == 'abf':
        for active in ABF_VARIANTS:
            yield abf_plan(app, args, active)
    elif args.study == 'rank-edge':
        for rank, edge in product((False, True), repeat=2):
            name = 'direction' + ('-rank' if rank else '') + ('-edge' if edge else '')
            cfg = configuration(app, True, False, args)
            cfg.pop('relative_f1_tolerance')
            cfg.update(lambda_rank=args.lambda_rank if rank else 0., rank_margin=args.rank_margin)
            cfg['model']['edge_conditioned'] = edge
            yield cfg, {False: name}
    else:
        for direction, stable in product((False, True), repeat=2):
            yield configuration(app, direction, stable, args), {
                rel: variant(rel, direction, stable) for rel in (False, True)}


def inputs(args, app, fold):
    source = args.re2ob_source if app == 're2ob' and args.re2ob_source else args.source
    if not source:
        raise ValueError(f'Missing prepared cache source for {app}')
    prepared = Path(source) / app / f'fold-{fold}'
    cache = case_inputs(prepared, app)[0]
    meta = read(cache / 'metadata.json')
    cfg = meta['config']
    limit = meta['smoke_limit_per_group']
    audit = read(prepared / 'validated.json')
    if (not audit['splits_disjoint'] or audit['source_windows'] != meta['source_windows']
            or cfg['seed'] != 42 or not cfg['bidirectional'] or cfg['window_seconds'] != 10
            or cfg['stride_seconds'] != 1 or cfg['slice_seconds'] != 1
            or (app == 're2ob' and cfg.get('re2ob_fold') != fold)
            or (app != 're2ob' and (cfg.get('event_fold') != fold or cfg.get('event_ratio') != HOLDOUT))
            or bool(limit or cfg.get('re2ob_smoke_groups')) != args.smoke):
        raise ValueError(f'Incompatible cache or smoke setting in {prepared}')
    return prepared, cache, limit, meta


def verify_checkpoint(path, cfg, meta, history, relative):
    state = torch.load(path, map_location='cpu', weights_only=False)
    if relative:
        epoch = relative_epoch(history, cfg['relative_f1_tolerance'])
    else:
        epoch = max(range(len(history)), key=lambda i: checkpoint_score(
            history[i]['validation'], cfg['min_validation_f1']))
    val = history[epoch]['validation']
    if (len(history) != cfg['epochs'] or state['config'] != cfg or state['metadata'] != meta
            or state['selection_policy'] != ('relative' if relative else 'fixed')
            or state['epoch'] != epoch or state['validation'] != val or state['threshold'] != val['threshold']):
        raise ValueError(f'Stale or mismatched validation checkpoint in {path}')
    return epoch, val


def run_training(root, app, cache, meta, cfg, policies, args, device):
    shared = policies[False]
    paired = True in policies
    model = root / 'training' / shared
    marker = model / 'train.seconds'
    print(f'{app} {root.name} {shared}', flush=True)
    if not marker.exists():
        start = time.perf_counter()
        train(argparse.Namespace(cache=cache, output=model, epochs=args.epochs), cfg, device)
        marker.write_text(str(time.perf_counter() - start))
    else:
        print('Reusing completed training', flush=True)
    history = read(model / 'history.json')
    for relative, name in policies.items():
        path = model / ('fixed.pt' if paired and not relative else 'best.pt')
        epoch, val = verify_checkpoint(path, cfg, meta, history, relative)
        run = root / name
        run.mkdir(exist_ok=True)
        (run / 'train.seconds').write_text(marker.read_text())
        selection = dict(seed=args.seed, shared_training=shared, checkpoint=str(path), relative=relative,
                         direction=cfg['model']['direction_aware'], stable=cfg['cosine_lr'],
                         lambda_loc=cfg['lambda_loc'], ema_decay=cfg['ema_decay'], validation_f1=val['f1'],
                         validation_gated_mrr=val['gated_mrr'], validation_gated_top1=val['gated_top1'])
        results = run / 'results'
        if not (run / 'test.seconds').exists():
            if device.type == 'cuda':
                torch.cuda.reset_peak_memory_stats(device)
            start = time.perf_counter()
            with (run / 'test.log').open('w') as log, redirect_stdout(log):
                evaluate(argparse.Namespace(cache=cache, checkpoint=path, output=results,
                                            split='test', top_k=5, ranking_diagnostics=not paired), device)
            (run / 'test.seconds').write_text(str(time.perf_counter() - start))
        report = read(results / 'evaluation.json')
        if (report['checkpoint_epoch'] != epoch or report['threshold'] != val['threshold']
                or report['selection_policy'] != ('relative' if relative else 'fixed')
                or report['seed'] != args.seed or report['batch_size'] != args.batch_size
                or report['device'] != str(device) or report['source_windows'] != meta['source_windows']):
            raise ValueError(f'Incompatible evaluation in {run}')
        if not paired:
            edge = cfg['model']['edge_conditioned']
            if (report['model_config']['edge_conditioned'] != edge or not report['model_config']['direction_aware']
                    or report['lambda_rank'] != cfg['lambda_rank'] or report['rank_margin'] != cfg['rank_margin']):
                raise ValueError(f'Incompatible ranking or edge settings in {run}')
            selection.update(edge_conditioned=edge, lambda_rank=cfg['lambda_rank'],
                             rank_margin=cfg['rank_margin'], **report['ranking_diagnostics'])
        if args.study == 'abf':
            switches = {k: cfg['model'][k] for k in ABF.values()}
            if (any(report['model_config'][k] != enabled for k, enabled in switches.items())
                    or report.get('lambda_local', 0.) != cfg['lambda_local']):
                raise ValueError(f'Incompatible detection or graph correction settings in {run}')
            selection.update(**switches, lambda_local=cfg['lambda_local'],
                             false_positives=report['false_positives'],
                             false_negatives=report['positive'] - round(report['positive'] * report['recall']),
                             correction_fixes=report.get('correction_fixes'),
                             correction_regressions=report.get('correction_regressions'))
        dump(run / 'selection.json', selection)
        print(f"{name}: epoch {epoch+1}, F1 {report['f1']:.5f}, gated Top-1 {report['gated_top1']}", flush=True)


def abf_effects(rows):
    """Use explicit paired contrasts because AF and BF are absent from this design."""
    metrics = ('validation_f1', 'validation_gated_top1', 'validation_gated_mrr',
               'precision', 'recall', 'f1', 'top1', 'gated_top1', 'gated_top3', 'gated_top5',
               'gated_mrr', 'forward_seconds')
    pairs, averages = [], []
    names = ['direction' + ('-' + v if v else '') for v in ABF_VARIANTS]
    comparisons = [('direction', name) for name in names[1:]]
    comparisons += [('direction-A', 'direction-AB'), ('direction-B', 'direction-AB'),
                    ('direction-AB', 'direction-ABF'), ('direction-F', 'direction-ABF')]
    for app in sorted({r['app'] for r in rows}):
        app_rows = [r for r in rows if r['app'] == app]
        for fold in sorted({r['fold'] for r in app_rows}):
            group = [r for r in app_rows if r['fold'] == fold]
            by_name = {r['model']: r for r in group}
            if len(group) != len(names) or set(by_name) != set(names):
                raise ValueError(f'Incomplete or duplicate ABF variants for {app} fold {fold}')
            for before, after in comparisons:
                pair = dict(app=app, fold=fold, off=before, on=after)
                for k in metrics:
                    scale = 1 if k.endswith(('mrr', 'seconds')) else 100
                    pair[k + ('_pp' if scale == 100 else '_delta')] = scale * (
                        float(by_name[after][k]) - float(by_name[before][k]))
                pairs.append(pair)
        for before, after in comparisons:
            group = [p for p in pairs if (p['app'], p['off'], p['on']) == (app, before, after)]
            averages.append(dict(app=app, off=before, on=after, folds=len(group),
                                 **{k: mean(p[k] for p in group) for k in group[0] if k.endswith(('_pp', '_delta'))}))
    return pairs, averages


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('app', choices=(*APPS, 'all'))
    parser.add_argument('--study', choices=['original', 'rank-edge', 'abf'], default='original',
                        help='abf compares Direction, A, B, AB, F and ABF with fixed selection')
    parser.add_argument('--lambda-local', type=float, help='Auxiliary CE for F and ABF (default 0.3)')
    parser.add_argument('--lambda-rank', type=float, help='Ranking weight when enabled (default 0.5)')
    parser.add_argument('--rank-margin', type=float, help='Positive logit margin (default 0.5)')
    parser.add_argument('--source', help='Root of a prepared case comparison with app/fold-N directories')
    parser.add_argument('--re2ob-source', help='Override source for the three-fold RE2-OB run')
    parser.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--seed', type=int, default=42, help='Training seed only. Case assignment stays at 42.')
    parser.add_argument('--tolerance', type=float, default=.005)
    parser.add_argument('--lambda-loc', type=float, default=2., help='Localization weight for stable runs')
    parser.add_argument('--ema-decay', type=float, default=.99, help='EMA decay for stable runs')
    parser.add_argument('--smoke', action='store_true', help='Use fold 1 of reduced caches only')
    parser.add_argument('--resume', type=Path, help='Repeat with the same arguments and the printed run root')
    args = parser.parse_args()
    if (args.epochs < 2 or args.batch_size < 1 or not 0 <= args.tolerance <= 1
            or not 0 <= args.ema_decay < 1 or not 0 < args.lambda_loc < float('inf')
            or not 0 <= args.seed < 2**32):
        parser.error('Check epochs (at least 2), batch size, tolerance, decay, localization weight and seed')
    abf = args.study == 'abf'
    if abf:
        args.lambda_local = .3 if args.lambda_local is None else args.lambda_local
        if not 0 < args.lambda_local < float('inf'):
            parser.error('Expected a finite positive --lambda-local')
    elif args.lambda_local is not None:
        parser.error('--lambda-local requires --study abf')
    ranking = args.study == 'rank-edge'
    if not ranking and (args.lambda_rank is not None or args.rank_margin is not None):
        parser.error('Ranking options require --study rank-edge')
    if ranking:
        args.lambda_rank = .5 if args.lambda_rank is None else args.lambda_rank
        args.rank_margin = .5 if args.rank_margin is None else args.rank_margin
        if not all(0 < v < float('inf') for v in (args.lambda_rank, args.rank_margin)):
            parser.error('Ranking weight and margin must be finite and positive')
    apps = APPS if args.app == 'all' else (args.app,)
    models = {name: name for _, policies in training_plans(apps[0], args) for name in policies.values()}
    device = device_for(args.device)
    args.device = str(device)
    folds = {a: [1] if args.smoke else list(range(1, 4 if a == 're2ob' else 6)) for a in apps}
    # Audit all sources before committing to any expensive training.
    sources = {(a, f): inputs(args, a, f) for a in apps for f in folds[a]}
    settings = {k: v for k, v in vars(args).items() if k != 'resume'}
    if not abf:
        settings.pop('lambda_local')
    else:
        settings.update(lambda_loc=1., ema_decay=0., lambda_rank=0., rank_margin=.5, tolerance=None)
    if not ranking and not abf:
        for key in ('study', 'lambda_rank', 'rank_margin'):
            settings.pop(key)  # Support resuming runs created before the rank-edge study.
    settings.update(folds=folds, source_windows={f'{a}/{f}': v[3]['source_windows'] for (a, f), v in sources.items()})
    if args.resume:
        out = args.resume.resolve()
        if read(out / 'settings.json') != settings:
            parser.error('Resume requires the same arguments and window manifests')
    else:
        Path('artifacts').mkdir(exist_ok=True)
        study = {'original': 'teacher-ablation', 'rank-edge': 'teacher-rank-edge', 'abf': 'teacher-abf'}[args.study]
        out = Path(tempfile.mkdtemp(prefix=f'{args.app}-{study}.', dir='artifacts')).resolve()
        dump(out / 'settings.json', settings)
    print(f'Teacher ablation in {out}', flush=True)
    for (app, fold), (prepared, cache, limit, meta) in sources.items():
        root = out / app / f'fold-{fold}'
        root.mkdir(parents=True, exist_ok=True)
        check(root, prepared, app, fold, limit, RATIO[app], teacher_only=True)
    rows, summaries = [], []
    for app in apps:
        folder = out / app
        for fold in folds[app]:
            prepared, cache, limit, meta = sources[app, fold]
            root = folder / f'fold-{fold}'
            for cfg, policies in training_plans(app, args):
                run_training(root, app, cache, meta, cfg, policies, args, device)
            collect(root, prepared, app, fold, limit, RATIO[app], models=models, teacher_only=True)
        summary(folder, models=models, baseline='direction' if ranking or abf else 'D0')
        with (folder / 'comparison.csv').open() as stream:
            rows.extend(csv.DictReader(stream))
        with (folder / 'summary.csv').open() as stream:
            summaries.extend(dict(app=app, **row) for row in csv.DictReader(stream))
        write_csv(out / 'comparison.csv', rows)
        write_csv(out / 'summary.csv', summaries)
        if abf:
            pairs, averages = abf_effects(rows)
        else:
            pairs, averages = effects(rows, factors=RANK_FACTORS if ranking else FACTORS,
                                      prefix='direction' if ranking else None)
        write_csv(out / 'paired_effects.csv', pairs)
        write_csv(out / ('contrast_means.csv' if abf else 'main_effects.csv'), averages)
    scores = validation_scores({a: out / a for a in apps}, folds, models)
    write_csv(out / 'validation.csv', scores)
    print(f'All comparisons completed in {out}')


if __name__ == '__main__':
    main()
