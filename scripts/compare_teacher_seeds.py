"""Paired training-seed repeats of Direction and Direction + A+B on fixed case folds."""
import argparse
import csv
import math
import tempfile
from pathlib import Path
from statistics import mean, stdev

from scripts import compare_teacher_ablation as ablation
from scripts.fault_event_report import DETECTION, RANKING, check, collect, read, summary, write_csv
from scripts.fusion_report import METRICS as VALIDATION
from teacher.cli import device_for
from teacher.data import dump

BASE, AB = 'direction', 'direction-AB'
MODELS = (BASE, AB)
METRICS = (*VALIDATION, *DETECTION, *RANKING, 'forward_seconds', 'train_seconds', 'test_seconds')


def delta_scale(key):
    return 1 if key.endswith(('mrr', 'seconds')) else 100


def differences(pair):
    """Return AB minus Direction. Rates use percentage points, MRR and seconds stay raw."""
    result = {}
    for key in METRICS:
        scale = delta_scale(key)
        delta = float(pair[AB][key]) - float(pair[BASE][key])
        result[key + ('_pp' if scale == 100 else '_delta')] = delta * scale
    return result


def aggregate(rows, folds, seeds, reused_seed=None):
    """Average folds within each seed, then give datasets equal weight within each seed."""
    if len(seeds) < 2 or len(set(seeds)) != len(seeds) or (reused_seed is not None and reused_seed not in seeds):
        raise ValueError('Expected distinct training seeds including any reused seed')
    indexed, windows = {}, {}
    for row in rows:
        app, fold, seed = row['app'], int(row['fold']), int(row['seed'])
        key = (app, fold, seed, row['model'])
        if (key in indexed or fold not in folds.get(app, ()) or seed not in seeds
                or row['model'] not in MODELS):
            raise ValueError(f'Duplicate or unexpected run {key}')
        if windows.setdefault((app, fold), row['source_windows']) != row['source_windows']:
            raise ValueError(f'Case split changed for {app} fold {fold}')
        if not all(math.isfinite(float(row[k])) for k in METRICS):
            raise ValueError(f'Nonfinite metric in {key}')
        indexed[key] = row

    paired, per_seed, effects = [], [], []
    for seed in seeds:
        by_app = {}
        for app, numbers in folds.items():
            scores = {m: [] for m in MODELS}
            for fold in numbers:
                try:
                    pair = {m: indexed[app, fold, seed, m] for m in MODELS}
                except KeyError as exc:
                    raise ValueError(f'Missing run {exc}') from exc
                paired.append(dict(app=app, fold=fold, seed=seed, reused=seed == reused_seed,
                                   source_windows=windows[app, fold], **differences(pair)))
                for m in MODELS:
                    scores[m].append(pair[m])
            by_app[app] = {m: {k: mean(float(r[k]) for r in scores[m]) for k in METRICS} for m in MODELS}
        if len(folds) > 1:
            by_app['macro'] = {m: {k: mean(by_app[a][m][k] for a in folds) for k in METRICS} for m in MODELS}
        for app, pair in by_app.items():
            for m in MODELS:
                per_seed.append(dict(app=app, seed=seed, reused=seed == reused_seed, model=m, **pair[m]))
            effects.append(dict(app=app, seed=seed, reused=seed == reused_seed, **differences(pair)))

    # An earlier screening seed can bias the comparison. Report fresh repeats separately.
    stability = []
    datasets = [*folds, 'macro'] if len(folds) > 1 else list(folds)
    for scope in (('all', 'fresh') if reused_seed is not None else ('all',)):
        for app in datasets:
            group = [r for r in per_seed if r['app'] == app and (scope == 'all' or not r['reused'])]
            for k in METRICS:
                before, after = [[r[k] for r in group if r['model'] == m] for m in MODELS]
                scale = delta_scale(k)
                delta = [(y - x) * scale for x, y in zip(before, after, strict=True)]
                stability.append(dict(scope=scope, app=app, metric=k, seeds=len(delta),
                    direction_mean=mean(before), direction_sd=stdev(before) if len(before) > 1 else None,
                    ab_mean=mean(after), ab_sd=stdev(after) if len(after) > 1 else None,
                    delta_unit='pp' if scale == 100 else 'raw', delta_mean=mean(delta),
                    delta_sd=stdev(delta) if len(delta) > 1 else None, delta_min=min(delta), delta_max=max(delta),
                    positive=sum(x > 0 for x in delta), tied=delta.count(0), negative=sum(x < 0 for x in delta)))
    return paired, per_seed, effects, stability


def verify_reuse(root, plans, meta, device):
    """Validate the original fixed checkpoints and evaluations without writing to that run."""
    for name, cfg in plans.items():
        model, run = root / 'training' / name, root / name
        path = model / 'best.pt'
        epoch, val = ablation.verify_checkpoint(path, cfg, meta, read(model / 'history.json'), False)
        report = read(run / 'results/evaluation.json')
        selection = read(run / 'selection.json')
        if (report['seed'] != cfg['seed'] or report['batch_size'] != cfg['batch_size']
                or report['source_windows'] != meta['source_windows'] or report['device'] != device
                or report['checkpoint_epoch'] != epoch or report['threshold'] != val['threshold']
                or report['selection_policy'] != 'fixed' or selection['seed'] != cfg['seed']
                or selection['shared_training'] != name or Path(selection['checkpoint']).resolve() != path.resolve()
                or any(selection[k] != val[k.removeprefix('validation_')] for k in VALIDATION)
                or any(report['model_config'].get(k) != v for k, v in cfg['model'].items())):
            raise ValueError(f'Mismatched prior ABF evaluation in {run}')


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('app', choices=(*ablation.APPS, 'all'))
    p.add_argument('--source', type=Path, required=True, help='Prepared case comparison')
    p.add_argument('--re2ob-source', type=Path, help='Override for RE2-OB rotation')
    p.add_argument('--seeds', type=int, nargs='+', default=[42, 123, 2026])
    p.add_argument('--reuse-abf', type=Path, help='Reuse both variants for one matching seed from an ABF sweep')
    p.add_argument('--epochs', type=int, default=20)
    p.add_argument('--batch-size', type=int, default=16)
    p.add_argument('--device', choices=['cpu', 'cuda', 'auto'], default='auto')
    p.add_argument('--smoke', action='store_true', help='Use reduced fold 1 for each dataset')
    p.add_argument('--check-only', action='store_true', help='Audit inputs without starting training')
    p.add_argument('--resume', type=Path)
    args = p.parse_args()
    if len(args.seeds) < 2 or len(set(args.seeds)) != len(args.seeds) or any(
            not 0 <= seed < 2**32 for seed in args.seeds):
        p.error('Provide at least two distinct training seeds in [0, 2**32)')
    if args.epochs < 2 or args.batch_size < 1:
        p.error('Expected at least two epochs and a positive batch size')
    for key in ('source', 're2ob_source', 'reuse_abf', 'resume'):
        if getattr(args, key):
            setattr(args, key, getattr(args, key).resolve())
    return args


def main():
    args = parse_args()
    apps = ablation.APPS if args.app == 'all' else (args.app,)
    folds = {a: [1] if args.smoke else list(range(1, 4 if a == 're2ob' else 6)) for a in apps}
    device = args.device if args.check_only and args.device != 'auto' else device_for(args.device)
    previous = read(args.reuse_abf / 'settings.json') if args.reuse_abf else None
    reused = previous['seed'] if previous is not None else None
    if previous is not None and (previous.get('study') != 'abf' or previous['smoke'] != args.smoke
            or reused not in args.seeds or previous['device'] != str(device)
            or any(previous['folds'].get(a) != folds[a] for a in apps)):
        raise ValueError('Prior ABF run must match a requested seed, dataset folds, smoke setting and device')

    def options(seed):
        return argparse.Namespace(study='abf', seed=seed, epochs=args.epochs, batch_size=args.batch_size,
                                  tolerance=None, lambda_local=0.)

    plans = {}
    for app in apps:
        for seed in args.seeds:
            plans[app, seed] = {}
            for active in ('', 'AB'):
                cfg, policies = ablation.abf_plan(app, options(seed), active)
                plans[app, seed][policies[False]] = cfg

    sources, manifests = {}, {}
    for app in apps:
        for fold in folds[app]:
            source = sources[app, fold] = ablation.inputs(args, app, fold)
            prepared, _, limit, meta = source
            manifests[f'{app}/{fold}'] = meta['source_windows']
            with tempfile.TemporaryDirectory() as tmp:
                if previous is None:
                    check(Path(tmp), prepared, app, fold, limit, ablation.RATIO[app], teacher_only=True)
                else:
                    old = args.reuse_abf / app / f'fold-{fold}'
                    if previous['source_windows'][f'{app}/{fold}'] != meta['source_windows']:
                        raise ValueError(f'Incompatible prior manifest for {old}')
                    verify_reuse(old, plans[app, reused], meta, str(device))
                    collect(Path(tmp), prepared, app, fold, limit, ablation.RATIO[app],
                            models={m: old / m for m in MODELS}, teacher_only=True)
            print(f'Checked {app} fold {fold}', flush=True)
    total = len(sources) * len(MODELS) * len(args.seeds)
    count = len(sources) * len(MODELS) if previous else 0
    print(f'{total} evaluations, {count} from prior ABF, {total - count} scheduled before resume', flush=True)
    settings = dict(app=args.app, study='direction-ab-seeds', split_seed=42, seeds=args.seeds,
                    device=str(device), epochs=args.epochs, batch_size=args.batch_size, smoke=args.smoke,
                    source=str(args.source), re2ob_source=str(args.re2ob_source) if args.re2ob_source else None,
                    reuse_abf=str(args.reuse_abf) if args.reuse_abf else None, reused_seed=reused,
                    folds=folds, source_windows=manifests, configs={f'{a}/{s}': v for (a, s), v in plans.items()})
    if args.resume and read(args.resume / 'settings.json') != settings:
        raise ValueError('Resume requires the original seeds, data, reference and training settings')
    if args.check_only:
        return
    Path('artifacts').mkdir(exist_ok=True)
    out = args.resume or Path(tempfile.mkdtemp(prefix=f'{args.app}-teacher-seeds.', dir='artifacts')).resolve()
    if not args.resume:
        dump(out / 'settings.json', settings)
    print(f'Teacher seed comparison in {out}', flush=True)
    rows, completed = [], {}
    for app in apps:
        for seed in args.seeds:
            folder = out / f'seed-{seed}' / app
            for fold in folds[app]:
                prepared, cache, limit, meta = sources[app, fold]
                root = folder / f'fold-{fold}'
                root.mkdir(parents=True, exist_ok=True)
                print(f'{app} seed {seed} fold {fold}', flush=True)
                if seed == reused:
                    runs = {m: args.reuse_abf / app / root.name / m for m in MODELS}
                else:
                    runs = {m: root / m for m in MODELS}
                    for name, cfg in plans[app, seed].items():
                        ablation.run_training(root, app, cache, meta, cfg, {False: name}, options(seed), device)
                collect(root, prepared, app, fold, limit, ablation.RATIO[app], models=runs, teacher_only=True)
                with (root / 'comparison.csv').open() as stream:
                    rows.extend(dict(r, reused=seed == reused) for r in csv.DictReader(stream))
                write_csv(out / 'comparison.csv', rows)
                print(f'Completed {len(rows)}/{total} evaluations including reused results', flush=True)
            summary(folder, models=MODELS, baseline=BASE)
        completed[app] = folds[app]
        reports = aggregate(rows, completed, args.seeds, reused)
        for filename, report in zip(('paired_folds', 'seed_summary', 'seed_deltas', 'stability'), reports, strict=True):
            write_csv(out / f'{filename}.csv', report)
        for row in reports[-1]:
            if row['app'] == app and row['metric'] == 'gated_top1':
                print(f"{app} {row['scope']} Gated Top-1 delta {row['delta_mean']:+.3f} pp across "
                      f"{row['seeds']} seeds", flush=True)
    print(f'All comparisons completed in {out}', flush=True)


if __name__ == '__main__':
    main()
