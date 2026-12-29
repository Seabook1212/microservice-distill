"""Full factorial comparison of three D0 Teacher improvements on case splits."""
import argparse
import csv
import tempfile
from itertools import combinations
from pathlib import Path
from statistics import mean

from scripts.compare_local_graph import run_fold
from scripts.fault_event_report import read, summary, write_csv
from scripts.fusion_report import FOLDS, validation_table
from teacher.cli import device_for
from teacher.data import dump

FACTORS = ('clip', 'mlp', 'stats')
APPS = ('re2ob', 'sn', 'tt')
STAGE = 'teacher-enhancements'


def variants(bound):
    result = {}
    for size in range(len(FACTORS) + 1):
        for active in combinations(FACTORS, size):
            result['-'.join(active) or 'D0'] = dict(
                input_clip=bound if 'clip' in active else 0.,
                node_mlp='mlp' in active, statistical_shortcut='stats' in active)
    return result


def effects(rows, factors=FACTORS, *, prefix=None):
    """Toggle one factor within a fold, holding the other switches fixed."""
    metrics = ('validation_gated_top1', 'validation_f1', 'f1', 'top1', 'gated_top1', 'gated_top5',
               'gated_mrr', 'forward_seconds')
    labels = {('-'.join((prefix, *active) if prefix else active) or 'D0'): frozenset(active)
              for n in range(len(factors) + 1) for active in combinations(factors, n)}
    pairs = []
    for app, fold in sorted({(r['app'], r['fold']) for r in rows}):
        group = [r for r in rows if (r['app'], r['fold']) == (app, fold)]
        if sorted(r['model'] for r in group) != sorted(labels):
            raise ValueError(f'Incomplete or duplicate variants for {app} fold {fold}')
        by_set = {labels[r['model']]: r for r in group}
        for factor in factors:
            for active, before in by_set.items():
                if factor in active:
                    continue
                after = by_set[active | {factor}]
                pair = dict(app=app, fold=fold, factor=factor, off=before['model'], on=after['model'])
                for metric in metrics:
                    scale = 1 if metric in ('gated_mrr', 'forward_seconds') else 100
                    key = metric + ('_pp' if scale == 100 else '_delta')
                    pair[key] = scale * (float(after[metric]) - float(before[metric]))
                pairs.append(pair)
    averages = []
    for app, factor in sorted({(p['app'], p['factor']) for p in pairs}):
        group = [p for p in pairs if (p['app'], p['factor']) == (app, factor)]
        averages.append(dict(app=app, factor=factor, pairs=len(group),
                             **{k: mean(p[k] for p in group) for k in group[0] if k.endswith(('_pp', '_delta'))}))
    return pairs, averages


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('app', choices=(*APPS, 'all'))
    parser.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--clip-bound', type=float, default=20.)
    parser.add_argument('--folds', nargs='+', type=int, choices=range(1, 6))
    parser.add_argument('--limit-per-group', type=int, default=0)
    parser.add_argument('--re2ob-smoke-groups', type=int, default=0)
    source = parser.add_mutually_exclusive_group()
    source.add_argument('--data-root', help='Raw export or common parent for all three exports')
    source.add_argument('--source', help='Root of a previous scripts.compare_cases run (contains app folders)')
    parser.add_argument('--resume', type=Path, help='Run root, with the original arguments')
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or not 0 < args.clip_bound < float('inf'):
        parser.error('Use positive epochs, batch size and a finite positive clip bound')
    if min(args.limit_per_group, args.re2ob_smoke_groups) < 0 or (args.re2ob_smoke_groups and args.app in ('tt', 'sn')):
        parser.error('Use nonnegative limits and reserve --re2ob-smoke-groups for RE2-OB')
    if args.app == 're2ob' and args.folds not in (None, [1]):
        parser.error('RE2-OB has one fixed split')
    args.folds = args.folds or ([1] if args.app == 're2ob' else list(range(1, 6)))
    if len(set(args.folds)) != len(args.folds):
        parser.error('Choose distinct folds')
    try:
        args.device = str(device_for(args.device))
    except RuntimeError as exc:
        parser.error(str(exc))
    args.stage = STAGE
    args.min_validation_f1 = .995
    switches = variants(args.clip_bound)
    models = {name: name for name in switches}
    apps = APPS if args.app == 'all' else [args.app]
    settings = {k: v for k, v in vars(args).items() if k != 'resume'}
    settings['variants'] = switches
    if args.resume:
        out = args.resume
        if read(out / 'settings.json') != settings:
            parser.error('Resume requires the original settings')
    else:
        Path('artifacts').mkdir(exist_ok=True)
        out = Path(tempfile.mkdtemp(prefix=f'{args.app}-{STAGE}.', dir='artifacts'))
        dump(out / 'settings.json', settings)
    print(f'Teacher comparison in {out}', flush=True)
    rows, summaries = [], []
    for app in apps:
        directory = out / app
        directory.mkdir(exist_ok=True)
        local = argparse.Namespace(**vars(args))
        local.app = app
        if app == 're2ob':
            local.folds = [1]
        else:
            local.re2ob_smoke_groups = 0
        if args.data_root and args.app == 'all':
            local.data_root = str(Path(args.data_root) / Path(read(Path(f'configs/{app}.json'))['data_root']).name)
        prepared = Path(args.source) / app if args.source else None
        if prepared and app == 're2ob':
            prepared = prepared / 'fold-1'
        dump(directory / 'settings.json', {k: v for k, v in vars(local).items() if k != 'resume'})
        for fold in local.folds:
            print(f'{app} fold {fold}', flush=True)
            run_fold(directory, prepared, fold, local, models, variants=switches)
        summary(directory, models=models, baseline='D0')
        with (directory / 'comparison.csv').open() as stream:
            rows.extend(csv.DictReader(stream))
        with (directory / 'summary.csv').open() as stream:
            summaries.extend(dict(app=app, **row) for row in csv.DictReader(stream))
    write_csv(out / 'comparison.csv', rows)
    write_csv(out / 'summary.csv', summaries)
    pairs, averages = effects(rows)
    write_csv(out / 'paired_effects.csv', pairs)
    write_csv(out / 'main_effects.csv', averages)
    if (args.app == 'all' and sorted(args.folds) == FOLDS['tt']
            and not args.limit_per_group and not args.re2ob_smoke_groups):
        _, ranking = validation_table([out / app for app in apps], stage=STAGE, models=models)
        write_csv(out / 'validation.csv', ranking)
        print('Best by equal-app validation gated Top-1:', ranking[0]['model'])
    print(f'Results in {out}')


if __name__ == '__main__':
    main()
