"""Compare Teacher fusion designs or Edge GRU widths using only validation metrics."""
import argparse
import tempfile
from pathlib import Path
from statistics import mean, stdev

from scripts.compare_local_graph import FUSION_MODELS, edge_models
from scripts.fault_event_report import read, write_csv

FOLDS = {'sn': [1, 2, 3, 4, 5], 'tt': [1, 2, 3, 4, 5], 're2ob': [1]}
METRICS = ('validation_gated_top1', 'validation_gated_mrr', 'validation_f1')


def validation_table(paths, *, stage='fusion', edge_sweep=False, models=None):
    if models is None:
        models = edge_models(edge_sweep) if stage == 'edge' else FUSION_MODELS
    runs = {}
    protocols = set()
    for app, folds in FOLDS.items():
        matches = []
        for path in paths:
            if not (path / 'settings.json').is_file():
                continue
            cfg = read(path / 'settings.json')
            if (cfg.get('stage') != stage or cfg['app'] != app or sorted(cfg['folds']) != folds
                    or cfg['limit_per_group'] or cfg.get('re2ob_smoke_groups')):
                continue
            if all((path / f'fold-{fold}' / model / 'selection.json').is_file()
                   for fold in folds for model in models):
                matches.append(path)
                protocols.add((cfg['epochs'], cfg['batch_size'], cfg['min_validation_f1'], cfg.get('clip_bound')))
        if len(matches) != 1:
            raise ValueError(f'Expected one full {app} {stage} run. Found {matches}. Specify three run directories.')
        runs[app] = matches[0]
    if len(protocols) != 1:
        raise ValueError('Training epochs, batch size, validation F1 floor and clip bound must match across applications')

    return runs, validation_scores(runs, FOLDS, models)


def validation_scores(runs, folds, models):
    """Read validation selections only, weighting each application equally."""
    rows = []
    for model in models:
        row = dict(model=model)
        for app, path in runs.items():
            values = [read(path / f'fold-{fold}' / model / 'selection.json') for fold in folds[app]]
            for metric in METRICS:
                scores = [v[metric] for v in values]
                if any(s is None or not 0 <= s <= 1 for s in scores):
                    raise ValueError(f'Invalid {metric} for {app} {model}')
                row[f'{app}_{metric}'] = mean(scores)
                row[f'{app}_{metric}_std'] = stdev(scores) if len(scores) > 1 else None
        for metric in METRICS:
            per_app = [row[f'{app}_{metric}'] for app in runs]
            row[f'macro_{metric}'] = mean(per_app)
            row[f'worst_app_{metric}'] = min(per_app)
        rows.append(row)
    rows.sort(key=lambda r: tuple(r[f'macro_{k}'] for k in METRICS), reverse=True)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('runs', type=Path, nargs='*', help='One full run directory per application')
    parser.add_argument('--stage', choices=['fusion', 'edge'], default='fusion')
    parser.add_argument('--edge-sweep', action='store_true', help='Compare D0–D3 instead of D0/D2')
    args = parser.parse_args()
    if args.runs and len(args.runs) != 3:
        parser.error('Pass exactly three directories or omit them to discover full runs')
    if args.edge_sweep and args.stage != 'edge':
        parser.error('--edge-sweep requires --stage edge')
    label = 'concat-edge' if args.stage == 'edge' else 'fusion'
    runs, rows = validation_table(args.runs or sorted(Path('artifacts').glob(f'*-{label}.*')),
                                  stage=args.stage, edge_sweep=args.edge_sweep)
    out = Path(tempfile.mkdtemp(prefix=f'{label}-validation.', dir='artifacts'))
    write_csv(out / 'inputs.csv', [dict(app=app, directory=path) for app, path in runs.items()])
    write_csv(out / 'validation.csv', rows)
    print('Validation only (equal application weights)')
    for row in rows:
        print(f"{row['model']:18} gated Top-1 {row['macro_validation_gated_top1']:.3%}  "
              f"worst app {row['worst_app_validation_gated_top1']:.3%}  "
              f"gated MRR {row['macro_validation_gated_mrr']:.5f}  F1 {row['macro_validation_f1']:.3%}")
    print(f"Exploratory comparison in {out / 'validation.csv'}")


if __name__ == '__main__':
    main()
