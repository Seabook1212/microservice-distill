"""Validate shared inputs and collect the TT/SN fault-event comparison."""
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, stdev

from art.data import PrefixGraphs
from teacher.data import dump, window_identity
from teacher.event_split import EQUAL, FOLDS, POLICY, STRATEGY, audit_events

MODELS = {'teacher': 'teacher', 'student-supervised': 'students/supervised',
          'student-distilled': 'students/lcr', 'eadro': 'eadro', 'modify': 'modify',
          'art': 'art', 'star': 'star', 'oredge': 'oredge'}
DETECTION = ('precision', 'recall', 'f1', 'pr_auc_ap', 'event_recall')
RANKING = ('top1', 'top3', 'top5', 'mrr', 'gated_top1', 'gated_top3', 'gated_top5', 'gated_mrr')


def read(path):
    return json.loads(path.read_text())


def write_csv(path, rows):
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def check(root, prepared, app, fold, limit, ratio=EQUAL):
    cache = prepared / 'cache'
    meta = read(cache / 'metadata.json')
    cfg = meta['config']
    if (cfg['app'] != app.upper() or cfg.get('split_strategy') != STRATEGY
            or cfg['event_fold'] != fold or cfg.get('event_ratio', EQUAL) != ratio
            or meta['smoke_limit_per_group'] != limit
            or cfg['kpi_normalization'] != 'service-zscore' or cfg['log_features'] != 'levels'):
        raise ValueError('Expected the requested fault-event fold, feature settings and window limit')
    rows = read(cache / 'manifest.json')
    inputs = prepared / 'modalities'
    other = read(inputs / 'metadata.json')
    digest = window_identity(rows)
    if (other['split_policy'] != POLICY or other['services'] != meta['services']
            or other['config']['event_fold'] != fold or other['config'].get('event_ratio', EQUAL) != ratio
            or other['event_assignments'] != meta['event_assignments']
            or other['source_windows'] != digest or meta['source_windows'] != digest
            or window_identity(read(inputs / 'manifest.json')) != digest
            or PrefixGraphs(cache, prepared / 'graphs').meta['source_windows'] != digest):
        raise ValueError('Mismatched Teacher, modality or forecast graph cache')
    groups = defaultdict(list)
    for row in rows:
        groups[row['run']].append(row)
    events = meta['event_assignments']
    audit = audit_events(groups, events, meta['services'], ratio)
    counts = audit['windows_per_event']
    write_csv(root / 'events.csv', [dict(event_id=k, **e, windows=counts[k],
                                         mapped=e['service'] in meta['services']) for k, e in events.items()])
    dump(root / 'split.json', dict(app=app, fold=fold, event_ratio=ratio, split_seed=cfg['seed'], prepared=str(prepared),
                                   source_windows=digest, smoke_limit_per_group=limit, audit=audit,
                                   splits=read(cache / 'audit.json')['summary']))
    return meta, [r for r in rows if r['split'] == 'test']


def event_results(model, rows, predictions, meta):
    by_event = defaultdict(list)
    for row, pred in zip(rows, predictions, strict=True):
        if (pred['window_id'] != f"{row['run']}:{row['end']:.3f}" or pred['y'] != row['y']
                or (model != 'oredge' and pred['target'] != row['target'])):
            raise ValueError(f'Prediction order or label mismatch for {model}')
        if not row['y']:
            continue
        rank = None
        if row['target'] >= 0 and model != 'oredge':
            rank = pred['ranking'].index(meta['services'][row['target']]) + 1
        by_event[row['event_ids'][0]].append((pred['alert'], rank))
    result = []
    for key, items in by_event.items():
        mapped = items[0][1] is not None
        result.append(dict(model=model, event_id=key, **meta['event_assignments'][key],
                           windows=len(items), detected=any(a for a, _ in items),
                           window_recall=mean(a for a, _ in items),
                           gated_top1=mean(a and r == 1 for a, r in items) if mapped else None,
                           gated_mrr=mean(a / r for a, r in items) if mapped else None))
    return result


def collect(root, prepared, app, fold, limit, ratio=EQUAL):
    meta, test = check(root, prepared, app, fold, limit, ratio)
    expected = dict(source_windows=meta['source_windows'], windows=len(test),
                    positive=sum(r['y'] for r in test), smoke_limit_per_group=limit,
                    independent_events=len({e for r in test for e in r['event_ids']}))
    valid = sum(r['target'] >= 0 for r in test)
    results, details = [], []
    for name, folder in MODELS.items():
        run = root / folder
        report = read(run / 'results/evaluation.json')
        if name == 'teacher':
            expected.update(device=report['device'], batch_size=report['batch_size'])
        if any(report[k] != v for k, v in expected.items()):
            raise ValueError(f'Mismatched test windows or settings for {name}')
        if name != 'oredge' and report['localization_denominator'] != valid:
            raise ValueError(f'Localization denominator mismatch for {name}')
        events = event_results(name, test, read(run / 'results/predictions.json'), meta)
        details.extend(events)
        if sum(e['detected'] for e in events) != report['detected_events']:
            raise ValueError(f'Event recall mismatch for {name}')
        epoch = report['epoch'] if 'epoch' in report else report['checkpoint_epoch'] + 1
        results.append(dict(app=app, fold=fold, event_ratio=ratio, model=name, selected_epoch=epoch, **expected,
                            localization_denominator=report.get('localization_denominator'),
                            threshold=report['threshold'], detected_events=report['detected_events'],
                            **{k: report[k] for k in DETECTION},
                            **{k: report[k] if name != 'oredge' else None for k in RANKING},
                            parameters=report['parameters'], forward_seconds=report['forward_seconds'],
                            train_seconds=float((run / 'train.seconds').read_text().splitlines()[-1]),
                            test_seconds=float((run / 'test.seconds').read_text().splitlines()[-1])))
    write_csv(root / 'event_results.csv', details)
    write_csv(root / 'comparison.csv', results)


def summarize_faults(out, groups, ratio):
    """Give each injection one vote, including when test folds have different sizes."""
    results = []
    for (model, fault), events in sorted(groups.items()):
        valid = [r for r in events if r['gated_top1']]
        results.append(dict(model=model, event_ratio=ratio, fault=fault, events=len(events),
                            event_recall=mean(r['detected'] == 'True' for r in events),
                            mean_window_recall=mean(float(r['window_recall']) for r in events),
                            localization_events=len(valid) if model != 'oredge' else None,
                            gated_top1=mean(float(r['gated_top1']) for r in valid) if valid else None,
                            gated_mrr=mean(float(r['gated_mrr']) for r in valid) if valid else None))
    write_csv(out / 'fault_summary.csv', results)


def summary(out):
    rows, tested, catalog = [], set(), None
    groups = defaultdict(list)
    folds = sorted(out.glob('fold-*'))
    if not folds:
        raise ValueError('No completed folds')
    for root in folds:
        with (root / 'comparison.csv').open() as stream:
            results = list(csv.DictReader(stream))
        if sorted(r['model'] for r in results) != sorted(MODELS):
            raise ValueError('Expected one result per model in every fold')
        rows.extend(results)
        with (root / 'events.csv').open() as stream:
            assignments = {r['event_id']: r['split'] for r in csv.DictReader(stream)}
        if catalog is None:
            catalog = set(assignments)
        elif catalog != assignments.keys():
            raise ValueError('Event catalogs differ across folds')
        current = {k for k, split in assignments.items() if split == 'test'}
        if current & tested:
            raise ValueError('Fault event tested in multiple folds')
        tested.update(current)
        with (root / 'event_results.csv').open() as stream:
            details = list(csv.DictReader(stream))
        expected = Counter((m, event) for m in MODELS for event in current)
        if Counter((r['model'], r['event_id']) for r in details) != expected:
            raise ValueError(f'Expected one result per test event per model in {root}')
        for row in details:
            groups[row['model'], row['fault']].append(row)
            groups[row['model'], 'all'].append(row)
    ratios = {r.get('event_ratio', EQUAL) for r in rows}
    if len(ratios) != 1:
        raise ValueError('Mixed event ratios across folds')
    ratio = ratios.pop()
    if len(folds) > FOLDS[ratio] or (len(folds) == FOLDS[ratio] and tested != catalog):
        raise ValueError('Incomplete or inconsistent test coverage across folds')
    aggregated = []
    for name in MODELS:
        group = [r for r in rows if r['model'] == name]
        entry = dict(model=name, event_ratio=ratio, folds=len(group), test_events=len(tested))
        for metric in DETECTION + RANKING + ('forward_seconds', 'train_seconds', 'test_seconds'):
            values = [float(r[metric]) for r in group if r[metric]]
            entry[metric + '_mean'] = mean(values) if values else None
            entry[metric + '_std'] = stdev(values) if len(values) > 1 else None
        aggregated.append(entry)
    write_csv(out / 'comparison.csv', rows)
    write_csv(out / 'summary.csv', aggregated)
    summarize_faults(out, groups, ratio)
    print(f'Results in {out}/comparison.csv, {out}/summary.csv and {out}/fault_summary.csv')


if __name__ == '__main__':
    action, directory, *args = sys.argv[1:]
    if action == 'summary':
        summary(Path(directory))
    else:
        prepared, app, fold, limit, *ratio = args
        {'check': check, 'collect': collect}[action](Path(directory), Path(prepared), app, int(fold), int(limit), *ratio)
