"""Validate shared inputs and collect event- and case-level comparisons."""
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, stdev

from art.data import PrefixGraphs
from teacher import re2ob
from teacher.data import dump, window_identity
from teacher.event_split import EQUAL, FOLDS, POLICY, STRATEGY, audit_events
from teacher.window_splits import audit_split

MODELS = {'teacher': 'teacher', 'student-supervised': 'students/supervised',
          'student-distilled': 'students/lcr', 'eadro': 'eadro', 'modify': 'modify',
          'art': 'art', 'star': 'star', 'oredge': 'oredge'}
DETECTION = ('precision', 'recall', 'f1', 'pr_auc_ap', 'event_recall')
RANKING = ('top1', 'top3', 'top5', 'mrr', 'gated_top1', 'gated_top3', 'gated_top5', 'gated_mrr')


def read(path):
    return json.loads(path.read_text())


def case_inputs(prepared, app):
    names = (('teacher-cache', 'eadro-cache', 'art-graphs') if app == 're2ob'
             else ('cache', 'modalities', 'graphs'))
    return tuple(prepared / name for name in names)


def write_csv(path, rows):
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def re2ob_events(meta, cases, rows):
    """Reconstruct case labels from the original cached interval audit without reading telemetry."""
    cfg = meta['config']
    services = meta['services']
    if (cfg.get('protocol') != 're2ob' or cfg.get('split_strategy') != re2ob.STRATEGY
            or cfg.get('re2ob_horizon_seconds', 180) != 180 or services != list(re2ob.SERVICES)):
        raise ValueError('Expected the original RE2-OB service catalog and 180-second case protocol')
    groups, events, runs = defaultdict(list), {}, []
    for name, (before, after) in cases.items():
        match = re2ob.CASE_NAME.fullmatch(name)
        split, low, last = before
        other, inject, high = after
        if (not match or match[1] not in services or split != other or last != inject - 1
                or not inject - 180 <= low <= last - cfg['window_seconds']
                or not inject + cfg['window_seconds'] <= high <= inject + 180):
            raise ValueError(f'Invalid RE2-OB case intervals or split for {name}')
        service, fault, _ = match.groups()
        groups[service, fault].append(split)
        events[f'{name}:0'] = dict(service=service, fault=fault, split=split, start=inject, end=high)
        runs.append(dict(name=name, split=split, inject=inject,
                         meta=dict(start=low, end=high, faults=[dict(name=service)])))
    if not groups or any(sorted(v) != ['test', 'train', 'val'] for v in groups.values()):
        raise ValueError('Expected one RE2-OB repetition per service/fault pair per split')
    if 're2ob_fold' in cfg:
        expected = re2ob.case_roles(cases, cfg['seed'], cfg['re2ob_fold'])
        if any(expected[r['name']] != r['split'] for r in runs):
            raise ValueError('RE2-OB cases differ from the requested seed and fold')
    if not cfg.get('re2ob_smoke_groups') and len(groups) != 30:
        raise ValueError('Full RE2-OB comparison requires all 30 service/fault pairs')
    runs.sort(key=lambda r: r['meta']['start'])
    if any(a['meta']['end'] > b['meta']['start'] for a, b in zip(runs, runs[1:])):
        raise ValueError('Overlapping RE2-OB case intervals')
    windows, _, _ = re2ob.plan_windows(runs, services, cfg, meta['smoke_limit_per_group'])
    if window_identity(r for block in windows.values() for r in block) != window_identity(rows):
        raise ValueError('RE2-OB manifest differs from case intervals, split or roots')
    audit = audit_split(windows, include_validation=True)
    audit.update(windows_per_event=dict(Counter(e for r in rows for e in r['event_ids'])),
                 cases_per_split=dict(Counter(r['split'] for r in runs)), service_fault_pairs=len(groups))
    return events, audit


def check(root, prepared, app, fold, limit, ratio=EQUAL, *, teacher_only=False):
    is_ob = app == 're2ob'
    cache, inputs, graphs = case_inputs(prepared, app)
    meta = read(cache / 'metadata.json')
    cfg = meta['config']
    if (cfg['app'] != app.upper() or meta['smoke_limit_per_group'] != limit
            or cfg['kpi_normalization'] != 'service-zscore' or cfg['log_features'] != 'levels'):
        raise ValueError('Expected the requested application, feature settings and window limit')
    if is_ob:
        if fold != cfg.get('re2ob_fold', 1) or ratio != EQUAL:
            raise ValueError('RE2-OB fold mismatch (legacy caches contain a single fixed split)')
    elif (cfg.get('split_strategy') != STRATEGY or cfg['event_fold'] != fold
          or cfg.get('event_ratio', EQUAL) != ratio):
        raise ValueError('Expected the requested fault-event fold and ratio')
    rows = read(cache / 'manifest.json')
    digest = window_identity(rows)
    if digest != meta['source_windows']:
        raise ValueError('Teacher manifest changed')
    if not teacher_only:
        other = read(inputs / 'metadata.json')
        if (other['split_policy'] != (re2ob.POLICY if is_ob else POLICY)
                or other['app'] != cfg['app'] or other['services'] != meta['services']
                or other['smoke_limit_per_group'] != limit
                or (is_ob and other.get('config', {}).get('re2ob_fold', 1) != fold)
                or (not is_ob and (other['config']['event_fold'] != fold
                                    or other['config'].get('event_ratio', EQUAL) != ratio
                                    or other['event_assignments'] != meta['event_assignments']))
                or other['source_windows'] != digest
                or window_identity(read(inputs / 'manifest.json')) != digest
                or PrefixGraphs(cache, graphs).meta['source_windows'] != digest):
            raise ValueError('Mismatched Teacher, modality or forecast graph cache')
    raw = read(cache / 'audit.json')
    if is_ob:
        events, audit = re2ob_events(meta, raw['segments'], rows)
    else:
        groups = defaultdict(list)
        for row in rows:
            groups[row['run']].append(row)
        events = meta['event_assignments']
        audit = audit_events(groups, events, meta['services'], ratio)
    counts = audit['windows_per_event']
    write_csv(root / 'events.csv', [dict(event_id=k, **e, windows=counts[k],
                                         mapped=e['service'] in meta['services']) for k, e in events.items()])
    dump(root / 'split.json', dict(app=app, fold=fold, event_ratio=ratio, split_seed=meta['config']['seed'],
                                  split_policy=re2ob.POLICY if app == 're2ob' else POLICY, prepared=str(prepared),
                                  source_windows=meta['source_windows'], smoke_limit_per_group=meta['smoke_limit_per_group'],
                                  audit=audit, splits=raw['summary']))
    return meta, [r for r in rows if r['split'] == 'test'], events


def event_results(model, rows, predictions, meta):
    by_event = defaultdict(list)
    root_gates = defaultdict(list)
    graph_gates = defaultdict(list)
    for row, pred in zip(rows, predictions, strict=True):
        if (pred['window_id'] != f"{row['run']}:{row['end']:.3f}" or pred['y'] != row['y']
                or (model != 'oredge' and pred['target'] != row['target'])):
            raise ValueError(f'Prediction order or label mismatch for {model}')
        if not row['y']:
            continue
        rank = None
        if row['target'] >= 0 and model != 'oredge':
            root = meta['services'][row['target']]
            rank = pred['ranking'].index(root) + 1
            if 'local_gate' in pred:
                root_gates[row['event_ids'][0]].append(pred['local_gate'][root])
            if 'graph_gate' in pred:
                graph_gates[row['event_ids'][0]].append(pred['graph_gate'][root])
        by_event[row['event_ids'][0]].append((pred['alert'], rank))
    result = []
    for key, items in by_event.items():
        mapped = items[0][1] is not None
        result.append(dict(model=model, event_id=key, **meta['event_assignments'][key],
                           windows=len(items), detected=any(a for a, _ in items),
                           window_recall=mean(a for a, _ in items),
                           top1=mean(r == 1 for _, r in items) if mapped else None,
                           top5=mean(r <= 5 for _, r in items) if mapped else None,
                           root_local_gate=mean(root_gates[key]) if root_gates[key] else None,
                           root_graph_gate=mean(graph_gates[key]) if graph_gates[key] else None,
                           gated_top1=mean(a and r == 1 for a, r in items) if mapped else None,
                           gated_top5=mean(a and r <= 5 for a, r in items) if mapped else None,
                           gated_mrr=mean(a / r for a, r in items) if mapped else None))
    return result


def collect(root, prepared, app, fold, limit, ratio=EQUAL, *, models=MODELS, teacher_only=False,
            include_selection=False, selection_keys=None):
    meta, test, assignments = check(root, prepared, app, fold, limit, ratio, teacher_only=teacher_only)
    # Reporting-only labels must not change cache or checkpoint metadata.
    meta = dict(meta, event_assignments=assignments)
    expected = dict(source_windows=meta['source_windows'], windows=len(test),
                    positive=sum(r['y'] for r in test), smoke_limit_per_group=limit,
                    independent_events=len({e for r in test for e in r['event_ids']}))
    valid = sum(r['target'] >= 0 for r in test)
    results, details = [], []
    for name, folder in models.items():
        run = root / folder
        report = read(run / 'results/evaluation.json')
        if not results:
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
        if teacher_only or include_selection:
            selection = read(run / 'selection.json')
            if selection_keys is not None:
                selection = {key: selection[key] for key in selection_keys}
            results[-1].update(selection)
    write_csv(root / 'event_results.csv', details)
    write_csv(root / 'comparison.csv', results)


def summarize_faults(out, groups, ratio):
    """Give each injection one vote, including when test folds have different sizes."""
    results = []
    for (model, fault), events in sorted(groups.items()):
        valid = [r for r in events if r['gated_top1']]
        averages = {}
        for metric in ('top1', 'top5', 'gated_top1', 'gated_top5', 'gated_mrr', 'root_local_gate', 'root_graph_gate'):
            values = [float(r[metric]) for r in valid if r.get(metric)]
            averages[metric] = mean(values) if values else None
        results.append(dict(model=model, event_ratio=ratio, fault=fault, events=len(events),
                            event_recall=mean(r['detected'] == 'True' for r in events),
                            mean_window_recall=mean(float(r['window_recall']) for r in events),
                            localization_events=len(valid) if model != 'oredge' else None,
                            **averages))
    write_csv(out / 'fault_summary.csv', results)


def fault_deltas(groups, baseline):
    """Pair mapped injections by ID and weight them equally within each fault type."""
    results = []
    for (model, fault), events in sorted(groups.items()):
        if model == baseline:
            continue
        reference = {r['event_id']: r for r in groups[baseline, fault]}
        if {r['event_id'] for r in events} != reference.keys():
            raise ValueError('Unpaired fault events')
        pairs = [(r, reference[r['event_id']]) for r in events if r['gated_top1'] != '']
        item = dict(model=model, baseline=baseline, fault=fault, localization_events=len(pairs))
        for metric in ('top1', 'gated_top1', 'gated_top5', 'gated_mrr'):
            changes = [float(r[metric]) - float(b[metric]) for r, b in pairs]
            item[metric + '_delta'] = mean(changes) if changes else None
            if metric == 'gated_top1':
                item.update(improved=sum(d > 0 for d in changes), tied=sum(d == 0 for d in changes),
                            declined=sum(d < 0 for d in changes))
        results.append(item)
    return results


def summary(out, models=MODELS, *, baseline=None):
    rows, tested, catalog = [], set(), None
    groups = defaultdict(list)
    folds = sorted(out.glob('fold-*'))
    if not folds:
        raise ValueError('No completed folds')
    for root in folds:
        with (root / 'comparison.csv').open() as stream:
            results = list(csv.DictReader(stream))
        if sorted(r['model'] for r in results) != sorted(models):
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
        expected = Counter((m, event) for m in models for event in current)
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
    for name in models:
        group = [r for r in rows if r['model'] == name]
        entry = dict(model=name, event_ratio=ratio, folds=len(group), test_events=len(tested))
        if 'variant' in group[0]:
            variants = {r['variant'] for r in group}
            if len(variants) != 1:
                raise ValueError(f'Model variant differs across folds for {name}')
            entry['variant'] = group[0]['variant']
        if 'parameters' in group[0]:
            sizes = [int(r['parameters']) for r in group]
            entry.update(parameters_min=min(sizes), parameters_max=max(sizes))
        validation = tuple(k for k in ('validation_f1', 'validation_gated_mrr', 'validation_gated_top1')
                           if k in group[0])
        for metric in validation + DETECTION + RANKING + ('forward_seconds', 'train_seconds', 'test_seconds'):
            values = [float(r[metric]) for r in group if r[metric]]
            entry[metric + '_mean'] = mean(values) if values else None
            entry[metric + '_std'] = stdev(values) if len(values) > 1 else None
        aggregated.append(entry)
    write_csv(out / 'comparison.csv', rows)
    write_csv(out / 'summary.csv', aggregated)
    summarize_faults(out, groups, ratio)
    if baseline:
        write_csv(out / 'fault_deltas.csv', fault_deltas(groups, baseline))
    print(f'Results in {out}/comparison.csv, {out}/summary.csv and {out}/fault_summary.csv')


if __name__ == '__main__':
    action, directory, *args = sys.argv[1:]
    if action == 'summary':
        summary(Path(directory))
    else:
        prepared, app, fold, limit, *ratio = args
        {'check': check, 'collect': collect}[action](Path(directory), Path(prepared), app, int(fold), int(limit), *ratio)
