"""Balanced, whole-injection splits for the TT and SN Eadro exports."""
import math
import random
from collections import Counter, defaultdict

from .window_splits import audit_split

POLICY = 'fault-event'
STRATEGY = 'fault_event_balanced_v1'
SPLITS = ('train', 'val', 'test')
FAULTS = ('cpu_load', 'network_delay', 'network_loss')


def segments_for_events(runs, cfg, service_name):
    """One event per service per split and one of each type per run per split."""
    fold = cfg.get('event_fold', 1)
    if cfg['app'] not in ('TT', 'SN') or fold not in (1, 2, 3):
        raise ValueError('fault-event requires TT or SN and event_fold 1, 2 or 3')
    if cfg.get('positive_overlap', 1.) != 1. or cfg.get('development_fold') is not None:
        raise ValueError('fault-event requires full containment and no development fold')
    rng = random.Random(cfg.get('seed', 42))
    segments, assignments, seen = {}, {}, set()
    for run in sorted(runs, key=lambda r: r['name']):
        name, meta = run['name'], run['meta']
        lo, hi = meta['start'], meta['end']
        if run['normal']:
            if meta['faults']:
                raise ValueError('Normal run contains faults')
            cuts = [lo, math.floor(lo + (hi - lo) / 3), math.floor(lo + 2 * (hi - lo) / 3), hi]
            segments[name] = [(SPLITS[(j + fold - 1) % 3], cuts[j], cuts[j + 1]) for j in range(3)]
            continue

        by_service = defaultdict(list)
        for f in meta['faults']:
            by_service[service_name(f['name'])].append(f['fault'])
        if (len(by_service) != 3 or seen.intersection(by_service)
                or any(Counter(types) != Counter(FAULTS) for types in by_service.values())):
            raise ValueError(f'Expected three distinct services with one event per fault type in {name}')
        seen.update(by_service)
        # Permute the rows and columns of a Latin square independently in each run.
        roots, types = sorted(by_service), list(FAULTS)
        rng.shuffle(roots)
        rng.shuffle(types)
        blocks = []
        for i, f in enumerate(meta['faults']):
            service = service_name(f['name'])
            split = SPLITS[(roots.index(service) + types.index(f['fault']) + fold - 1) % 3]
            start, end = max(lo, f['start']), min(hi, f['start'] + f['duration'])
            blocks.append((split, start, end))
            assignments[f'{name}:{i}'] = dict(service=service, fault=f['fault'], split=split,
                                               start=start, end=end)
        blocks.sort(key=lambda b: b[1])
        if any(a[2] > b[1] for a, b in zip(blocks, blocks[1:])):
            raise ValueError(f'Overlapping fault events in {name}')
        segments[name] = blocks
    return segments, assignments


def audit_events(windows, assignments, services):
    """Audit all split pairs including normal blocks and unmapped injections."""
    counts = Counter()
    sizes = Counter()
    mapped = {s: set() for s in SPLITS}
    labels = {s: Counter() for s in SPLITS}
    ids = {name: i for i, name in enumerate(services)}
    for run, rows in windows.items():
        latest = {}
        for row in sorted(rows, key=lambda r: r['start']):
            s = row['split']
            if any(t > row['start'] for other, t in latest.items() if other != s):
                raise ValueError(f'Overlapping telemetry across splits in {run}')
            latest[s] = max(latest.get(s, row['end']), row['end'])
            sizes[s, row['y']] += 1
            if not row['y']:
                if row['event_ids'] or row['target'] != -1:
                    raise ValueError('Unexpected normal window label')
                continue
            if len(row['event_ids']) != 1:
                raise ValueError('Expected one fault event per positive window')
            key = row['event_ids'][0]
            event = assignments[key]
            if (event['split'] != s or key.rsplit(':', 1)[0] != run
                    or not event['start'] <= row['start'] < row['end'] <= event['end']
                    or ids.get(event['service'], -1) != row['target']):
                raise ValueError(f'Event assignment, interval or label mismatch for {key}')
            counts[key] += 1
            if row['target'] >= 0:
                mapped[s].add(row['target'])
    if counts.keys() != assignments.keys():
        raise ValueError('Missing fault event windows')
    for e in assignments.values():
        labels[e['split']][e['fault']] += 1
    if any(not sizes[s, y] for s in SPLITS for y in (0, 1)):
        raise ValueError('Every split requires both positive and normal windows')
    if not mapped['train'] or any(mapped[s] != mapped['train'] or labels[s] != labels['train'] for s in SPLITS):
        raise ValueError('Unequal root coverage or fault-type counts')
    return dict(audit_split(windows, include_validation=True), events_by_type=labels,
                mapped_roots={s: len(mapped[s]) for s in SPLITS},
                unmapped_events=[k for k, v in assignments.items() if v['service'] not in ids],
                windows_per_event=dict(counts))
