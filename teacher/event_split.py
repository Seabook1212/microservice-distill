"""Balanced, whole-injection splits for the TT and SN Eadro exports."""
import math
import random
from collections import Counter, defaultdict

from .window_splits import audit_split

POLICY = 'fault-event'
STRATEGY = 'fault_event_balanced_v1'
SPLITS = ('train', 'val', 'test')
FAULTS = ('cpu_load', 'network_delay', 'network_loss')
EQUAL = '1:1:1'
HOLDOUT = '7:1:2'
FOLDS = {EQUAL: 3, HOLDOUT: 5}


def holdout_roles(roots, services, fold, rng):
    """Partition triples across five test folds, then reserve distinct validation roots."""
    roots = roots.copy()
    rng.shuffle(roots)
    test = {}
    types = list(FAULTS)
    for i, root in enumerate(roots):
        # Each five-root block covers every fault exactly once in each fold.
        if i % 5 == 0:
            rng.shuffle(types)
        for j, fault in enumerate(types):
            # Start at fold 5 so it receives the remainder in TT and SN.
            if (len(FAULTS) * i + j) % 5 == fold % 5:
                test[root] = fault
    available = [r for r in roots if r not in test]
    rng.shuffle(available)
    available.sort(key=lambda r: r not in services)
    n_val = round(len(roots) * len(FAULTS) / 10)
    if n_val < 3 or len(available) < n_val:
        raise ValueError('Too few distinct roots for 7:1:2 with all three fault types')
    # Assign the extra validation slots to types with fewer test events.
    counts = Counter(test.values())
    types.sort(key=lambda f: counts[f])
    held = {(root, fault): 'test' for root, fault in test.items()}
    for i, root in enumerate(available[:n_val]):
        held[root, types[i % 3]] = 'val'
    return held


def normal_segments(lo, hi, fold, ratio):
    if ratio == EQUAL:
        cuts = [lo, math.floor(lo + (hi - lo) / 3), math.floor(lo + 2 * (hi - lo) / 3), hi]
        return [(SPLITS[(j + fold - 1) % 3], cuts[j], cuts[j + 1]) for j in range(3)]
    # Rotate a contiguous 20% test block and an adjacent 10% validation block.
    start = (fold - 1) * 2
    roles = ['train'] * 10
    roles[start:start + 2] = ['test', 'test']
    roles[(start + 2) % 10] = 'val'
    cuts = [i for i in range(1, 10) if roles[i] != roles[i - 1]]
    times = [lo] + [math.floor(lo + (hi - lo) * i / 10) for i in cuts] + [hi]
    return list(zip([roles[i] for i in [0] + cuts], times[:-1], times[1:]))


def segments_for_events(runs, cfg, service_name, services):
    """Assign whole injections before sliding windows are generated."""
    fold = cfg.get('event_fold', 1)
    ratio = cfg.get('event_ratio', EQUAL)
    if cfg['app'] not in ('TT', 'SN') or not 1 <= fold <= FOLDS.get(ratio, 0):
        raise ValueError(f'Invalid app, event_fold or event_ratio for fault-event: {fold}, {ratio}')
    if cfg.get('positive_overlap', 1.) != 1. or cfg.get('development_fold') is not None:
        raise ValueError('fault-event requires full containment and no development fold')
    rng = random.Random(cfg.get('seed', 42))
    if ratio == HOLDOUT:
        roots = sorted({service_name(f['name']) for run in runs for f in run['meta']['faults']})
        held = holdout_roles(roots, services, fold, rng)
    segments, assignments, seen = {}, {}, set()
    for run in sorted(runs, key=lambda r: r['name']):
        name, meta = run['name'], run['meta']
        lo, hi = meta['start'], meta['end']
        if run['normal']:
            if meta['faults']:
                raise ValueError('Normal run contains faults')
            segments[name] = normal_segments(lo, hi, fold, ratio)
            continue

        by_service = defaultdict(list)
        for f in meta['faults']:
            by_service[service_name(f['name'])].append(f['fault'])
        if (len(by_service) != 3 or seen.intersection(by_service)
                or any(Counter(types) != Counter(FAULTS) for types in by_service.values())):
            raise ValueError(f'Expected three distinct services with one event per fault type in {name}')
        seen.update(by_service)
        # Permute the rows and columns of a Latin square independently in each run.
        if ratio == EQUAL:
            roots, types = sorted(by_service), list(FAULTS)
            rng.shuffle(roots)
            rng.shuffle(types)
        blocks = []
        for i, f in enumerate(meta['faults']):
            service = service_name(f['name'])
            if ratio == HOLDOUT:
                split = held.get((service, f['fault']), 'train')
            else:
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


def audit_events(windows, assignments, services, ratio=EQUAL):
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
    extra = {}
    if ratio == HOLDOUT:
        training = defaultdict(set)
        mapped_types = {s: Counter() for s in SPLITS}
        for e in assignments.values():
            if e['split'] == 'train':
                training[e['service']].add(e['fault'])
            if e['service'] in ids:
                mapped_types[e['split']][e['fault']] += 1
        for e in assignments.values():
            seen = training[e['service']]
            if len(seen) < 2 or (e['split'] != 'train' and e['fault'] in seen):
                raise ValueError('Expected at least two training types per root and unseen held-out pairs')
        totals = {s: sum(labels[s].values()) for s in SPLITS}
        n = len(assignments)
        if totals['val'] != round(n / 10) or totals['test'] not in (n // 5, math.ceil(n / 5)):
            raise ValueError('Unexpected 7:1:2 event counts')
        for s in SPLITS:
            if (set(mapped_types[s]) != set(FAULTS)
                    or max(labels[s].values()) - min(labels[s].values()) > 1):
                raise ValueError('Missing mapped fault type or imbalanced fault counts')
        extra = dict(event_ratio=ratio, event_counts=totals, mapped_events_by_type=mapped_types,
                     training_types_by_root={r: sorted(fs) for r, fs in training.items()})
    elif ratio != EQUAL or not mapped['train'] or any(
            mapped[s] != mapped['train'] or labels[s] != labels['train'] for s in SPLITS):
        raise ValueError('Unequal root coverage or fault-type counts')
    return dict(audit_split(windows, include_validation=True), events_by_type=labels,
                mapped_roots={s: len(mapped[s]) for s in SPLITS},
                unmapped_events=[k for k, v in assignments.items() if v['service'] not in ids],
                windows_per_event=dict(counts), **extra)
