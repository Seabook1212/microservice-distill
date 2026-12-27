"""Read the RCAEval RE2-OB JSON/CSV case export."""

import csv
import json
import math
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from .log_features import log_tokens

APP = 'RE2OB'
POLICY = 'case-stratified'
STRATEGY = 're2ob_case_stratified_v1'
METRICS = ('cpu', 'mem', 'diskio', 'socket', 'workload', 'error', 'latency-50', 'latency-90')
SERVICES = ('adservice', 'cartservice', 'checkoutservice', 'currencyservice', 'emailservice',
            'frontend', 'paymentservice', 'productcatalogservice', 'recommendationservice',
            'redis', 'shippingservice')
CASE_NAME = re.compile(r're2ob_([^_]+)_(cpu|mem|disk|delay|loss|socket)_([1-3])')
INJECTION_LOG = re.compile(r'chaosblade|chaos-mesh|stress-ng|tc qdisc|fault[ -]inject', re.I)
LOG_LEVEL = re.compile(
    r'^(?:\[)?(error|warn(?:ing)?|info)\b|\b(?:level|severity)\s*[:=]\s*["\']?(error|warn(?:ing)?|info)\b',
    re.I,
)


def case_roles(names, seed, fold, maximum=0):
    """Keep the original shuffle in fold 1. Rotate complete cases, never windows."""
    if type(fold) is not int or fold not in (1, 2, 3):
        raise ValueError('RE2-OB fold must be 1, 2 or 3')
    if type(maximum) is not int or maximum < 0:
        raise ValueError('re2ob_smoke_groups must be a nonnegative integer')
    groups = defaultdict(list)
    for name in names:
        match = CASE_NAME.fullmatch(name)
        if not match or match[1] not in SERVICES:
            raise ValueError(f'Unrecognized RE2-OB case: {name}')
        groups[match[1], match[2]].append(name)
    rng = random.Random(seed)
    roles = {}
    keys = sorted(groups, key=lambda group: (group[1], group[0]))
    for service, fault in keys[:maximum or None]:
        triple = sorted(groups[service, fault])
        if len(set(triple)) != 3 or len(triple) != 3:
            raise ValueError(f'Expected all three repetitions for {service}/{fault}')
        rng.shuffle(triple)
        offset = fold - 1
        for split, name in zip(('train', 'val', 'test'), triple[offset:] + triple[:offset], strict=True):
            roles[name] = split
    return roles


def discover(cfg):
    """Read case labels and telemetry bounds, keeping at most one case in memory."""
    root = Path(cfg['data_root'])
    horizon = cfg.get('re2ob_horizon_seconds', 180)
    if not isinstance(horizon, int) or horizon < cfg['window_seconds']:
        raise ValueError('re2ob_horizon_seconds must be an integer at least as long as the window')
    names = (path.name for path in root.glob('re2ob_*') if path.is_dir())
    roles = case_roles(names, cfg.get('seed', 42), cfg.get('re2ob_fold', 1), cfg.get('re2ob_smoke_groups', 0))
    if not roles:
        raise FileNotFoundError(f'No re2ob_<service>_<fault>_<repetition> folders under {root}')
    runs = []
    for case, split in roles.items():
        path = root / case
        root_cause, fault, _ = CASE_NAME.fullmatch(case).groups()
        for name in ('inject_time.txt', 'metrics.json', 'logs.csv', 'traces.csv'):
            if not (path / name).is_file():
                raise FileNotFoundError(path / name)
        inject = int((path / 'inject_time.txt').read_text().strip())
        records = json.loads((path / 'metrics.json').read_text())
        series = [rows for name, rows in records.items()
                  if name.partition('_')[0] in SERVICES and rows]
        if not series:
            raise ValueError(f'Missing service KPIs in {path}')
        observed = (min(rows[0][0] for rows in series), max(rows[-1][0] for rows in series))
        low, high = max(inject - horizon, observed[0]), min(inject + horizon, observed[1])
        if inject - 1 - low < cfg['window_seconds'] or high - inject < cfg['window_seconds']:
            raise ValueError(f'Insufficient metrics before or after injection in {path}')
        runs.append(dict(name=path.name, path=str(path), record=str(path / 'inject_time.txt'),
                         split=split, inject=inject, observed_bounds=observed,
                         meta=dict(start=low, end=high, faults=[
                             dict(name=root_cause, fault=fault, start=inject)])))
    runs.sort(key=lambda run: (run['meta']['start'], run['name']))
    for previous, current in zip(runs, runs[1:]):
        if previous['meta']['end'] > current['meta']['start']:
            raise ValueError(f'Overlapping RE2-OB case intervals: {previous["name"]}, {current["name"]}')
    return runs


def plan_windows(runs, services, cfg, limit):
    """Assign both pre- and post-injection windows to the case's split."""
    if limit < 0:
        raise ValueError('Window limit must be nonnegative')
    windows, segments = {}, {}
    for run in runs:
        name, split, inject = run['name'], run['split'], run['inject']
        low, high = run['meta']['start'], run['meta']['end']
        target = services.index(run['meta']['faults'][0]['name'])
        segments[name] = [(split, low, inject - 1), (split, inject, high)]
        windows[name] = rows = []
        for label, (_, lo, hi) in enumerate(segments[name]):
            ends = range(math.ceil(lo) + cfg['window_seconds'], math.floor(hi) + 1,
                         cfg['stride_seconds'])
            for end in ends[:limit or None]:
                rows.append(dict(split=split, run=name, start=float(end - cfg['window_seconds']),
                                 end=float(end), y=label, target=target if label else -1,
                                 status='post_injection' if label else 'pre_injection',
                                 event_ids=[f'{name}:0'] if label else []))
    return windows, segments, Counter()


def read_metrics(run, ids):
    raw = json.loads((Path(run['path']) / 'metrics.json').read_text())
    records = defaultdict(dict)
    low, high = run['meta']['start'], run['meta']['end']
    for key, series in raw.items():
        service, _, name = key.partition('_')
        if service not in ids or name not in METRICS:
            continue
        column = 1 + METRICS.index(name)
        for time, value in series:
            if low < time <= high:
                values = records[ids[service]].setdefault(time, [time] + [np.nan] * len(METRICS))
                values[column] = float(value) if value is not None else np.nan
    return {node: np.asarray([rows[k] for k in sorted(rows)], dtype=np.float64)
            for node, rows in records.items()}


def read_logs(run, ids, with_tokens):
    logs, audit = defaultdict(list), Counter()
    low, high = run['meta']['start'], run['meta']['end']
    with (Path(run['path']) / 'logs.csv').open(newline='') as stream:
        for row in csv.DictReader(stream):
            timestamp = float(row['timestamp'])
            if not low < timestamp <= high:
                continue
            service, message = row['container_name'], row['message']
            if service not in ids:
                audit['unknown_log_service'] += 1
                continue
            if INJECTION_LOG.search(message):
                audit['filtered_injection_logs'] += 1
                continue
            match = LOG_LEVEL.search(message)
            level = next(g for g in match.groups() if g).upper() if match else 'OTHER'
            entry = (timestamp, level)
            if with_tokens:
                entry += (log_tokens(message, APP),)
            logs[ids[service]].append(entry)
    for rows in logs.values():
        rows.sort(key=lambda row: row[0])
    return logs, audit


def span_status(value):
    """Read gRPC numeric or HTTP status codes; blank/unrecognized remains missing."""
    try:
        code = float(value)
    except ValueError:
        return None, None
    if code.is_integer() and 0 <= code <= 16:
        return float(code != 0), float(code == 4)
    if code.is_integer() and 100 <= code <= 599:
        return float(code >= 500), float(code in (408, 504))
    return None, None


def read_calls(run, ids, audit):
    """Use completed parent and child spans with matching trace and parent IDs."""
    spans = {}
    low, high = run['meta']['start'], run['meta']['end']
    with (Path(run['path']) / 'traces.csv').open(newline='') as stream:
        rows = csv.reader(stream)
        header = next(rows)
        trace, span, service, start, duration, status, parent = (
            header.index(key) for key in ('traceID', 'spanID', 'serviceName', 'startTime',
                                          'duration', 'statusCode', 'parentSpanID'))
        for row in rows:
            try:
                started = int(row[start])
                elapsed = int(row[duration])
            except ValueError:
                audit['unparsed_span_timestamp_or_duration'] += 1
                continue
            completed = (started + elapsed) / 1_000_000
            if not (elapsed >= 0 and completed <= high):
                continue
            node = ids.get('frontend' if row[service] == 'frontendservice' else row[service])
            key = (row[trace], row[span])
            if key in spans:
                audit['duplicate_span'] += 1
                continue
            spans[key] = (completed, node, row[parent], elapsed, row[status])

    calls = []
    for (trace_id, span_id), (end, callee, parent_id, elapsed, status_value) in spans.items():
        if not parent_id or callee is None:
            continue
        parent = spans.get((trace_id, parent_id))
        if parent is None:
            if end > low:
                audit['parent_unavailable'] += 1
            continue
        caller = parent[1]
        if caller is None or caller == callee:
            continue
        available = max(parent[0], end)
        if available <= low:
            continue
        error, timeout = span_status(status_value)
        calls.append((available, caller, callee, elapsed / 1000, error, timeout,
                      f'{trace_id}:{span_id}'))
    calls.sort(key=lambda row: row[0])
    audit['cross_service_calls'] += len(calls)
    return calls
