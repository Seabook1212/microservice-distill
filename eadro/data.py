"""Build Eadro's modality inputs from the project's raw telemetry and window protocol."""

import json
import math
from bisect import bisect_left
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from teacher.data import (MATCHED_WINDOW_POLICIES, METRICS, SNAdapter, TTAdapter,
                          VALIDATION_FRACTION_OF_DEVELOPMENT, check_cache_protocol, discover,
                          dump, interval_rows, plan_windows, protocol_config, read_logs, read_run,
                          run_temporal_segments, split_segments, train_intervals, window_identity)
from teacher.log_features import Drain

from .hawkes import backend_for
from .topology import static_edges


SPLIT_POLICIES = ('upstream-random', 'chronological', 'run-temporal')


def upstream_split(windows, seed, test_ratio):
    """Shuffle all retained windows, then reserve validation inside the training pool."""
    if not 0 < test_ratio < 1:
        raise ValueError('test_ratio must be between 0 and 1')
    rows = [row for group in windows.values() for row in group]
    indices = np.arange(len(rows))
    np.random.RandomState(seed).shuffle(indices)
    # Match upstream's two floors, which can leave one window unused.
    pool = int((1 - test_ratio) * len(rows))
    test = int(test_ratio * len(rows))
    val = max(1, int(pool * .1))
    if pool <= val or not test:
        raise ValueError('Too few windows for the random split; increase --limit-per-group')
    split = {i: ('train' if j < pool - val else 'val' if j < pool else 'test')
             for j, i in enumerate(indices[:pool + test])}
    offset = 0
    for run, group in windows.items():
        windows[run] = [dict(row, split=split[i]) for i, row in enumerate(group, offset) if i in split]
        offset += len(group)
    return len(rows) - pool - test


def plan_eadro_windows(runs, services, cfg, limit, policy, test_ratio):
    if policy == 'upstream-random':
        segments = {r['name']: [(None, r['meta']['start'], r['meta']['end'])] for r in runs}
        windows, _ = plan_windows(runs, segments, services, cfg, limit)
        discarded = upstream_split(windows, cfg.get('seed', 42), test_ratio)
        return windows, discarded
    segments = (run_temporal_segments(runs, test_ratio) if policy == 'run-temporal'
                else split_segments(runs, 'eadro', cfg.get('development_fold')))
    windows, _ = plan_windows(runs, segments, services, cfg, limit)
    return windows, 0


def audit_split(windows, include_validation=False):
    events = {split: set() for split in ('train', 'val', 'test')}
    overlapping = 0
    for rows in windows.values():
        spans = train_intervals(rows)
        starts = [lo for lo, _ in spans]
        for row in rows:
            split = row['split']
            events[split].update(row['event_ids'])
            if split == 'test':
                i = bisect_left(starts, row['end']) - 1
                overlapping += int(i >= 0 and spans[i][1] > row['start'])
    report = dict(test_windows_overlapping_train=overlapping,
                  test_events_shared_with_train=len(events['test'] & events['train']))
    if include_validation:
        report.update(validation_events_shared_with_train=len(events['val'] & events['train']),
                      test_events_shared_with_validation=len(events['test'] & events['val']))
    return report


def telemetry_series(run, metrics, calls, nodes):
    first = math.ceil(run['meta']['start'])
    last = math.floor(run['meta']['end'])
    length = last - first + 1
    kpi = np.zeros((nodes, length, len(METRICS)))
    observed = np.zeros_like(kpi, dtype=bool)
    for node, rows in metrics.items():
        where = np.ceil(rows[:, 0]).astype(np.int64) - first
        valid = (where >= 0) & (where < length)
        values = rows[valid, 1:]
        finite = np.isfinite(values)
        count = np.zeros_like(kpi[node], dtype=np.int64)
        np.add.at(kpi[node], where[valid], np.where(finite, values, 0))
        np.add.at(count, where[valid], finite)
        kpi[node] /= count.clip(min=1)
        observed[node] = count > 0
    latency = np.zeros((nodes, length, 1))
    count = np.zeros(latency.shape[:2], dtype=np.int64)
    for timestamp, _, callee, duration, *_ in calls:
        index = math.ceil(timestamp) - first
        if 0 <= index < length:
            latency[callee, index, 0] += duration
            count[callee, index] += 1
    latency /= count.clip(min=1)[..., None]
    return first, kpi, observed, latency


class Moments:
    def __init__(self, nodes, channels):
        self.count = np.zeros((nodes, channels))
        self.total = np.zeros_like(self.count)
        self.squares = np.zeros_like(self.count)

    def update(self, values, mask):
        selected = np.where(mask, values, 0)
        self.count += np.broadcast_to(mask, values.shape).sum(1)
        self.total += selected.sum(1)
        self.squares += np.square(selected).sum(1)

    def parameters(self):
        count = self.count.clip(min=1)
        mean = self.total / count
        std = np.sqrt(np.maximum(self.squares / count - mean**2, 0))
        # A training-constant channel has no empirically defined scale.
        return mean[:, None], np.where(std > 1e-6, std, 1.)[:, None]


def fit_templates(runs, intervals, ids, cfg, adapter, maximum):
    miner = Drain()
    if maximum < 1:
        raise ValueError('max_templates must be positive')

    def training_tokens():
        for run in runs:
            spans = intervals[run['name']]
            if not spans:
                continue
            logs, _ = read_logs(run, ids, cfg, adapter, with_tokens=True)
            for lo, hi in spans:
                for events in logs.values():
                    for _, _, tokens in interval_rows(events, lo, hi):
                        if tokens:
                            yield tokens

    for tokens in training_tokens():
        miner.match(tokens, training=True)
    counts = Counter(miner.match(tokens) for tokens in training_tokens())
    templates = sorted((i for i in counts if i is not None), key=lambda i: (-counts[i], i))
    return miner, {i: j for j, i in enumerate(templates[:maximum], 1)}


def fit_modal_stats(runs, intervals, services, cfg, adapter):
    metrics_fit = Moments(len(services), len(METRICS))
    traces_fit = Moments(len(services), 1)
    for run in runs:
        spans = intervals[run['name']]
        if not spans:
            continue
        metrics, _, calls, _ = read_run(run, services, cfg, adapter)
        first, kpi, observed, traces = telemetry_series(run, metrics, calls, len(services))
        for lo, hi in spans:
            selector = slice(math.floor(lo) + 1 - first, math.floor(hi) + 1 - first)
            metrics_fit.update(kpi[:, selector], observed[:, selector])
            traces_fit.update(traces[:, selector], True)
    return metrics_fit.parameters(), traces_fit.parameters()


def preprocess(cfg, output, limit, maximum, backend, window_cache=None,
               split_policy=None, test_ratio=.3):
    policy = split_policy or ('chronological' if window_cache is not None else 'upstream-random')
    if policy not in SPLIT_POLICIES:
        raise ValueError(f'Unknown Eadro split policy: {policy}')
    if policy != 'chronological' and window_cache is not None:
        raise ValueError('--window-cache requires the chronological split policy')
    if policy == 'run-temporal' and cfg.get('development_fold') is not None:
        raise ValueError('run-temporal reserves validation within each run; omit development_fold')
    estimate = backend_for(backend)
    root = Path(output)
    root.mkdir(parents=True, exist_ok=True)
    if (root / 'metadata.json').exists():
        raise FileExistsError('Use a fresh Eadro cache directory')
    cfg = protocol_config(cfg, 'eadro')
    expected = None
    if window_cache is not None:
        source = Path(window_cache)
        meta = json.loads((source / 'metadata.json').read_text())
        check_cache_protocol(meta)
        if meta['config'].get('protocol') != 'eadro' or meta['config']['app'] != cfg['app']:
            raise ValueError('--window-cache must be a chronological Eadro-protocol cache for this app')
        cfg = dict(meta['config'], data_root=cfg['data_root'])
        expected = json.loads((source / 'manifest.json').read_text())
        limit = meta['smoke_limit_per_group']
    runs = discover(cfg, root)
    services = sorted({f.stem for r in runs for f in (Path(r['path'])/'metrics').glob('*.csv')})
    if expected is not None and services != meta['services']:
        raise ValueError('Raw data and window cache service catalogs differ')
    windows, discarded = plan_eadro_windows(runs, services, cfg, limit, policy, test_ratio)
    manifest = [row for group in windows.values() for row in group]
    digest = window_identity(manifest)
    if expected is not None and digest != window_identity(expected):
        raise ValueError('Raw data and window cache produce different windows or labels')
    if {r['split'] for r in manifest} != {'train', 'val', 'test'}:
        raise ValueError('Each split must contain windows')
    split_audit = audit_split(windows, include_validation=policy == 'run-temporal')
    split_audit['discarded_by_rounding'] = discarded
    print(json.dumps(dict(split_policy=policy, counts=Counter(r['split'] for r in manifest),
                          split_audit=split_audit)), flush=True)
    ids = {name: i for i, name in enumerate(services)}
    adapter = TTAdapter if cfg['app'] == 'TT' else SNAdapter
    intervals = {run: train_intervals(rows) for run, rows in windows.items()}
    print('Fitting training-only log vocabulary and per-service normalization', flush=True)
    miner, vocabulary = fit_templates(runs, intervals, ids, cfg, adapter, maximum)
    (kmean, kstd), (tmean, tstd) = fit_modal_stats(runs, intervals, services, cfg, adapter)
    width = len(vocabulary) + 1

    for run in runs:
        name = run['name']
        print(f'Building Eadro features for {name}', flush=True)
        metrics, _, calls, _ = read_run(run, services, cfg, adapter)
        first, kpi, observed, traces = telemetry_series(run, metrics, calls, len(services))
        kpi = np.where(observed, (kpi - kmean) / kstd, 0).astype(np.float32)
        traces = ((traces - tmean) / tstd).astype(np.float32)
        seen, _ = read_logs(run, ids, cfg, adapter, with_tokens=True)
        events = {i: [(ts, vocabulary.get(miner.match(tokens), 0)) for ts, _, tokens in rows]
                  for i, rows in seen.items()}
        rows = windows[name]
        logs = np.zeros((len(rows), len(services), width), dtype=np.float32)
        offsets = []
        for j, row in enumerate(rows):
            lo, hi = row['start'], row['end']
            offsets.append(int(lo) + 1 - first)
            for i, stream in events.items():
                block = interval_rows(stream, lo, hi)
                if block:
                    times, marks = np.asarray(block).T
                    logs[j, i] = estimate(times - lo, marks.astype(int), width, hi - lo)
        if not np.isfinite(logs).all():
            raise ValueError(f'Nonfinite Hawkes baselines for {name}')
        # Store time series once per run and materialize slices on demand.
        torch.save(dict(kpi=torch.from_numpy(kpi), traces=torch.from_numpy(traces),
                        logs=torch.from_numpy(logs)), root / f'{name}.pt')
        for j, (row, offset) in enumerate(zip(rows, offsets, strict=True)):
            row.update(offset=offset, log_row=j)

    metadata = dict(format='eadro_v1', services=services, app=cfg['app'], steps=10,
                    edge_index=static_edges(cfg['app'], services), log_dim=width,
                    log_templates=[list(miner.templates[i]) for i in vocabulary],
                    hawkes_backend=backend, source_windows=digest, config=cfg,
                    smoke_limit_per_group=limit, split_policy=policy, split_audit=split_audit)
    if policy in MATCHED_WINDOW_POLICIES:
        cfg['split_strategy'] = MATCHED_WINDOW_POLICIES[policy]
        metadata['requested_test_ratio'] = test_ratio
    if policy == 'upstream-random':
        metadata.update(split_seed=cfg.get('seed', 42), validation_fraction_of_training_pool=.1)
    elif policy == 'run-temporal':
        metadata['validation_fraction_of_training_pool'] = VALIDATION_FRACTION_OF_DEVELOPMENT
    dump(root / 'manifest.json', manifest)
    dump(root / 'metadata.json', metadata)
    print(json.dumps(Counter(r['split'] for r in manifest)), flush=True)


class Windows(Dataset):
    def __init__(self, root, split):
        self.root = Path(root)
        self.meta = json.loads((self.root / 'metadata.json').read_text())
        if self.meta.get('format') != 'eadro_v1':
            raise ValueError('Expected a cache produced by eadro.cli preprocess')
        rows = json.loads((self.root / 'manifest.json').read_text())
        if window_identity(rows) != self.meta['source_windows']:
            raise ValueError('Eadro cache manifest changed')
        self.train_targets = {r['target'] for r in rows if r['split'] == 'train' and r['target'] >= 0}
        self.rows = [r for r in rows if r['split'] == split]
        self.shards = {}

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        run = row['run']
        if run not in self.shards:
            self.shards[run] = torch.load(str(self.root / f'{run}.pt'), weights_only=True, mmap=True)
        shard = self.shards[run]
        window = slice(row['offset'], row['offset'] + self.meta['steps'])
        return (shard['kpi'][:, window], shard['traces'][:, window],
                shard['logs'][row['log_row']], row['y'], row['target'])
