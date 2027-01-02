"""Build Eadro's modality inputs from the project's raw telemetry and window protocol."""

import json
import math
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from teacher import event_split, re2ob
from teacher.cache_storage import create_cache
from teacher.data import (MATCHED_WINDOW_POLICIES, METRICS, SNAdapter, TTAdapter,
                          VALIDATION_FRACTION_OF_DEVELOPMENT, check_cache_protocol, discover,
                          dump, interval_rows, matched_windows, metric_names, plan_windows, protocol_config,
                          read_logs, read_metrics, read_run, read_run_calls,
                          run_temporal_segments, service_catalog, split_segments,
                          train_intervals, window_identity)
from teacher.log_features import Drain
from teacher.window_splits import audit_split, upstream_split

from .hawkes import backend_for
from .topology import static_edges


SPLIT_POLICIES = ('upstream-random', 'chronological', 'run-temporal', re2ob.POLICY)
TRACE_FEATURES = ('in_latency_ms', 'in_count')


def plan_eadro_windows(runs, services, cfg, limit, policy, test_ratio):
    if policy == re2ob.POLICY:
        windows, _, _ = re2ob.plan_windows(runs, services, cfg, limit)
        return windows, 0
    if policy == 'upstream-random':
        segments = {r['name']: [(None, r['meta']['start'], r['meta']['end'])] for r in runs}
        windows, _ = plan_windows(runs, segments, services, cfg, limit)
        discarded = upstream_split(windows, cfg.get('seed', 42), test_ratio)
        return windows, discarded
    segments = (run_temporal_segments(runs, test_ratio) if policy == 'run-temporal'
                else split_segments(runs, 'eadro', cfg.get('development_fold')))
    windows, _ = plan_windows(runs, segments, services, cfg, limit)
    return windows, 0


def telemetry_series(run, metrics, calls, nodes, channels=len(METRICS), trace_count=False):
    first = math.ceil(run['meta']['start'])
    last = math.floor(run['meta']['end'])
    length = last - first + 1
    kpi = np.zeros((nodes, length, channels))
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
    traces = np.concatenate((latency, count[..., None]), axis=-1) if trace_count else latency
    return first, kpi, observed, traces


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


def numeric_telemetry(run, services, cfg, adapter):
    if cfg['app'] != re2ob.APP:
        metrics, _, calls, _ = read_run(run, services, cfg, adapter)
        return metrics, calls
    ids = {service: i for i, service in enumerate(services)}
    return read_metrics(run, ids, cfg), read_run_calls(run, ids, cfg, Counter())


def fit_modal_stats(runs, intervals, services, cfg, adapter, trace_count=False):
    channels = len(metric_names(cfg))
    metrics_fit = Moments(len(services), channels)
    traces_fit = Moments(len(services), len(TRACE_FEATURES) if trace_count else 1)
    for run in runs:
        spans = intervals[run['name']]
        if not spans:
            continue
        metrics, calls = numeric_telemetry(run, services, cfg, adapter)
        first, kpi, observed, traces = telemetry_series(run, metrics, calls, len(services), channels,
                                                        trace_count)
        for lo, hi in spans:
            selector = slice(math.floor(lo) + 1 - first, math.floor(hi) + 1 - first)
            metrics_fit.update(kpi[:, selector], observed[:, selector])
            traces_fit.update(traces[:, selector], True)
    return metrics_fit.parameters(), traces_fit.parameters()


def preprocess(cfg, output, limit, maximum, backend, window_cache=None,
               split_policy=None, test_ratio=.3, *, trace_count=False):
    is_ob = cfg['app'] == re2ob.APP
    policy = re2ob.POLICY if is_ob else 'upstream-random'
    estimate = backend_for(backend)
    root = create_cache(output)
    if (root / 'metadata.json').exists():
        raise FileExistsError('Use a fresh Eadro cache directory')
    cfg = protocol_config(cfg, 're2ob' if is_ob else 'eadro')
    expected = None
    if window_cache is not None:
        source = Path(window_cache)
        meta = json.loads((source / 'metadata.json').read_text())
        check_cache_protocol(meta)
        if meta['config'].get('protocol') != cfg['protocol'] or meta['config']['app'] != cfg['app']:
            raise ValueError('--window-cache must use the same app and window protocol')
        cfg = dict(meta['config'], data_root=cfg['data_root'])
        expected = json.loads((source / 'manifest.json').read_text())
        limit = meta['smoke_limit_per_group']
        policy = re2ob.POLICY if is_ob else next(
            (name for name, strategy in MATCHED_WINDOW_POLICIES.items() if strategy == cfg['split_strategy']),
            'chronological')
        if split_policy is not None and split_policy != policy:
            raise ValueError('--window-cache already fixes the split policy')
        test_ratio = meta.get('requested_test_ratio', test_ratio)
    else:
        policy = split_policy or policy
    if policy not in SPLIT_POLICIES and not (expected is not None and policy == event_split.POLICY):
        raise ValueError(f'Unknown Eadro split policy: {policy}')
    if is_ob != (policy == re2ob.POLICY):
        raise ValueError('The case-stratified split is required for RE2-OB and only applies to RE2-OB')
    if policy == 'run-temporal' and cfg.get('development_fold') is not None:
        raise ValueError('run-temporal reserves validation within each run; omit development_fold')
    runs = discover(cfg, root)
    services = service_catalog(runs, cfg)
    if expected is not None and services != meta['services']:
        raise ValueError('Raw data and window cache service catalogs differ')
    if expected is not None and policy in MATCHED_WINDOW_POLICIES:
        windows, _, _ = matched_windows(
            runs, services, cfg, dict(meta, split_policy=policy, requested_test_ratio=test_ratio), expected)
        discarded = meta.get('split_audit', {}).get('discarded_by_rounding', 0)
    else:
        windows, discarded = plan_eadro_windows(runs, services, cfg, limit, policy, test_ratio)
    manifest = [row for group in windows.values() for row in group]
    digest = window_identity(manifest)
    if expected is not None and (digest != window_identity(expected)
                                 or (is_ob and digest != meta['source_windows'])):
        raise ValueError('Raw data and window cache produce different windows or labels')
    if {r['split'] for r in manifest} != {'train', 'val', 'test'}:
        raise ValueError('Each split must contain windows')
    split_audit = audit_split(windows, include_validation=policy in ('run-temporal', re2ob.POLICY))
    split_audit['discarded_by_rounding'] = discarded
    print(json.dumps(dict(split_policy=policy, counts=Counter(r['split'] for r in manifest),
                          split_audit=split_audit)), flush=True)
    ids = {name: i for i, name in enumerate(services)}
    adapter = None if is_ob else (TTAdapter if cfg['app'] == 'TT' else SNAdapter)
    intervals = {run: train_intervals(rows) for run, rows in windows.items()}
    print('Fitting training-only log vocabulary and per-service normalization', flush=True)
    miner, vocabulary = fit_templates(runs, intervals, ids, cfg, adapter, maximum)
    (kmean, kstd), (tmean, tstd) = fit_modal_stats(runs, intervals, services, cfg, adapter, trace_count)
    width = len(vocabulary) + 1
    channels = len(metric_names(cfg))
    normal_edges = set()

    for run in runs:
        name = run['name']
        print(f'Building Eadro features for {name}', flush=True)
        metrics, calls = numeric_telemetry(run, services, cfg, adapter)
        first, kpi, observed, traces = telemetry_series(run, metrics, calls, len(services), channels,
                                                        trace_count)
        if is_ob and run['split'] == 'train':
            for lo, hi in train_intervals([row for row in windows[name] if row['y'] == 0]):
                normal_edges.update((caller, callee) for _, caller, callee, *_ in interval_rows(calls, lo, hi))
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
        latency = traces[..., :1].copy() if trace_count else traces
        shard = dict(kpi=torch.from_numpy(kpi), traces=torch.from_numpy(latency), logs=torch.from_numpy(logs))
        if trace_count:
            shard['trace_with_count'] = torch.from_numpy(traces)
        torch.save(shard, root / f'{name}.pt')
        for j, (row, offset) in enumerate(zip(rows, offsets, strict=True)):
            row.update(offset=offset, log_row=j)

    if is_ob:
        normal_edges.update((node, node) for node in range(len(services)))
        topology = [list(row) for row in zip(*sorted(normal_edges))]
    else:
        topology = static_edges(cfg['app'], services)
    metadata = dict(format='eadro_v1', services=services, app=cfg['app'], steps=cfg['window_seconds'],
                    edge_index=topology, log_dim=width,
                    log_templates=[list(miner.templates[i]) for i in vocabulary],
                    hawkes_backend=backend, source_windows=digest, config=cfg,
                    smoke_limit_per_group=limit, split_policy=policy, split_audit=split_audit)
    if is_ob:
        metadata.update(metric_dim=channels, topology_source='pre_injection_train_windows_with_self_loops')
    if trace_count:
        metadata['trace_with_count_features'] = list(TRACE_FEATURES)
    if policy == event_split.POLICY:
        metadata.update(event_assignments=meta['event_assignments'], split_audit=meta['split_audit'])
    elif policy in MATCHED_WINDOW_POLICIES:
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
    def __init__(self, root, split, *, trace_count=False):
        self.root = Path(root)
        self.meta = json.loads((self.root / 'metadata.json').read_text())
        if self.meta.get('format') != 'eadro_v1':
            raise ValueError('Expected a cache produced by eadro.cli preprocess')
        self.trace_key = 'trace_with_count' if trace_count else 'traces'
        if trace_count and self.meta.get('trace_with_count_features') != list(TRACE_FEATURES):
            raise ValueError('Trace counts are missing. Rebuild via oredge.cli preprocess.')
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
        return (shard['kpi'][:, window], shard[self.trace_key][:, window],
                shard['logs'][row['log_row']], row['y'], row['target'])
