"""Read Eadro exports one run at a time; cache one graph per window."""
import csv
import hashlib
import json
import math
import re
import tarfile
from bisect import bisect_right
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import ijson
import numpy as np
import torch
from torch_geometric.data import Data
from . import event_split, re2ob
from .cache_storage import create_cache
from .edge_gru import EDGE_SEQUENCE_FEATURES, edge_sequences
from .log_features import LogFeatures, log_tokens
from .normalization import KPI_NORMALIZATIONS, NodeNormalizer, ServiceKPIStats
from .topology import TTTopology
from .window_splits import audit_split, train_intervals, upstream_split

METRICS = ['cpu_usage_system', 'cpu_usage_total', 'cpu_usage_user', 'memory_usage', 'memory_working_set', 'rx_bytes', 'tx_bytes']
FEATURES = METRICS + ['log_count', 'log_error', 'log_warn', 'log_info'] + ['in_count', 'in_latency_ms', 'in_error_rate', 'out_count', 'out_latency_ms', 'out_error_rate']
EDGE_FEATURES = ['log1p_count', 'log1p_mean_ms', 'log1p_p50_ms', 'log1p_p95_ms', 'error_rate', 'timeout_rate', 'error_observed', 'timeout_observed', 'direction']


EADRO_SPLIT = 'chronological_60_40_v1'
MATCHED_EADRO_SPLIT = 'upstream_random_v1'
RUN_TEMPORAL_SPLIT = 'run_temporal_v1'
MATCHED_WINDOW_POLICIES = {'upstream-random': MATCHED_EADRO_SPLIT,
                           event_split.POLICY: event_split.STRATEGY,
                           'run-temporal': RUN_TEMPORAL_SPLIT}
VALIDATION_FRACTION_OF_DEVELOPMENT = .1


def window_identity(rows):
    fields = ('run', 'start', 'end', 'split', 'y', 'target', 'event_ids')
    return hashlib.sha256(json.dumps([[r[k] for k in fields] for r in rows],
                                     separators=(',', ':')).encode()).hexdigest()


def protocol_config(cfg, protocol):
    result = dict(cfg, protocol=protocol)
    if protocol == 're2ob':
        if cfg.get('app') != re2ob.APP or cfg.get('slice_seconds') != 1:
            raise ValueError('The RE2-OB protocol requires app RE2OB and one-second slices')
        if any(type(cfg.get(key)) is not int or cfg[key] < 1
               for key in ('window_seconds', 'stride_seconds')):
            raise ValueError('RE2-OB requires positive integer window and stride lengths')
        result['split_strategy'] = re2ob.STRATEGY
    elif cfg.get('app') == re2ob.APP:
        raise ValueError('Use the re2ob protocol for RE2-OB')
    elif protocol == 'eadro':
        result.update(window_seconds=10, slice_seconds=1, stride_seconds=1,
                      split_strategy=EADRO_SPLIT)
        result.setdefault('log_features', 'drain_hawkes')
    elif protocol != 'run':
        raise ValueError(f'Unknown protocol: {protocol}')
    else:
        result.pop('split_strategy', None)
    return result


def check_cache_protocol(meta):
    cfg = meta['config']
    if (cfg.get('protocol') == 'eadro'
            and cfg.get('split_strategy') in MATCHED_WINDOW_POLICIES.values()
            and meta.get('source_windows')):
        return
    if cfg.get('protocol') == 'eadro' and cfg.get('split_strategy') != EADRO_SPLIT:
        raise ValueError('Legacy randomized Eadro cache. Rebuild with --protocol eadro in a fresh directory.')


def split_segments(runs, protocol, development_fold=None):
    """Split fault runs whole; split each known normal run into disjoint time blocks."""
    fault_runs = sorted((r for r in runs if not r['normal']),
                        key=lambda r: (r['meta']['start'], r['name']))
    size = len(fault_runs)
    if size < 3:
        raise ValueError('Need >=3 independent fault runs')
    if protocol == 'eadro':
        # First ~60% of the fault runs form development. Its last portion is validation.
        development = min(size - 1, max(2, round(size * .6)))
        train_cut = min(development - 1, max(1, round(development * .8)))
        fractions = (.48, .60)
    else:
        train_cut = max(1, int(size * .6))
        development = max(train_cut + 1, int(size * .8))
        fractions = (.60, .80)

    if development_fold is not None:
        if protocol != 'eadro' or not 1 <= development_fold <= development:
            raise ValueError('Development fold must select a development fault run in the Eadro protocol')
    assignments = {}
    for i, run in enumerate(fault_runs):
        split = 'train' if i < train_cut else 'val' if i < development else 'test'
        if development_fold is not None and i < development:
            split = 'val' if i == development_fold - 1 else 'train'
        assignments[run['name']] = split
    segments = {}
    for run in runs:
        low, high = run['meta']['start'], run['meta']['end']
        if run['normal']:
            first, second = (low + (high - low) * fraction for fraction in fractions)
            segments[run['name']] = [('train', low, first), ('val', first, second),
                                     ('test', second, high)]
        else:
            segments[run['name']] = [(assignments[run['name']], low, high)]
    return segments


def run_temporal_segments(runs, test_ratio):
    """Split each run by elapsed time, holding out the tail of development for validation."""
    if not 0 < test_ratio < 1:
        raise ValueError('test_ratio must be between 0 and 1')
    segments = {}
    for run in runs:
        low, high = run['meta']['start'], run['meta']['end']
        first = math.ceil(low)
        duration = math.floor(high) - first + 1
        development = math.floor((1 - test_ratio) * duration)
        test_start = first + development
        val_start = test_start - math.floor(development * VALIDATION_FRACTION_OF_DEVELOPMENT)
        segments[run['name']] = [('train', low, val_start), ('val', val_start, test_start),
                                 ('test', test_start, high)]
    return segments


def plan_windows(runs, segments, services, cfg, limit):
    windows, dropped = {}, Counter()
    service_ids = {name: i for i, name in enumerate(services)}
    adapter = TTAdapter if cfg['app'] == 'TT' else SNAdapter
    for run in runs:
        name = run['name']
        faults = [dict(f, target=service_ids.get(adapter.fault_service(f['name']), -1))
                  for f in run['meta']['faults']]
        rows = windows[name] = []
        for split, lo, hi in segments[name]:
            count = 0
            for end in np.arange(math.ceil(lo) + cfg['window_seconds'], hi, cfg['stride_seconds']):
                start = float(end - cfg['window_seconds'])
                y, target, events, status = label_window(
                    start, end, faults, run['normal'], cfg.get('positive_overlap', 1.0))
                if y is None:
                    dropped[status] += 1
                    continue
                rows.append(dict(split=split, run=name, start=start, end=float(end), y=y,
                                 target=target, status=status,
                                 event_ids=[f'{name}:{i}' for i in events]))
                count += 1
                if limit and count == limit:
                    break
    return windows, dropped


def dump(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False))


class TTAdapter:
    @staticmethod
    def fault_service(name):
        m = re.fullmatch(r'dockercomposemanifests_(.+)_\d+', name)
        return m[1] if m else name

    @staticmethod
    def log_time(line):
        return datetime.strptime(line[:23], '%Y-%m-%d %H:%M:%S.%f').replace(tzinfo=timezone.utc).timestamp()


class SNAdapter:
    @staticmethod
    def fault_service(name):
        m = re.fullmatch(r'socialnetwork-(.+)-\d+', name)
        return m[1] if m else name

    @staticmethod
    def log_time(line):
        return datetime.strptime(line.split(']')[0][1:], '%Y-%b-%d %H:%M:%S.%f').replace(tzinfo=timezone.utc).timestamp()


def calls_from_trace(trace, service_ids, shift, audit):
    """Count each cross-service CHILD_OF once, using child completion time.

    Client/server pairs are a single parent(client)->child(server) crossing;
    same-service internal/client relationships do not become call edges.
    """
    spans = {s['spanID']: s for s in trace['spans']}
    processes = trace['processes']
    seen = set()
    for child in spans.values():
        for ref in child.get('references', []):
            if ref['refType'] != 'CHILD_OF' or ref['traceID'] != child['traceID']:
                continue
            parent = spans.get(ref['spanID'])
            if parent is None:
                audit['missing_parent'] += 1
                continue
            src = processes[parent['processID']]['serviceName']
            dst = processes[child['processID']]['serviceName']
            if src == dst:
                continue
            if src not in service_ids or dst not in service_ids:
                audit['unknown_service_call'] += 1
                continue
            key = (child['traceID'], child['spanID'], parent['spanID'])
            if key in seen:
                continue
            seen.add(key)
            tags = {t['key']: t['value'] for t in child.get('tags', [])}
            err = None
            if 'error' in tags:
                err = float(str(tags['error']).lower() == 'true')
            elif 'http.status_code' in tags:
                err = float(int(tags['http.status_code']) >= 500)
            timeout = float(str(tags['timeout']).lower() == 'true') if 'timeout' in tags else None
            end = (float(child['startTime']) + float(child['duration'])) / 1e6 + shift
            audit['cross_service_calls'] += 1
            yield (end, service_ids[src], service_ids[dst], float(child['duration']) / 1000, err, timeout, ':'.join(key))


def discover(cfg, out):
    if cfg.get('app') == re2ob.APP:
        return re2ob.discover(cfg)
    root = Path(cfg['data_root'])
    runs = []
    for folder, normal in [('data', False), ('no fault', True)]:
        for record in sorted((root / folder).glob('*.fault-*.json')):
            meta = json.loads(record.read_text())
            name = record.name.replace('.fault-', '.').removesuffix('.json')
            run = record.parent / name
            if not run.is_dir():
                archive = record.parent / (name + '.tar.xz')
                if not archive.exists():
                    raise FileNotFoundError(f'Missing run/archive: {run}')
                run = out / 'extracted' / name
                if not run.exists():
                    with tarfile.open(archive) as tar:
                        tar.extractall(out / 'extracted', filter='data')
            if normal and meta['faults']:
                raise ValueError('normal run contains faults')
            runs.append(dict(path=str(run), record=str(record), normal=normal, meta=meta, name=name))
    if not runs:
        raise ValueError(f'No runs under {root}')
    return runs


def service_catalog(runs, cfg):
    if cfg.get('app') == re2ob.APP:
        return list(re2ob.SERVICES)
    return sorted({f.stem for run in runs for f in (Path(run['path']) / 'metrics').glob('*.csv')})


def metric_names(cfg):
    return list(re2ob.METRICS) if cfg.get('app') == re2ob.APP else METRICS


def node_feature_names(cfg):
    return metric_names(cfg) + FEATURES[len(METRICS):]


def label_window(start, end, faults, normal, overlap=1.0):
    if normal:
        return 0, -1, [], 'normal'
    hits = [(i, f) for i, f in enumerate(faults) if min(end, f['start'] + f['duration']) > max(start, f['start'])]
    if len(hits) != 1:
        return None, -1, [i for i, _ in hits], 'multiple' if hits else 'unknown_or_recovery'
    i, f = hits[0]
    fraction = (min(end, f['start'] + f['duration']) - max(start, f['start'])) / (end-start)
    if fraction + 1e-8 < overlap:
        return None, -1, [i], 'boundary'
    return 1, f['target'], [i], 'mapped' if f['target'] >= 0 else 'unmapped'


def read_logs(run, ids, cfg, adapter, with_tokens=False):
    if cfg.get('app') == re2ob.APP:
        return re2ob.read_logs(run, ids, with_tokens)
    path = Path(run['path'])
    logs, audit = defaultdict(list), Counter()
    log_path = path / 'logs.json'
    if log_path.exists():
        with log_path.open('rb') as stream:
            for service, lines in ijson.kvitems(stream, ''):
                if service not in ids:
                    audit['unknown_log_service'] += len(lines)
                    continue
                for line in lines:
                    if re.search(r'chaosblade|pumba|fault.inject|cpu_load|network_delay|network_loss', line, re.I):
                        audit['filtered_injection_logs'] += 1
                        continue
                    try:
                        ts = adapter.log_time(line) + cfg['log_shift_seconds']
                    except ValueError:
                        audit['unparsed_logs'] += 1
                        continue
                    level = re.search(r'\b(ERROR|WARN|WARNING|INFO|error|warning|info)\b', line)
                    entry = (ts, level[0].upper() if level else 'OTHER')
                    if with_tokens:
                        entry += (log_tokens(line, cfg['app']),)
                    logs[ids[service]].append(entry)
    for entries in logs.values():
        entries.sort(key=lambda entry: entry[0])
    return logs, audit


def interval_rows(rows, start, end):
    return rows[bisect_right(rows, start, key=lambda row: row[0]):
                bisect_right(rows, end, key=lambda row: row[0])]


def fit_log_features(runs, windows, services, cfg, adapter):
    ids = {name: i for i, name in enumerate(services)}
    intervals = {name: train_intervals(rows) for name, rows in windows.items()}

    def sequences():
        for run in runs:
            if not intervals[run['name']]:
                continue
            logs, _ = read_logs(run, ids, cfg, adapter, with_tokens=True)
            for lo, hi in intervals[run['name']]:
                for rows in logs.values():
                    yield lo, hi, interval_rows(rows, lo, hi)

    model = LogFeatures(cfg.get('log_max_templates', 16), cfg.get('log_hawkes_decay', 3.0))
    model.fit(sequences)
    return model


def read_calls(path, ids, shift, audit):
    calls = []
    span_path = Path(path) / 'spans.json'
    if span_path.exists():
        with span_path.open('rb') as stream:
            seen_traces = set()
            for trace in ijson.items(stream, 'item'):
                if trace['traceID'] in seen_traces:
                    audit['duplicate_trace'] += 1
                    continue
                seen_traces.add(trace['traceID'])
                calls.extend(calls_from_trace(trace, ids, shift, audit))
    calls.sort(key=lambda c: c[0])
    return calls


def read_run_calls(run, ids, cfg, audit):
    if cfg.get('app') == re2ob.APP:
        return re2ob.read_calls(run, ids, audit)
    return read_calls(run['path'], ids, cfg['trace_shift_seconds'], audit)


def read_metrics(run, ids, cfg):
    if cfg.get('app') == re2ob.APP:
        return re2ob.read_metrics(run, ids)
    metrics = {}
    for f in (Path(run['path']) / 'metrics').glob('*.csv'):
        rows = []
        with f.open() as stream:
            for r in csv.DictReader(stream):
                rows.append([float(r['timestamp'])] + [float(r.get(k, 'nan') or 'nan') for k in METRICS])
        values = np.asarray(rows)
        metrics[ids[f.stem]] = values[np.argsort(values[:, 0], kind='stable')]
    return metrics


def read_run(run, services, cfg, adapter, log_model=None):
    ids = {s: i for i, s in enumerate(services)}
    metrics = read_metrics(run, ids, cfg)
    logs, log_audit = read_logs(run, ids, cfg, adapter, log_model is not None)
    audit = log_audit
    if log_model is not None:
        for node, rows in logs.items():
            logs[node] = [(ts, level, log_model.category(tokens)) for ts, level, tokens in rows]
        audit['log_unknown_templates'] = sum(row[2] == 0 for rows in logs.values() for row in rows)
        audit['log_template_events'] = sum(map(len, logs.values()))
    calls = read_run_calls(run, ids, cfg, audit)
    bounds = [run['meta']['start'], run['meta']['end']]
    audit = dict(audit)
    audit['bounds'] = bounds
    audit['source_fault_events'] = len(run['meta']['faults'])
    audit['fault_record'] = run['record']
    audit['metric_ranges'] = {
        services[k]: [float(v[0, 0]), float(v[-1, 0]),
                      float(np.median(np.diff(v[:, 0]))) if len(v) > 1 else None]
        for k, v in metrics.items()
    }
    audit['log_range'] = [min(x[0] for v in logs.values() for x in v), max(x[0] for v in logs.values() for x in v)] if any(logs.values()) else None
    audit['logs_within_run'] = sum(bounds[0] <= x[0] <= bounds[1] for v in logs.values() for x in v)
    if any(logs.values()) and not audit['logs_within_run']:
        raise ValueError(f'Log time alignment failed: {run["name"]}')
    audit['call_range'] = [calls[0][0], calls[-1][0]] if calls else None
    audit['calls_within_run'] = sum(bounds[0] <= c[0] <= bounds[1] for c in calls)
    if calls and audit['calls_within_run'] == 0:
        raise ValueError(f'Trace time alignment failed: {run["name"]}: {audit["call_range"]} vs {bounds}')
    return metrics, logs, calls, audit


def use_edge_sequences(cfg):
    return cfg.get('edge_sequences') or cfg.get('model', {}).get('edge_gru_hidden', 0) > 0


def make_graph(start, end, metrics, logs, calls, n, cfg, *, node_only=False, log_model=None):
    step = cfg['slice_seconds']; t = int(round((end-start)/step))
    kpi_width = len(metric_names(cfg))
    base_width = kpi_width + len(FEATURES) - len(METRICS)
    width = base_width + (log_model.size if log_model is not None else 0)
    values = np.zeros((n, t, width), dtype=np.float32)
    mask = np.zeros_like(values)
    boundaries = start + np.arange(t + 1) * step
    for node, rows in metrics.items():
        offsets = np.searchsorted(rows[:, 0], boundaries, side='right')
        for j in range(t):
            selected = rows[offsets[j]:offsets[j+1], 1:]
            if len(selected):
                valid = np.isfinite(selected)
                count = valid.sum(0)
                values[node,j,:kpi_width] = np.where(valid, selected, 0).sum(0)/np.maximum(count,1)
                mask[node,j,:kpi_width] = count > 0
    # No collector heartbeat is exported: empty log/trace slices are unknown,
    # while zero errors in a slice with observed level/status is an observed zero.
    for node, rows in logs.items():
        events = interval_rows(rows, start, end)
        if log_model is not None and events:
            intensities, observed = log_model.intensities(start, boundaries[1:], events)
            values[node, :, base_width:] = np.where(observed[:, None], intensities, 0)
            mask[node, :, base_width:] = observed[:, None]
        for ts, level, *_ in events:
            j = min(t-1, math.ceil((ts-start)/step)-1)
            values[node,j,kpi_width] += 1
            mask[node,j,kpi_width] = 1
            if level != 'OTHER': mask[node,j,kpi_width+1:kpi_width+4] = 1
            if level in ('ERROR','WARN','WARNING','INFO'):
                values[node,j,kpi_width+{'ERROR':1,'WARN':2,'WARNING':2,'INFO':3}[level]] += 1
    selected = interval_rows(calls, start, end)
    groups, nodes = defaultdict(list), defaultdict(list)
    for c in selected:
        ts,src,dst,lat,err,timeout,evidence = c
        j = min(t-1, math.ceil((ts-start)/step)-1)
        if not node_only:
            groups[src,dst].append(c)
        nodes[dst,j,kpi_width+4].append(c); nodes[src,j,kpi_width+7].append(c)
    for (node,j,k), cs in nodes.items():
        values[node,j,k:k+2] = [len(cs), np.mean([c[3] for c in cs])]
        mask[node,j,k:k+2] = 1
        errors = [c[4] for c in cs if c[4] is not None]
        if errors:
            values[node,j,k+2] = np.mean(errors); mask[node,j,k+2] = 1
    first_log_column = kpi_width if cfg.get('kpi_normalization') == 'service-zscore' else 0
    transformed = values[..., first_log_column:]
    transformed[:] = np.sign(transformed) * np.log1p(np.abs(transformed))
    data = Data(x=torch.from_numpy(np.concatenate([values,mask],-1)),
                service_id=torch.arange(n), candidate=torch.ones(n,dtype=torch.bool), num_nodes=n)
    if node_only:
        return data, []
    return add_call_edges(data, groups, start, t, cfg)


def add_call_edges(data, groups, start, t, cfg):
    """Attach observed calls and reverse messages for exactly the selected interval."""
    step = cfg['slice_seconds']
    edges, attrs, evidence = [], [], []
    for pair, cs in sorted(groups.items()):
        latency = [c[3] for c in cs]; errors = [c[4] for c in cs if c[4] is not None]; timeouts = [c[5] for c in cs if c[5] is not None]
        edges.append(pair)
        attrs.append([*np.log1p([len(cs),np.mean(latency),np.quantile(latency,.5),np.quantile(latency,.95)]), np.mean(errors) if errors else 0, np.mean(timeouts) if timeouts else 0, bool(errors), bool(timeouts), 1])
        evidence.append({'caller':pair[0], 'callee':pair[1], 'count':len(cs), 'example':cs[0][6]})
    original = torch.tensor(edges, dtype=torch.long).reshape(-1,2).t().contiguous()
    edge_attr = torch.tensor(attrs, dtype=torch.float32).reshape(-1,len(EDGE_FEATURES))
    edge_index = original.clone()
    if cfg.get('bidirectional',True):
        reverse = edge_attr.clone(); reverse[:,-1] = -1
        edge_index = torch.cat([original, original.flip(0)],1)
        edge_attr = torch.cat([edge_attr,reverse],0)
    data.edge_index = edge_index
    data.edge_attr = edge_attr
    data.original_edge_index = original
    if use_edge_sequences(cfg):
        data.edge_sequence = edge_sequences(groups, start, step, t)
        data.edge_sequence_count = len(groups)
        # Local zero-based row IDs. Artificial reverse messages share the source call.
        data.edge_sequence_id = torch.arange(len(groups)).repeat(2 if cfg.get('bidirectional', True) else 1)
    return data, evidence


def event_windows(runs, services, cfg, limit):
    if limit < 0:
        raise ValueError('Window limit must be nonnegative')
    adapter = TTAdapter if cfg['app'] == 'TT' else SNAdapter
    segments, assignments = event_split.segments_for_events(runs, cfg, adapter.fault_service, services)
    windows, dropped = plan_windows(runs, segments, services, cfg, limit)
    audit = event_split.audit_events(windows, assignments, services, cfg.get('event_ratio', event_split.EQUAL))
    return windows, segments, dropped, assignments, audit


def matched_windows(runs, services, cfg, source_meta, source_rows):
    if source_meta['services'] != services or window_identity(source_rows) != source_meta['source_windows']:
        raise ValueError('Eadro service catalog or source manifest does not match')
    limit = source_meta['smoke_limit_per_group']
    if source_meta['split_policy'] == event_split.POLICY:
        windows, segments, dropped, assignments, _ = event_windows(runs, services, cfg, limit)
        if source_meta['event_assignments'] != assignments:
            raise ValueError('Fault event assignments differ from source cache')
    elif source_meta['split_policy'] == 'run-temporal':
        segments = run_temporal_segments(runs, source_meta['requested_test_ratio'])
        windows, dropped = plan_windows(runs, segments, services, cfg, limit)
    else:
        segments = {r['name']: [(None, r['meta']['start'], r['meta']['end'])] for r in runs}
        planned, dropped = plan_windows(runs, segments, services, cfg, limit)
        selection = {(r['run'], r['end']): r['split'] for r in source_rows}
        windows = {
            name: [dict(r, split=selection[name, r['end']]) for r in rows if (name, r['end']) in selection]
            for name, rows in planned.items()
        }
    if window_identity(r for rows in windows.values() for r in rows) != source_meta['source_windows']:
        raise ValueError('Raw data does not reproduce the Eadro windows, order or labels')
    return windows, segments, dropped


def preprocess(cfg, out, limit=0, eadro_window_cache=None, split_policy=None):
    cfg = protocol_config(cfg, cfg.get('protocol', 'run'))
    if split_policy is not None:
        if split_policy not in ('upstream-random', event_split.POLICY) or cfg['protocol'] != 'eadro':
            raise ValueError('upstream-random and fault-event require --protocol eadro')
        if eadro_window_cache is not None or cfg.get('development_fold') is not None:
            raise ValueError('Choose a split policy, a source cache, or a development fold')
        cfg['split_strategy'] = MATCHED_WINDOW_POLICIES[split_policy]
        if split_policy == event_split.POLICY:
            cfg.setdefault('event_fold', 1)
    source_meta = None
    if eadro_window_cache is not None:
        source = Path(eadro_window_cache)
        source_meta = json.loads((source / 'metadata.json').read_text())
        source_policy = source_meta.get('split_policy')
        if (cfg['protocol'] != 'eadro' or source_meta.get('format') != 'eadro_v1'
                or source_policy not in MATCHED_WINDOW_POLICIES or source_meta.get('app') != cfg['app']):
            raise ValueError('Expected a compatible Eadro split cache for the same app and --protocol eadro')
        for key in ('window_seconds', 'slice_seconds', 'stride_seconds', 'positive_overlap'):
            if cfg[key] != source_meta['config'][key]:
                raise ValueError(f'Eadro window config mismatch: {key}')
        if limit:
            raise ValueError('Matched caches inherit the source window limit')
        if cfg.get('development_fold') is not None:
            raise ValueError('Matched caches inherit the source validation split')
        limit = source_meta['smoke_limit_per_group']
        cfg['split_strategy'] = MATCHED_WINDOW_POLICIES[source_policy]
        if source_policy == event_split.POLICY:
            cfg.update(event_fold=source_meta['config']['event_fold'], seed=source_meta['config']['seed'],
                       event_ratio=source_meta['config'].get('event_ratio', event_split.EQUAL))
        source_rows = json.loads((source / 'manifest.json').read_text())
    out = create_cache(out)
    if (out/'manifest.json').exists():
        raise FileExistsError(f'{out}/manifest.json exists; use a fresh cache directory')
    if not (cfg['window_seconds'] > 0 and cfg['slice_seconds'] > 0 and cfg['stride_seconds'] > 0 and 0 < cfg.get('positive_overlap',1) <= 1):
        raise ValueError('Invalid window/slice/stride/overlap')
    if cfg['window_seconds'] % cfg['slice_seconds']:
        raise ValueError('window must be divisible by slice')
    runs = discover(cfg,out)
    services = service_catalog(runs, cfg)
    adapter = None if cfg['app'] == re2ob.APP else (TTAdapter if cfg['app'] == 'TT' else SNAdapter)
    mode = cfg.get('log_features', 'levels')
    if mode not in ('levels', 'drain_hawkes'):
        raise ValueError('log_features must be levels or drain_hawkes')
    cfg['log_features'] = mode
    normalization = cfg.setdefault('kpi_normalization', 'global-log1p')
    if normalization not in KPI_NORMALIZATIONS:
        raise ValueError(f'Unknown KPI normalization: {normalization}')
    kpi_stats = (ServiceKPIStats(len(services), len(metric_names(cfg)))
                 if normalization == 'service-zscore' else None)
    if cfg['app'] == re2ob.APP:
        windows, segments, dropped = re2ob.plan_windows(runs, services, cfg, limit)
    elif source_meta is not None:
        windows, segments, dropped = matched_windows(runs, services, cfg, source_meta, source_rows)
    elif split_policy == event_split.POLICY:
        windows, segments, dropped, assignments, audit = event_windows(runs, services, cfg, limit)
    elif split_policy == 'upstream-random':
        segments = {r['name']: [(None, r['meta']['start'], r['meta']['end'])] for r in runs}
        windows, dropped = plan_windows(runs, segments, services, cfg, limit)
        discarded = upstream_split(windows, cfg.get('seed', 42), .3)
    else:
        segments = split_segments(runs, cfg['protocol'], cfg.get('development_fold'))
        windows, dropped = plan_windows(runs, segments, services, cfg, limit)
    if {row['split'] for rows in windows.values() for row in rows} != {'train', 'val', 'test'}:
        raise ValueError('Empty split')
    log_model = None
    if mode == 'drain_hawkes':
        print('Fitting Drain templates and Hawkes parameters on training intervals', flush=True)
        log_model = fit_log_features(runs, windows, services, cfg, adapter)
    features = node_feature_names(cfg) + (log_model.names if log_model is not None else [])
    width = len(features)
    manifest, audits = [], {}
    total = np.zeros(width)
    square, count = total.copy(), total.copy()
    for run in runs:
        name = run['name']
        print('reading', name, flush=True)
        metrics, logs, calls, audits[name] = read_run(run, services, cfg, adapter, log_model)
        if kpi_stats is not None:
            kpi_stats.update(metrics, train_intervals(windows[name]))
        for row in windows[name]:
            start, end = row['start'], row['end']
            graph, evidence = make_graph(start, end, metrics, logs, calls, len(services), cfg,
                                         log_model=log_model)
            graph.y = torch.tensor([row['y']], dtype=torch.float32)
            graph.target = torch.tensor([row['target']], dtype=torch.long)
            graph.window_id = f'{name}:{end:.3f}'
            filename = f'window_{len(manifest):06d}.pt'
            torch.save(graph, out / filename)
            x = graph.x.numpy()
            values, mask = x[..., :width], x[..., width:]
            manifest.append(dict(row, file=filename, coverage=mask.mean((0, 1)).tolist(), edges=evidence))
            if row['split'] == 'train':
                total += (values * mask).sum((0, 1), dtype=np.float64)
                square += (values * values * mask).sum((0, 1), dtype=np.float64)
                count += mask.sum((0, 1), dtype=np.float64)
    mean=total/np.maximum(count,1); std=np.sqrt(np.maximum(square/np.maximum(count,1)-mean**2,1e-6))
    summary={}
    for s in ['train','val','test']:
        ms=[m for m in manifest if m['split']==s]
        summary[s]=dict(windows=len(ms),positive=sum(m['y'] for m in ms),negative=sum(1-m['y'] for m in ms),events=len({e for m in ms for e in m['event_ids']}),localization=sum(m['target']>=0 for m in ms),root_causes=dict(Counter(services[m['target']] for m in ms if m['target']>=0)),statuses=dict(Counter(m['status'] for m in ms)),coverage=np.mean([m['coverage'] for m in ms],axis=0).tolist())
    meta = dict(config=cfg, services=services, features=features, edge_features=EDGE_FEATURES,
                mean=mean.tolist(), std=std.tolist(), smoke_limit_per_group=limit)
    if use_edge_sequences(cfg):
        meta['edge_sequence_features'] = EDGE_SEQUENCE_FEATURES
    if log_model is not None:
        meta['log_model'] = log_model.metadata()
    if kpi_stats is not None:
        meta['kpi_statistics'] = kpi_stats.metadata()
    if source_meta is not None:
        meta['source_windows'] = source_meta['source_windows']
        meta['split_audit'] = source_meta['split_audit']
        if source_meta['split_policy'] == event_split.POLICY:
            meta['event_assignments'] = source_meta['event_assignments']
        if source_meta['split_policy'] == 'run-temporal':
            meta['requested_test_ratio'] = source_meta['requested_test_ratio']
            meta['validation_fraction_of_training_pool'] = source_meta['validation_fraction_of_training_pool']
    elif cfg['app'] == re2ob.APP:
        meta['source_windows'] = window_identity(manifest)
        meta['split_audit'] = audit_split(windows, include_validation=True)
        meta['re2ob_cases'] = dict(Counter(run['split'] for run in runs))
    elif split_policy == event_split.POLICY:
        meta.update(source_windows=window_identity(manifest), split_audit=audit,
                    event_assignments=assignments)
    elif split_policy == 'upstream-random':
        meta['source_windows'] = window_identity(manifest)
        meta['split_audit'] = dict(audit_split(windows), discarded_by_rounding=discarded)
    dump(out/'manifest.json', manifest)
    dump(out/'metadata.json', meta)
    dump(out/'audit.json',dict(runs=audits, segments=segments, dropped=dict(dropped), summary=summary))
    print(json.dumps(summary,ensure_ascii=False))


class WindowDataset(torch.utils.data.Dataset):
    def __init__(self, root, split, static_topology=False):
        self.root=Path(root);self.meta=json.loads((self.root/'metadata.json').read_text());self.rows=[m for m in json.loads((self.root/'manifest.json').read_text()) if m['split']==split]
        check_cache_protocol(self.meta)
        self.normalizer = NodeNormalizer(self.meta)
        self.topology = None
        if static_topology:
            if self.meta['config']['app'] != 'TT':
                raise ValueError('Static topology currently supports TT only')
            self.topology = TTTopology(self.meta['services'], self.meta['config'].get('bidirectional', True))
    def __len__(self): return len(self.rows)
    def __getitem__(self,i):
        d=torch.load(self.root/self.rows[i]['file'],weights_only=False)
        self.normalizer(d.x, d.service_id)
        if not torch.isfinite(d.x).all():raise ValueError('Nonfinite input')
        return self.topology(d) if self.topology is not None else d
