"""Read Eadro exports one run at a time; cache one graph per window."""
import csv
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
from .topology import TTTopology

METRICS = ['cpu_usage_system', 'cpu_usage_total', 'cpu_usage_user', 'memory_usage', 'memory_working_set', 'rx_bytes', 'tx_bytes']
FEATURES = METRICS + ['log_count', 'log_error', 'log_warn', 'log_info'] + ['in_count', 'in_latency_ms', 'in_error_rate', 'out_count', 'out_latency_ms', 'out_error_rate']
EDGE_FEATURES = ['log1p_count', 'log1p_mean_ms', 'log1p_p50_ms', 'log1p_p95_ms', 'error_rate', 'timeout_rate', 'error_observed', 'timeout_observed', 'direction']


def protocol_config(cfg, protocol):
    result = dict(cfg, protocol=protocol)
    if protocol == 'eadro':
        result.update(window_seconds=10, slice_seconds=1, stride_seconds=1)
    elif protocol != 'run':
        raise ValueError(f'Unknown protocol: {protocol}')
    return result


def random_window_splits(size, seed):
    """Reserve 30% for test and 10% of the remaining pool for validation."""
    order = np.random.default_rng(seed).permutation(size)
    test_size = int(size * .3)
    train_pool = size - test_size
    val_size = max(1, int(train_pool * .1))
    splits = ['train'] * size
    for index in order[train_pool - val_size:train_pool]:
        splits[index] = 'val'
    for index in order[train_pool:]:
        splits[index] = 'test'
    return splits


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


def read_run(run, services, cfg, adapter):
    ids = {s: i for i, s in enumerate(services)}
    path = Path(run['path'])
    metrics, logs, calls = {}, defaultdict(list), []
    audit = Counter()
    for f in (path / 'metrics').glob('*.csv'):
        rows = []
        with f.open() as stream:
            for r in csv.DictReader(stream):
                rows.append([float(r['timestamp'])] + [float(r.get(k, 'nan') or 'nan') for k in METRICS])
        values = np.asarray(rows)
        metrics[ids[f.stem]] = values[np.argsort(values[:, 0], kind='stable')]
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
                    logs[ids[service]].append((ts, level[0].upper() if level else 'OTHER'))
    span_path = path / 'spans.json'
    if span_path.exists():
        with span_path.open('rb') as stream:
            seen_traces = set()
            for trace in ijson.items(stream, 'item'):
                if trace['traceID'] in seen_traces:
                    audit['duplicate_trace'] += 1
                    continue
                seen_traces.add(trace['traceID'])
                calls.extend(calls_from_trace(trace, ids, cfg['trace_shift_seconds'], audit))
    for entries in logs.values():
        entries.sort(key=lambda entry: entry[0])
    calls.sort(key=lambda c: c[0])
    bounds = [run['meta']['start'], run['meta']['end']]
    audit = dict(audit)
    audit['bounds'] = bounds
    audit['source_fault_events'] = len(run['meta']['faults'])
    audit['fault_record'] = run['record']
    audit['metric_ranges'] = {services[k]: [float(v[:, 0].min()), float(v[:, 0].max()), float(np.median(np.diff(v[:, 0])))] for k,v in metrics.items()}
    audit['log_range'] = [min(x[0] for v in logs.values() for x in v), max(x[0] for v in logs.values() for x in v)] if any(logs.values()) else None
    audit['logs_within_run'] = sum(bounds[0] <= x[0] <= bounds[1] for v in logs.values() for x in v)
    if any(logs.values()) and not audit['logs_within_run']:
        raise ValueError(f'Log time alignment failed: {run["name"]}')
    audit['call_range'] = [calls[0][0], calls[-1][0]] if calls else None
    audit['calls_within_run'] = sum(bounds[0] <= c[0] <= bounds[1] for c in calls)
    if calls and audit['calls_within_run'] == 0:
        raise ValueError(f'Trace time alignment failed: {run["name"]}: {audit["call_range"]} vs {bounds}')
    return metrics, logs, calls, audit


def make_graph(start, end, metrics, logs, calls, n, cfg, *, node_only=False):
    step = cfg['slice_seconds']; t = int(round((end-start)/step))
    values = np.zeros((n, t, len(FEATURES)), dtype=np.float32)
    mask = np.zeros_like(values)
    boundaries = start + np.arange(t + 1) * step
    for node, rows in metrics.items():
        offsets = np.searchsorted(rows[:, 0], boundaries, side='right')
        for j in range(t):
            selected = rows[offsets[j]:offsets[j+1], 1:]
            if len(selected):
                valid = np.isfinite(selected)
                count = valid.sum(0)
                values[node,j,:7] = np.where(valid, selected, 0).sum(0)/np.maximum(count,1)
                mask[node,j,:7] = count > 0
    # No collector heartbeat is exported: empty log/trace slices are unknown,
    # while zero errors in a slice with observed level/status is an observed zero.
    def within_window(rows):
        return rows[bisect_right(rows, start, key=lambda row: row[0]):
                    bisect_right(rows, end, key=lambda row: row[0])]

    for node, rows in logs.items():
        for ts, level in within_window(rows):
            j = min(t-1, math.ceil((ts-start)/step)-1)
            values[node,j,7] += 1
            mask[node,j,7] = 1
            if level != 'OTHER': mask[node,j,8:11] = 1
            if level in ('ERROR','WARN','WARNING','INFO'):
                values[node,j,{'ERROR':8,'WARN':9,'WARNING':9,'INFO':10}[level]] += 1
    selected = within_window(calls)
    groups, nodes = defaultdict(list), defaultdict(list)
    for c in selected:
        ts,src,dst,lat,err,timeout,evidence = c
        j = min(t-1, math.ceil((ts-start)/step)-1)
        if not node_only:
            groups[src,dst].append(c)
        nodes[dst,j,11].append(c); nodes[src,j,14].append(c)
    for (node,j,k), cs in nodes.items():
        values[node,j,k:k+2] = [len(cs), np.mean([c[3] for c in cs])]
        mask[node,j,k:k+2] = 1
        errors = [c[4] for c in cs if c[4] is not None]
        if errors:
            values[node,j,k+2] = np.mean(errors); mask[node,j,k+2] = 1
    values = np.sign(values)*np.log1p(np.abs(values))
    data = Data(x=torch.from_numpy(np.concatenate([values,mask],-1)),
                service_id=torch.arange(n), candidate=torch.ones(n,dtype=torch.bool), num_nodes=n)
    if node_only:
        return data, []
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
    return data, evidence


def preprocess(cfg, out, limit=0):
    out = Path(out); out.mkdir(parents=True,exist_ok=True)
    if (out/'manifest.json').exists():
        raise FileExistsError(f'{out}/manifest.json exists; use a fresh cache directory')
    if not (cfg['window_seconds'] > 0 and cfg['slice_seconds'] > 0 and cfg['stride_seconds'] > 0 and 0 < cfg.get('positive_overlap',1) <= 1):
        raise ValueError('Invalid window/slice/stride/overlap')
    if cfg['window_seconds'] % cfg['slice_seconds']:
        raise ValueError('window must be divisible by slice')
    runs = discover(cfg,out)
    services = sorted({f.stem for r in runs for f in (Path(r['path'])/'metrics').glob('*.csv')})
    adapter = TTAdapter if cfg['app']=='TT' else SNAdapter
    fault_runs = [r for r in runs if not r['normal']]
    dense = cfg.get('protocol', 'run') == 'eadro'
    if not dense and len(fault_runs)<3: raise ValueError('Need >=3 independent fault runs')
    # Chronological run split; never randomly split overlapping windows.
    a = max(1,int(len(fault_runs)*.6)); b = max(a+1,int(len(fault_runs)*.8))
    assignment = {r['name']: ('train' if i<a else 'val' if i<b else 'test') for i,r in enumerate(fault_runs)}
    manifest, audits, dropped = [], {}, Counter()
    for run in runs:
        print('reading',run['name'],flush=True)
        metrics, logs, calls, audit = read_run(run,services,cfg,adapter)
        audits[run['name']] = audit
        faults = [dict(f,target=services.index(adapter.fault_service(f['name'])) if adapter.fault_service(f['name']) in services else -1) for f in run['meta']['faults']]
        low, high = run['meta']['start'], run['meta']['end']
        # Normal runs have no fault events: disjoint time groups, with windows
        # entirely inside their group (no shared telemetry across splits).
        if dense:
            segments = [(None, low, high)]
        else:
            segments = [('train',low,low+(high-low)*.6),('val',low+(high-low)*.6,low+(high-low)*.8),('test',low+(high-low)*.8,high)] if run['normal'] else [(assignment[run['name']],low,high)]
        for split, lo, hi in segments:
            count = 0
            for end in np.arange(math.ceil(lo)+cfg['window_seconds'], hi, cfg['stride_seconds']):
                start = float(end-cfg['window_seconds']); end=float(end)
                y,target,events,status = label_window(start,end,faults,run['normal'],cfg.get('positive_overlap',1.0))
                if y is None:
                    dropped[status]+=1; continue
                if limit and count>=limit: break
                graph,evidence = make_graph(start,end,metrics,logs,calls,len(services),cfg)
                graph.y=torch.tensor([y],dtype=torch.float32); graph.target=torch.tensor([target],dtype=torch.long)
                graph.window_id=f'{run["name"]}:{end:.3f}'
                filename=f'window_{len(manifest):06d}.pt';torch.save(graph,out/filename)
                manifest.append(dict(file=filename,split=split,run=run['name'],start=start,end=end,y=y,target=target,status=status,event_ids=[f'{run["name"]}:{i}' for i in events],coverage=graph.x[...,len(FEATURES):].mean((0,1)).tolist(),edges=evidence))
                count+=1
    if dense:
        for row, split in zip(manifest, random_window_splits(len(manifest), cfg.get('seed', 42)), strict=True):
            row['split'] = split
    if any(not any(m['split']==s for m in manifest) for s in ['train','val','test']): raise ValueError('Empty split')
    total=np.zeros(len(FEATURES)); square=total.copy(); count=total.copy()
    for m in manifest:
        if m['split']!='train':continue
        x=torch.load(out/m['file'],weights_only=False).x.numpy();v=x[...,:len(FEATURES)];mask=x[...,len(FEATURES):]
        total+=(v*mask).sum((0,1));square+=(v*v*mask).sum((0,1));count+=mask.sum((0,1))
    mean=total/np.maximum(count,1); std=np.sqrt(np.maximum(square/np.maximum(count,1)-mean**2,1e-6))
    summary={}
    for s in ['train','val','test']:
        ms=[m for m in manifest if m['split']==s]
        summary[s]=dict(windows=len(ms),positive=sum(m['y'] for m in ms),negative=sum(1-m['y'] for m in ms),events=len({e for m in ms for e in m['event_ids']}),localization=sum(m['target']>=0 for m in ms),root_causes=dict(Counter(services[m['target']] for m in ms if m['target']>=0)),statuses=dict(Counter(m['status'] for m in ms)),coverage=np.mean([m['coverage'] for m in ms],axis=0).tolist())
    dump(out/'manifest.json',manifest);dump(out/'metadata.json',dict(config=cfg,services=services,features=FEATURES,edge_features=EDGE_FEATURES,mean=mean.tolist(),std=std.tolist(),smoke_limit_per_group=limit))
    dump(out/'audit.json',dict(runs=audits,dropped=dict(dropped),summary=summary))
    print(json.dumps(summary,ensure_ascii=False))


class WindowDataset(torch.utils.data.Dataset):
    def __init__(self, root, split, static_topology=False):
        self.root=Path(root);self.meta=json.loads((self.root/'metadata.json').read_text());self.rows=[m for m in json.loads((self.root/'manifest.json').read_text()) if m['split']==split]
        self.mean = torch.tensor(self.meta['mean'])
        self.std = torch.tensor(self.meta['std'])
        self.topology = None
        if static_topology:
            if self.meta['config']['app'] != 'TT':
                raise ValueError('Static topology currently supports TT only')
            self.topology = TTTopology(self.meta['services'], self.meta['config'].get('bidirectional', True))
    def __len__(self): return len(self.rows)
    def __getitem__(self,i):
        d=torch.load(self.root/self.rows[i]['file'],weights_only=False)
        f=len(FEATURES); mask=d.x[...,f:];d.x[...,:f]=((d.x[...,:f]-self.mean)/self.std).float()*mask
        if not torch.isfinite(d.x).all():raise ValueError('Nonfinite input')
        return self.topology(d) if self.topology is not None else d
