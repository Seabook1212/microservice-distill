"""Recover Jaeger instance graphs and generate TVDiag's three alert vocabularies."""

import csv
from collections import Counter, defaultdict
from pathlib import Path
from urllib.parse import quote

import ijson
import numpy as np
from sklearn.ensemble import IsolationForest

from teacher.data import METRICS, interval_rows, read_logs, train_intervals
from teacher.log_features import Drain


MODALITIES = ('metric', 'trace', 'log')


def instance_key(service, instance):
    return f'{quote(service, safe="")}@{quote(instance, safe="")}'


def tags(item):
    return {tag['key']: tag['value'] for tag in item.get('tags', ())}


def read_instance_run(run, cfg, adapter):
    """Keep endpoints and operation names until window graphs have been constructed."""
    path = Path(run['path'])
    metrics = {}
    for file in sorted((path / 'metrics').glob('*.csv')):
        with file.open() as stream:
            rows = [[float(row['timestamp']), *(float(row.get(k) or 'nan') for k in METRICS)]
                    for row in csv.DictReader(stream)]
        metrics[file.stem] = sorted(rows)

    nodes, observations, calls = {}, set(), []
    audit = Counter()
    traces = path / 'spans.json'
    if traces.exists():
        with traces.open('rb') as stream:
            seen = set()
            for trace in ijson.items(stream, 'item'):
                if trace['traceID'] in seen:
                    audit['duplicate_traces'] += 1
                    continue
                seen.add(trace['traceID'])
                endpoints = {}
                for key, process in trace['processes'].items():
                    attributes = tags(process)
                    host = attributes.get('service.instance.id') or attributes.get('hostname')
                    service = process['serviceName']
                    if not host:
                        audit['process_without_instance'] += 1
                        continue
                    instance = instance_key(service, str(host))
                    endpoints[key] = instance
                    nodes[instance] = (service, str(host))
                spans = {span['spanID']: span for span in trace['spans']}
                for child in spans.values():
                    callee = endpoints.get(child['processID'])
                    if callee is None:
                        continue
                    latency = float(child['duration'])
                    end = (float(child['startTime']) + latency) / 1e6 + cfg['trace_shift_seconds']
                    observations.add((end, callee))
                    attributes = tags(child)
                    status = str(attributes.get('http.status_code', ''))
                    if not status.isdecimal():
                        status = 'error' if str(attributes.get('error', '')).lower() == 'true' else None
                    operation = quote(str(child.get('operationName') or '<unknown>'), safe='')
                    parents = {ref['spanID'] for ref in child.get('references', ())
                               if ref['refType'] == 'CHILD_OF' and ref['traceID'] == child['traceID']}
                    for parent_id in sorted(parents):
                        parent = spans.get(parent_id)
                        if parent is None:
                            audit['missing_parent'] += 1
                            continue
                        caller = endpoints.get(parent['processID'])
                        if caller and caller != callee:
                            calls.append((end, caller, callee, operation, latency / 1000, status))
    by_service = defaultdict(list)
    for key, (service, _) in nodes.items():
        by_service[service].append(key)
    log_ids = {service: service for service in by_service}
    logs, log_audit = read_logs(run, log_ids, cfg, adapter, with_tokens=True)
    audit.update(log_audit)
    singletons = {service: keys[0] for service, keys in by_service.items() if len(keys) == 1}
    audit['ambiguous_metric_services'] = sum(len(keys) > 1 and service in metrics
                                             for service, keys in by_service.items())
    audit['ambiguous_log_services'] = sum(len(keys) > 1 and bool(logs.get(service))
                                          for service, keys in by_service.items())
    audit['metric_services_without_trace_instance'] = len(metrics.keys() - by_service.keys())
    audit['trace_instances'] = len(nodes)
    return dict(nodes=nodes, singletons=singletons, metrics=metrics, logs=dict(logs),
                observations=sorted(observations), calls=sorted(calls, key=lambda row: row[0]),
                audit=dict(audit))


class TraceDetector:
    """Isolation Forest per directed invocation and operation, with status alerts."""

    def __init__(self, seed, contamination, min_samples):
        self.seed = seed
        self.contamination = contamination
        self.min_samples = min_samples
        self.forests = {}
        self.latency = {}
        self.status = {}

    def fit(self, examples):
        for pair, values in examples.items():
            counts = Counter(status for _, status in values if status is not None)
            self.status[pair] = counts
            times = np.asarray([latency for latency, _ in values])
            if len(times) >= self.min_samples and times.min() < times.max():
                model = IsolationForest(contamination=self.contamination, random_state=self.seed)
                model.fit(times[:, None])
                self.forests[pair] = model
                # Only high-latency outliers represent performance degradation.
                self.latency[pair] = float(np.median(times))

    def trace_alerts(self, calls):
        """Classify each distinct observation once, then index alerts by timestamp."""
        groups = defaultdict(list)
        for call in calls:
            groups[call[1:4]].append(call)
        alerts = []
        for pair, group in groups.items():
            latencies = np.asarray([call[4] for call in group])
            degraded = np.zeros(len(group), dtype=bool)
            if pair in self.forests:
                degraded = ((self.forests[pair].predict(latencies[:, None]) == -1)
                            & (latencies > self.latency[pair]))
            counts = self.status.get(pair, {})
            total = sum(counts.values())
            for call, slow in zip(group, degraded):
                ts, src, dst, operation, _, status = call
                if slow:
                    alerts.append((ts, src, dst, f'{dst}&{src}&{operation}&PD'))
                if status is not None and (status == 'error' or int(status) >= 400
                                           or total >= self.min_samples
                                           and counts.get(status, 0) / total <= self.contamination):
                    alerts.append((ts, src, dst, f'{dst}&{src}&{operation}&{status}'))
        return sorted(alerts)


def historical_samples(runs, rows_by_run, trace_detector):
    """Fit detector statistics and Drain only on the union of training intervals."""
    metric_samples, pairs = defaultdict(list), defaultdict(list)
    drain = Drain()
    for name, run in runs():
        for start, end in train_intervals(rows_by_run[name]):
            for service, rows in run['metrics'].items():
                node = run['singletons'].get(service)
                selected = interval_rows(rows, start, end)
                if node and selected:
                    metric_samples[node].append(np.asarray(selected)[:, 1:])
            for service, rows in run['logs'].items():
                if service in run['singletons']:
                    for _, _, tokens in interval_rows(rows, start, end):
                        if tokens:
                            drain.match(tokens, training=True)
            for _, src, dst, operation, latency, status in interval_rows(run['calls'], start, end):
                pairs[src, dst, operation].append((latency, status))
    metric_stats = {}
    for node, blocks in metric_samples.items():
        data = np.concatenate(blocks)
        finite = np.isfinite(data)
        counts = finite.sum(0)
        mean = np.where(finite, data, 0).sum(0) / counts.clip(min=1)
        std = np.sqrt(np.square(np.where(finite, data - mean, 0)).sum(0) / counts.clip(min=1))
        metric_stats[node] = mean, std, counts
    trace_detector.fit(pairs)

    frequencies = Counter()
    for name, run in runs():
        for start, end in train_intervals(rows_by_run[name]):
            for service, rows in run['logs'].items():
                if service in run['singletons']:
                    frequencies.update(drain.match(tokens) for _, _, tokens in interval_rows(rows, start, end)
                                       if tokens)
    frequencies.pop(None, None)
    low_frequency = sorted(frequencies, key=lambda index: (frequencies[index], index))
    rare = set(low_frequency[:(len(low_frequency) + 1) // 2])
    return metric_stats, drain, rare


def window_alerts(run, row, metric_stats, drain, rare, trace_alerts):
    start, end = row['start'], row['end']
    documents = defaultdict(lambda: {name: set() for name in MODALITIES})
    for _, node in interval_rows(run['observations'], start, end):
        documents[node]
    edges = {(src, dst) for _, src, dst, *_ in interval_rows(run['calls'], start, end)}
    for src, dst in edges:
        documents[src]
        documents[dst]
    for _, src, dst, token in interval_rows(trace_alerts, start, end):
        documents[src]['trace'].add(token)
        documents[dst]['trace'].add(token)
    for service, node in run['singletons'].items():
        metrics = interval_rows(run['metrics'].get(service, ()), start, end)
        if metrics:
            documents[node]
        if metrics and node in metric_stats:
            latest = np.asarray(metrics[-1][1:])
            mean, std, count = metric_stats[node]
            observed = np.isfinite(latest) & (count >= 2)
            for direction, condition in [('up', latest > mean + 3 * std),
                                         ('down', latest < mean - 3 * std)]:
                for i in np.flatnonzero(observed & condition):
                    documents[node]['metric'].add(f'{node}&{METRICS[i]}&{direction}')
        for _, level, tokens in interval_rows(run['logs'].get(service, ()), start, end):
            documents[node]
            template = drain.match(tokens) if tokens else None
            if level == 'ERROR' or template in rare:
                token = 'unknown' if template is None else str(template)
                documents[node]['log'].add(f'{node}&{token}')
    return {node: {name: sorted(words) for name, words in modalities.items()}
            for node, modalities in documents.items()}, sorted(edges)


def resolve_root(fault, adapter, run):
    service = adapter.fault_service(fault['name'])
    nodes = run['nodes']
    exact = [node for node, (_, instance) in nodes.items() if instance == fault['name']]
    if len(exact) == 1:
        return exact[0]
    # The exports name injected containers by compose slot, and Jaeger identifies
    # them by hostname. Only slot one in a uniquely observed service can be joined.
    if fault['name'].endswith(('_1', '-1')):
        named = [node for node, (_, instance) in nodes.items() if instance == service]
        if len(named) == 1:
            return named[0]
        return run['singletons'].get(service)
    return None
