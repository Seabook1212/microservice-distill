"""Join cached telemetry to the original single-injection annotations."""

import hashlib
import json
from collections import Counter
from pathlib import Path

import torch
from torch.utils.data import Dataset
from torch_geometric.data import Data
from torch_geometric.utils import to_undirected

from teacher.data import FEATURES, METRICS, SNAdapter, TTAdapter, check_cache_protocol, window_identity
from teacher.normalization import NodeNormalizer
from teacher.topology import TTTopology


NATIVE_FORMAT = 'tvdiag_instance_fasttext_v1'


def modality_columns(features):
    """Select each modality's values and observation masks from Teacher order."""
    if features[:len(FEATURES)] != FEATURES:
        raise ValueError('Expected Teacher feature order in cache metadata')
    log_start = len(METRICS)
    trace_start = FEATURES.index('in_count')
    width = len(features)
    modalities = dict(metric=list(range(log_start)),
                      trace=list(range(trace_start, len(FEATURES))),
                      log=list(range(log_start, trace_start)) + list(range(len(FEATURES), width)))
    return {name: cols + [i + width for i in cols] for name, cols in modalities.items()}


def fault_records(data_root):
    records = {}
    for path in (Path(data_root) / 'data').glob('*.fault-*.json'):
        run = path.name.replace('.fault-', '.').removesuffix('.json')
        records[run] = json.loads(path.read_text())['faults']
    if not records:
        raise ValueError(f'No fault records under {Path(data_root) / "data"}. Pass --data-root.')
    return records


class IncidentCache:
    def __init__(self, cache, data_root=None, static_topology=False, with_labels=True):
        self.path = Path(cache)
        self.meta = json.loads((self.path / 'metadata.json').read_text())
        cfg = self.meta['config']
        self.app = cfg['app']
        self.native = self.meta.get('format') == NATIVE_FORMAT
        if self.native:
            dim = self.meta['embedding_dim']
            self.services = self.meta['instance_catalog']
            self.instance_services = self.meta['instance_services']
            self.columns = {name: list(range(i * dim, (i + 1) * dim))
                            for i, name in enumerate(('metric', 'trace', 'log'))}
            self.steps = 1
            self.input_width = 3 * dim
            self.normalizer = None
        else:
            check_cache_protocol(self.meta)
            self.services = self.meta['services']
            self.instance_services = None
            self.columns = modality_columns(self.meta['features'])
            self.steps = round(cfg['window_seconds'] / cfg['slice_seconds'])
            self.input_width = 2 * len(self.meta['features'])
            self.normalizer = NodeNormalizer(self.meta)
        self.topology = None
        if static_topology:
            if self.native:
                raise ValueError('Instance caches use the observed Jaeger correlation graph')
            if self.app != 'TT':
                raise ValueError('--static-topology is only available for TrainTicket')
            self.topology = TTTopology(self.services, cfg.get('bidirectional', True))

        source = json.loads((self.path / 'manifest.json').read_text())
        self.source_windows = window_identity(source)
        self.feature_signature = hashlib.sha256(
            json.dumps(self.meta, sort_keys=True).encode()
        ).hexdigest()
        fields = ('file', 'start', 'end', 'run', 'split', 'event_ids', 'y', 'target')
        if self.native:
            fields += ('root_service', 'fault_type')
        self.rows = {r['file']: {k: r[k] for k in fields} for r in source}
        if not with_labels:
            return

        records = None if self.native else fault_records(data_root or cfg['data_root'])
        adapter = TTAdapter if self.app == 'TT' else SNAdapter
        self.incidents = {split: [] for split in ('train', 'val', 'test')}
        self.excluded = Counter()
        for row in self.rows.values():
            split = row['split']
            if row['y'] != 1 or len(row['event_ids']) != 1:
                self.excluded[split] += 1
                continue
            if self.native:
                self.incidents[split].append(row)
                continue
            event = row['event_ids'][0]
            run, index = event.rsplit(':', 1)
            try:
                if run != row['run'] or int(index) < 0:
                    raise ValueError()
                fault = records[run][int(index)]
            except (ValueError, KeyError, IndexError) as exc:
                raise ValueError(f'Missing or invalid injection annotation for {event}') from exc
            service = adapter.fault_service(fault['name'])
            expected = self.services[row['target']] if row['target'] >= 0 else None
            overlap = min(row['end'], fault['start'] + fault['duration']) - max(row['start'], fault['start'])
            fraction = overlap / (row['end'] - row['start'])
            if (expected != (service if service in self.services else None)
                    or fraction + 1e-8 < cfg.get('positive_overlap', 1.0)):
                raise ValueError(f'Injection annotation does not match cached window {row["file"]}')
            row['fault_type'] = fault.get('fault') or None
            self.incidents[split].append(row)
        self.classes = sorted({r['fault_type'] for r in self.incidents['train'] if r['fault_type']})
        self.class_ids = {name: i for i, name in enumerate(self.classes)}

    def graph(self, filename):
        if filename not in self.rows:
            raise ValueError(f'Window file is not in the manifest: {filename}')
        cached = torch.load(self.path / filename, map_location='cpu', weights_only=False)
        if cached.x.shape[1:] != (self.steps, self.input_width):
            raise ValueError(f'Unexpected node feature shape in {filename}')
        x = self.normalizer(cached.x, cached.service_id) if self.normalizer is not None else cached.x
        if not torch.isfinite(x).all():
            raise ValueError(f'Nonfinite normalized telemetry in {filename}')
        if self.topology is not None:
            cached = self.topology(cached)
        # Upstream correlation graphs are bidirectional. Preserve any explicit self-loops,
        # and give isolated nodes the same self-loop treatment as the authors' loader.
        edges = to_undirected(cached.edge_index, num_nodes=cached.num_nodes)
        incoming = torch.bincount(edges[1], minlength=cached.num_nodes)
        isolated = torch.where(incoming == 0)[0]
        edges = torch.cat((edges, isolated.repeat(2, 1)), dim=1)
        row = self.rows[filename]
        return Data(x=x, edge_index=edges, candidate=cached.candidate, service_id=cached.service_id,
                    window_id=f'{row["run"]}:{row["end"]:.3f}', num_nodes=cached.num_nodes)

    def audit(self):
        events = {split: {r['event_ids'][0] for r in rows} for split, rows in self.incidents.items()}
        return {
            'source_windows': self.source_windows,
            'matched_teacher_manifest': self.meta.get('source_window_manifest'),
            'sample_unit': self.meta.get('sample_unit', 'window'),
            'missing_instance_graphs': self.meta.get('missing_instance_graphs', {}),
            'split_strategy': self.meta.get('split_strategy', self.meta['config'].get(
                'split_strategy', self.meta['config'].get('protocol', 'run'))),
            'smoke_limit_per_group': self.meta.get('smoke_limit_per_group', 0),
            'event_overlap': {f'{left}_{right}': len(events[left] & events[right])
                              for left, right in [('train', 'val'), ('train', 'test'), ('val', 'test')]},
            'splits': {split: dict(windows=len(rows), independent_events=len(events[split]),
                                   excluded_windows=self.excluded[split],
                                   fault_types=dict(Counter(r['fault_type'] or '<missing>' for r in rows)),
                                   mapped_root_windows=sum(r['target'] >= 0 for r in rows))
                       for split, rows in self.incidents.items()},
        }


class IncidentWindows(Dataset):
    def __init__(self, cache, split):
        self.cache = cache
        self.rows = cache.incidents[split]

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        graph = self.cache.graph(row['file'])
        graph.root = (graph.service_id == row['target']) & graph.candidate
        graph.root_label = torch.tensor([row['target'] if graph.root.any() else -1])
        graph.type_label = torch.tensor([self.cache.class_ids.get(row['fault_type'], -1)])
        return graph
