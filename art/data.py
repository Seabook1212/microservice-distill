"""Build ART's causal call graphs over an existing Teacher window manifest."""

import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset
from torch_geometric.data import Data

from student.data import manifest_hash
from teacher.data import (WindowDataset, discover, dump, interval_rows, read_calls,
                          window_identity)


def prefix_adjacency(rows, calls, services, slice_seconds):
    adjacency = np.zeros((len(rows), services, services), dtype=bool)
    for i, row in enumerate(rows):
        cutoff = row['end'] - slice_seconds
        for _, caller, callee, *_ in interval_rows(calls, row['start'], cutoff):
            # The dependency direction in ART is from the dependency to its caller.
            adjacency[i, callee, caller] = True
    return torch.from_numpy(adjacency)


def prepare(cache, output, data_root=None):
    cache, root = Path(cache), Path(output)
    root.mkdir(parents=True, exist_ok=True)
    if (root / 'metadata.json').exists():
        raise FileExistsError('Use a fresh ART graph directory')
    teacher = json.loads((cache / 'metadata.json').read_text())
    cfg = teacher['config'].copy()
    if data_root is not None:
        cfg['data_root'] = str(data_root)
    rows = json.loads((cache / 'manifest.json').read_text())
    identity = window_identity(rows)
    if identity != teacher.get('source_windows', identity):
        raise ValueError('Teacher cache and source window digest differ')
    if cfg['window_seconds'] // cfg['slice_seconds'] < 2:
        raise ValueError('ART needs at least one history slice and a target slice')
    groups = defaultdict(list)
    for row in rows:
        groups[row['run']].append(row)
    runs = {r['name']: r for r in discover(cfg, root)}
    if groups.keys() - runs.keys():
        raise ValueError('Raw dataset is missing runs from the window manifest')
    ids = {name: i for i, name in enumerate(teacher['services'])}
    files, fault_types = {}, {}
    for i, (name, group) in enumerate(groups.items()):
        run = runs[name]
        calls = read_calls(run['path'], ids, cfg['trace_shift_seconds'], Counter())
        edges = prefix_adjacency(group, calls, len(ids), cfg['slice_seconds'])
        files[name] = f'run_{i:03d}.pt'
        torch.save(edges, root / files[name])
        for event in {e for row in group for e in row['event_ids']}:
            index = int(event.rsplit(':', 1)[1])
            fault_types[event] = run['meta']['faults'][index].get('fault') or None
        print(f'{name}: {len(group):,} prefix graphs', flush=True)
    dump(root / 'metadata.json', dict(format='art_prefix_v1', manifest_sha256=manifest_hash(cache),
                                      source_windows=identity, files=files, fault_types=fault_types))


class PrefixGraphs:
    def __init__(self, cache, root):
        self.cache, self.root = Path(cache), Path(root)
        self.meta = json.loads((self.root / 'metadata.json').read_text())
        if (self.meta.get('format') != 'art_prefix_v1'
                or self.meta['manifest_sha256'] != manifest_hash(self.cache)):
            raise ValueError('ART prefix graphs and Teacher cache have different manifests')
        self.offsets, self.shards = {}, {}
        counts = Counter()
        for row in json.loads((self.cache / 'manifest.json').read_text()):
            run = row['run']
            self.offsets[row['file']] = counts[run]
            counts[run] += 1

    def edges(self, row):
        run = row['run']
        if run not in self.shards:
            self.shards[run] = torch.load(str(self.root / self.meta['files'][run]),
                                          weights_only=True, mmap=True)
        graph = self.shards[run][self.offsets[row['file']]]
        return graph.nonzero().t().contiguous()


class Windows(Dataset):
    def __init__(self, graphs, split, label=None):
        self.graphs = graphs
        self.source = WindowDataset(graphs.cache, split)
        self.indices = [i for i, row in enumerate(self.source.rows)
                        if label is None or row['y'] == label]
        self.rows = [self.source.rows[i] for i in self.indices]

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        sample = self.source[self.indices[i]]
        return Data(x=sample.x, edge_index=self.graphs.edges(self.rows[i]),
                    num_nodes=sample.num_nodes)
