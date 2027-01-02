"""Training-only, causal Teacher snapshots for within-window distillation."""
import json
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from torch_geometric.data import Batch, Data

from teacher.cache_storage import create_cache
from teacher.data import add_call_edges, discover, dump, interval_rows, read_run_calls
from .data import manifest_hash
from .model import validate_steps

MODES = ('off', 'state', 'delta')
DEFAULT_STEPS = (3, 6, 10)


def prefix_graph(graph, start, step, calls, cfg, topology):
    """Recompute exact edge percentiles, status masks and TT priors at this cutoff."""
    end = start + step * cfg['slice_seconds']
    groups = defaultdict(list)
    for call in interval_rows(calls, start, end):
        groups[call[1], call[2]].append(call)
    prefix = Data(x=graph.x[:, :step], service_id=graph.service_id,
                  window_id=graph.window_id, num_nodes=graph.num_nodes)
    add_call_edges(prefix, groups, start, step, cfg)
    return topology(prefix) if topology is not None else prefix


@torch.no_grad()
def build_prefixes(path, shape, ds, teacher, steps, batch_size, device, data_root):
    """Stream one run of calls at a time. Never construct validation/test targets."""
    cfg = dict(ds.meta['config'])
    if data_root:
        cfg['data_root'] = str(data_root)
    runs = {run['name']: run for run in discover(cfg, path.parent)}
    ids = {name: i for i, name in enumerate(ds.meta['services'])}
    target = np.lib.format.open_memmap(path, mode='w+', dtype=np.float32, shape=shape)
    current = None
    for lo in range(0, len(ds), batch_size):
        graphs = [[] for _ in steps]
        for i in range(lo, min(lo + batch_size, len(ds))):
            row, graph = ds.rows[i], ds[i]
            name = row['run']
            if name != current:
                if name not in runs:
                    raise ValueError(f'Missing raw run {name}. Check --data-root.')
                print(f'Building temporal targets for {name}', flush=True)
                calls = read_run_calls(runs[name], ids, cfg, Counter())
                current = name
            if (row['split'] != 'train' or graph.window_id != f"{name}:{row['end']:.3f}"
                    or not torch.equal(graph.service_id, torch.arange(len(ids)))):
                raise ValueError('Temporal target window or service order mismatch')
            # Check raw data against the cached interval before deriving shorter histories.
            selected = interval_rows(calls, row['start'], row['end'])
            counts = Counter((c[1], c[2]) for c in selected)
            if counts != {(e['caller'], e['callee']): e['count'] for e in row['edges']}:
                raise ValueError(f'Raw trace/cache mismatch for {graph.window_id}')
            for t, items in zip(steps, graphs, strict=True):
                items.append(prefix_graph(graph, row['start'], t, selected, cfg, ds.topology))
        for j, items in enumerate(graphs):
            batch = Batch.from_data_list(items).to(device)
            h = teacher(batch)['h_teacher'].reshape(len(items), len(ids), shape[-1])
            if not torch.isfinite(h).all():
                raise ValueError('Nonfinite Teacher snapshot')
            target[lo:lo + len(items), :, j, :] = h.cpu().numpy()
    target.flush()


class TemporalDataset(torch.utils.data.Dataset):
    """Attach only the intermediate targets. The ordinary Teacher supplies the final state."""

    def __init__(self, ds, root, teacher, state, digest, steps, batch_size, device, data_root=None):
        if teacher.training or any(p.requires_grad for p in teacher.parameters()):
            raise ValueError('Temporal distillation requires a frozen Teacher in eval mode')
        if teacher.temporal_encoder != 'gru' or teacher.graph_encoder != 'gatv2':
            raise ValueError('Temporal distillation supports GRU + GATv2 Teachers with or without Edge GRU')
        self.ds = ds
        cfg = ds.meta['config']
        validate_steps(steps, cfg['window_seconds'] // cfg['slice_seconds'])
        root = Path(root)
        shape = (len(ds), len(ds.meta['services']), len(steps) - 1, teacher.gru.hidden_size)
        identity = dict(format='teacher_prefix_v1', steps=list(steps), shape=list(shape),
                        manifest=manifest_hash(ds.root), teacher_digest=digest,
                        static_topology=ds.topology is not None, model=state['model_config'],
                        metadata=ds.meta)
        info, path = root / 'metadata.json', root / 'states.npy'
        if info.exists():
            if json.loads(info.read_text()) != identity:
                raise ValueError('Temporal cache mismatch. Use a fresh --temporal-cache directory.')
            print(f'Reusing frozen Teacher snapshots in {root}', flush=True)
        else:
            create_cache(root)
            if path.exists():
                raise FileExistsError(f'Incomplete temporal cache in {root}. Use a fresh directory.')
            with TemporaryDirectory(dir=root) as staging:
                tmp = Path(staging)
                build_prefixes(tmp / path.name, shape, ds, teacher, steps[:-1], batch_size, device, data_root)
                dump(tmp / info.name, identity)
                (tmp / path.name).replace(path)
                (tmp / info.name).replace(info)
        self.states = np.load(path, mmap_mode='r', allow_pickle=False)
        if self.states.shape != shape or self.states.dtype != np.float32:
            raise ValueError('Invalid temporal target tensor')

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, index):
        graph = self.ds[index]
        graph.teacher_prefix = torch.from_numpy(self.states[index].copy())
        return graph
