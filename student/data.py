import hashlib
import json
from pathlib import Path
import torch
from torch_geometric.data import Data
from teacher.cache_storage import create_cache
from teacher.data import WindowDataset, check_cache_protocol, dump


def manifest_hash(root):
    return hashlib.sha256((Path(root) / 'manifest.json').read_bytes()).hexdigest()


def export_nodes(cache, output):
    """Offline conversion only: subsequent Student runs never read graph files."""
    root = create_cache(output)
    if (root / 'metadata.json').exists():
        raise FileExistsError('Use a fresh node cache directory')
    rows = json.loads((Path(cache) / 'manifest.json').read_text())
    for split in ('train', 'val', 'test'):
        ds = WindowDataset(cache, split)
        for i, row in enumerate(ds.rows):
            d = ds[i]
            payload = {k: getattr(d, k) for k in ('x', 'service_id', 'candidate', 'y', 'target', 'window_id')}
            payload['valid_node'] = getattr(d, 'valid_node', torch.ones(d.num_nodes, dtype=torch.bool))
            torch.save(payload, root / row['file'])
    dump(root / 'manifest.json', [{k: v for k, v in r.items() if k != 'edges'} for r in rows])
    dump(root / 'metadata.json', dict(format='normalized_nodes_v1', source_metadata=ds.meta,
                                      source_manifest_sha256=manifest_hash(cache)))


class NodeDataset(torch.utils.data.Dataset):
    def __init__(self, root, split):
        self.root = Path(root)
        self.export_meta = json.loads((self.root / 'metadata.json').read_text())
        if self.export_meta['format'] != 'normalized_nodes_v1':
            raise ValueError('Expected an exported node cache')
        self.meta = self.export_meta['source_metadata']
        check_cache_protocol(self.meta)
        self.rows = [r for r in json.loads((self.root / 'manifest.json').read_text()) if r['split'] == split]

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        payload = torch.load(self.root / self.rows[i]['file'], weights_only=False)
        allowed = {'x', 'service_id', 'candidate', 'valid_node', 'y', 'target', 'window_id'}
        if set(payload) != allowed:
            raise ValueError('Node payload has unexpected or missing fields')
        d = Data(**payload, num_nodes=payload['x'].shape[0])
        d.candidate = d.candidate & d.valid_node
        if not torch.isfinite(d.x).all():
            raise ValueError('Nonfinite node input')
        return d
