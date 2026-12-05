"""Executable cache integrity checks, including split leakage and graph alignment."""
import json
from pathlib import Path
from collections import defaultdict
import torch
from torch_geometric.data import Batch
from .data import WindowDataset, FEATURES


def validate(cache):
    root=Path(cache);rows=json.loads((root/'manifest.json').read_text());meta=json.loads((root/'metadata.json').read_text())
    event_splits=defaultdict(set);run_rows=defaultdict(list)
    for row in rows:
        for event in row['event_ids']:event_splits[event].add(row['split'])
        run_rows[row['run']].append(row)
    assert all(len(s)==1 for s in event_splits.values()), 'Event leakage'
    for group in run_rows.values():
        for left in ('train','val','test'):
            a=[r for r in group if r['split']==left]
            if not a:continue
            for right in ('train','val','test'):
                if left>=right:continue
                b=[r for r in group if r['split']==right]
                if b:assert max(r['end'] for r in a)<=min(r['start'] for r in b) or max(r['end'] for r in b)<=min(r['start'] for r in a), 'Overlapping telemetry between splits'
    total=0
    train_sum=torch.zeros(len(FEATURES));train_count=torch.zeros(len(FEATURES))
    for split in ('train','val','test'):
        ds=WindowDataset(root,split);pair=[]
        for i in range(len(ds)):
            d=ds[i];r=ds.rows[i]
            assert d.x.shape==(len(meta['services']),meta['config']['window_seconds']//meta['config']['slice_seconds'],2*len(FEATURES))
            assert torch.isfinite(d.x).all() and torch.isfinite(d.edge_attr).all()
            if split=='train':
                train_sum+=(d.x[...,:len(FEATURES)]*d.x[...,len(FEATURES):]).sum((0,1))
                train_count+=d.x[...,len(FEATURES):].sum((0,1))
            assert torch.equal(d.service_id,torch.arange(d.num_nodes))
            assert int(d.target)==r['target'] and (r['target']<0 or r['y']==1)
            assert r['target']<d.num_nodes
            for idx in [d.edge_index,d.original_edge_index]:
                assert idx.shape[0]==2
                assert not idx.numel() or (idx.min()>=0 and idx.max()<d.num_nodes)
            if meta['config']['bidirectional']:
                e=d.original_edge_index.shape[1]
                assert torch.equal(d.edge_index[:,:e],d.original_edge_index)
                assert torch.equal(d.edge_index[:,e:],d.original_edge_index.flip(0))
            pair.append(d);total+=1
            if len(pair)==2:
                b=Batch.from_data_list(pair)
                for idx in (b.edge_index,b.original_edge_index):assert torch.equal(b.batch[idx[0]],b.batch[idx[1]])
                pair=[]
    assert (train_sum/train_count.clamp_min(1)).abs().max()<1e-4, 'Train normalization mismatch'
    print(json.dumps(dict(validated_windows=total,independent_events=len(event_splits),splits_disjoint=True)))

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('cache');validate(p.parse_args().cache)
