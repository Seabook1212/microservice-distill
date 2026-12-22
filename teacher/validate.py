"""Executable cache integrity checks, including split leakage and graph alignment."""
import json
from pathlib import Path
from collections import defaultdict
import torch
from torch_geometric.data import Batch
from .data import (MATCHED_EADRO_SPLIT, RUN_TEMPORAL_SPLIT, WindowDataset,
                   check_cache_protocol, window_identity)
from .edge_gru import EDGE_SEQUENCE_FEATURES, OBSERVED
from . import event_split
from .re2ob import STRATEGY as RE2OB_SPLIT


def validate(cache):
    root=Path(cache);rows=json.loads((root/'manifest.json').read_text());meta=json.loads((root/'metadata.json').read_text())
    check_cache_protocol(meta)
    width = len(meta['features'])
    event_splits=defaultdict(set);run_rows=defaultdict(list)
    for row in rows:
        for event in row['event_ids']:event_splits[event].add(row['split'])
        run_rows[row['run']].append(row)
    protocol = meta['config'].get('protocol', 'run')
    strategy = meta['config'].get('split_strategy')
    window_random = strategy == MATCHED_EADRO_SPLIT
    run_temporal = strategy == RUN_TEMPORAL_SPLIT
    event_level = strategy == event_split.STRATEGY
    if event_level:
        audit = event_split.audit_events(run_rows, meta['event_assignments'], meta['services'],
                                         meta['config'].get('event_ratio', event_split.EQUAL))
        assert audit == meta['split_audit'], 'Event audit changed'
    if window_random or run_temporal or event_level or strategy == RE2OB_SPLIT:
        assert window_identity(rows) == meta['source_windows'], 'Window manifest changed'
    shared_events = sum(len(splits) > 1 for splits in event_splits.values())
    overlapping = False
    for group in run_rows.values():
        if not (window_random or run_temporal or event_level) and any(row['event_ids'] for row in group):
            assert len({row['split'] for row in group}) == 1, 'Fault run crosses splits'
        latest_end = {}
        for row in sorted(group, key=lambda r: r['start']):
            split = row['split']
            overlapping |= any(end > row['start'] for other, end in latest_end.items() if other != split)
            latest_end[split] = max(row['end'], latest_end.get(split, row['end']))
    if not (window_random or run_temporal):
        assert not shared_events, 'Event leakage'
    if not window_random:
        assert not overlapping, 'Overlapping telemetry between splits'
    total=0
    sequences = 'edge_sequence_features' in meta
    coverage = {}
    if sequences:
        assert meta['edge_sequence_features'] == EDGE_SEQUENCE_FEATURES
    train_sum=torch.zeros(width);train_count=torch.zeros(width)
    global_start = 0
    for split in ('train','val','test'):
        ds=WindowDataset(root,split);pair=[]
        if sequences:
            coverage[split] = dict(windows=len(ds), with_calls=0, repeated_edge=0)
        global_start = ds.normalizer.kpi_width
        for i in range(len(ds)):
            d=ds[i];r=ds.rows[i]
            assert d.x.shape==(len(meta['services']),meta['config']['window_seconds']//meta['config']['slice_seconds'],2*width)
            assert torch.isfinite(d.x).all() and torch.isfinite(d.edge_attr).all()
            if split=='train':
                train_sum+=(d.x[...,:width]*d.x[...,width:]).sum((0,1))
                train_count+=d.x[...,width:].sum((0,1))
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
            if sequences:
                e = d.original_edge_index.shape[1]
                seq = d.edge_sequence
                assert seq.shape == (e, d.x.size(1), len(EDGE_SEQUENCE_FEATURES))
                assert torch.isfinite(seq).all() and d.edge_sequence_count == e
                copies = 2 if meta['config']['bidirectional'] else 1
                assert torch.equal(d.edge_sequence_id, torch.arange(e).repeat(copies))
                observed = seq[..., OBSERVED]
                assert torch.equal(observed, (seq[..., 0] > 0).float())
                assert (observed.sum(1) > 0).all()
                torch.testing.assert_close(seq[..., 0].expm1().sum(1).log1p(), d.edge_attr[:e, 0])
                coverage[split]['with_calls'] += int(e > 0)
                coverage[split]['repeated_edge'] += int((observed.sum(1) >= 2).any())
            pair.append(d);total+=1
            if len(pair)==2:
                b=Batch.from_data_list(pair)
                for idx in (b.edge_index,b.original_edge_index):assert torch.equal(b.batch[idx[0]],b.batch[idx[1]])
                pair=[]
    # KPI stats use raw records once, whereas the check below weights each cached window.
    assert (train_sum[global_start:]/train_count[global_start:].clamp_min(1)).abs().max()<1e-4, 'Train normalization mismatch'
    print(json.dumps(dict(validated_windows=total, independent_events=len(event_splits),
                          edge_sequence_coverage=coverage,
                          protocol=protocol, shared_events=shared_events,
                          split_strategy=strategy, overlapping_telemetry=overlapping,
                          kpi_normalization=ds.normalizer.mode,
                          source_windows=meta.get('source_windows'),
                          splits_disjoint=not (shared_events or overlapping))))

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('cache');validate(p.parse_args().cache)
