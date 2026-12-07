"""Matched-test-set quality and warmed model-forward latency comparison."""
import argparse
import platform
import time
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Subset
from torch_geometric.loader import DataLoader
from teacher.cli import device_for, predict, metrics
from teacher.data import WindowDataset, dump
from .cli import load_teacher, load_student, assert_cache
from .data import NodeDataset, manifest_hash
from .model import BatchAdapter


@torch.no_grad()
def compare(args):
    torch.set_num_threads(args.threads); device = device_for(args.device)
    nodes = NodeDataset(args.nodes, 'test')
    if manifest_hash(args.cache) != nodes.export_meta['source_manifest_sha256']:
        raise ValueError('Test manifests differ')
    teacher, state = load_teacher(args.teacher_checkpoint, nodes.meta, device)
    graphs = WindowDataset(args.cache, 'test', state.get('config', {}).get('static_topology', False))
    if len(graphs) != len(nodes) or not len(nodes):
        raise ValueError('Expected matching nonempty test splits')
    models = {'teacher': (teacher, state, True)}
    for spec in args.student:
        name, path = spec.split('=', 1)
        if name in models: raise ValueError('Duplicate comparison name')
        model, checkpoint = load_student(path, device); assert_cache(nodes, checkpoint)
        models[name] = (BatchAdapter(model).eval(), checkpoint, False)
    report = dict(scope='model forward only; excludes disk IO, transfer, feature extraction and graph construction',
                  hardware=platform.platform(), processor=platform.processor(), torch=torch.__version__,
                  device=torch.cuda.get_device_name(device) if device.type=='cuda' else 'cpu',
                  threads=args.threads, batch_size=args.batch_size, warmup=args.warmup, repeats=args.repeats,
                  test_windows=len(nodes), source_manifest_sha256=nodes.export_meta['source_manifest_sha256'], models={})
    times = {name: [] for name in models}
    latency_windows = min(args.max_windows, len(nodes)) if args.max_windows else len(nodes)
    report['latency_windows'] = latency_windows
    def sync():
        if device.type == 'cuda': torch.cuda.synchronize()
    for name, (model, checkpoint, is_teacher) in models.items():
        report['models'][name] = dict(parameters=sum(p.numel() for p in model.parameters()))
        if args.latency_only:
            continue
        rows, _ = predict(model, DataLoader(graphs if is_teacher else nodes, batch_size=args.batch_size), device)
        score = metrics(rows, checkpoint['threshold'])
        events = {e for r in nodes.rows if r['y']==1 for e in r['event_ids']}
        detected = {e for pred, r in zip(rows, nodes.rows) if r['y']==1 and pred['probability']>=checkpoint['threshold'] for e in r['event_ids']}
        score.update(independent_events=len(events), event_recall=len(detected)/len(events) if events else None)
        report['models'][name]['metrics'] = score
    # Same windows, ordering, hardware, and batch size. Preparation is outside timing.
    indices = np.linspace(0, len(nodes) - 1, latency_windows, dtype=int).tolist()
    graph_loader = DataLoader(Subset(graphs, indices), batch_size=args.batch_size)
    node_loader = DataLoader(Subset(nodes, indices), batch_size=args.batch_size)
    for graph, node in zip(graph_loader, node_loader, strict=True):
        if not torch.equal(graph.x, node.x) or not torch.equal(graph.service_id, node.service_id) or graph.window_id != node.window_id:
            raise ValueError('Benchmark input alignment mismatch')
        graph = graph.to(device); node = node.to(device)
        for name, (model, _, is_teacher) in models.items():
            batch = graph if is_teacher else node
            for _ in range(args.warmup): model(batch)
            sync()
            for _ in range(args.repeats):
                sync(); start = time.perf_counter_ns(); model(batch); sync()
                times[name].append((time.perf_counter_ns()-start)/1e6)
    for name, samples in times.items():
        report['models'][name]['latency_ms'] = dict(mean=float(np.mean(samples)), p50=float(np.percentile(samples, 50)),
                                                  p95=float(np.percentile(samples, 95)), measurements=len(samples))
    dump(args.output, report)
    print(__import__('json').dumps(report, indent=2))


def main():
    p=argparse.ArgumentParser();p.add_argument('--cache',required=True);p.add_argument('--nodes',required=True)
    p.add_argument('--teacher-checkpoint',required=True);p.add_argument('--student',action='append',required=True,help='name=checkpoint')
    p.add_argument('--output',required=True);p.add_argument('--device',default='auto',choices=['auto','cpu','cuda'])
    p.add_argument('--batch-size',type=int,default=1);p.add_argument('--warmup',type=int,default=10)
    p.add_argument('--repeats',type=int,default=30);p.add_argument('--threads',type=int,default=2)
    p.add_argument('--latency-only', action='store_true', help='Skip quality evaluation')
    p.add_argument('--max-windows', type=int, help='Evenly sample this many test windows for timing')
    args=p.parse_args()
    if min(args.batch_size,args.warmup,args.repeats,args.threads)<1:p.error('Measurement settings must be positive')
    if args.max_windows is not None and args.max_windows < 1:p.error('--max-windows must be positive')
    compare(args)

if __name__=='__main__':main()
