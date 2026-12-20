"""Train/evaluate Students and run inference from graph-free node tensors."""
import argparse
import hashlib
import json
import random
from pathlib import Path
import numpy as np
import torch
from torch_geometric.loader import DataLoader
from teacher.cli import device_for, predict, threshold_from, metrics, checkpoint_score
from teacher.data import WindowDataset, dump
from teacher.normalization import NodeNormalizer
from .data import NodeDataset, export_nodes, manifest_hash
from .model import Student, BatchAdapter
from . import influence

DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / 'configs/student_lcr.json'


def load_teacher(path, metadata, device):
    from teacher.model import Teacher
    state = torch.load(path, map_location=device, weights_only=False)
    if state['metadata'] != metadata:
        raise ValueError('Teacher/cache metadata mismatch (features, services, normalization or protocol)')
    model = Teacher(**state['model_config']).to(device)
    model.load_state_dict(state['model'])
    model.requires_grad_(False).eval()
    return model, state


def parameter_digest(model):
    h = hashlib.sha256()
    for value in model.state_dict().values():
        h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def load_student(path, device):
    state = torch.load(path, map_location=device, weights_only=False)
    if state.get('kind') != 'student':
        raise ValueError('Expected Student checkpoint')
    model = Student(**state['model_config']).to(device)
    model.load_state_dict(state['model'])
    return model.eval(), state


def assert_cache(ds, state):
    if ds.meta != state['metadata'] or ds.export_meta['source_manifest_sha256'] != state['manifest_sha256']:
        raise ValueError('Student/cache metadata or split manifest mismatch')


def train(args):
    from .distill import objective
    cfg = json.loads(Path(args.config).read_text())
    if args.min_validation_f1 is not None:
        cfg['min_validation_f1'] = args.min_validation_f1
    weights = {k: float(cfg.get(k, 0 if k != 'lambda_loc' else 1))
               for k in ('lambda_loc', 'lambda_repr', 'lambda_rel', 'lambda_logits', 'lambda_context',
                         'lambda_directed')}
    if any(not np.isfinite(v) or v < 0 for v in weights.values()):
        raise ValueError('Loss weights must be finite and nonnegative')
    mode = getattr(args, 'influence', None) or cfg.get('influence', 'off')
    strength = getattr(args, 'influence_strength', None)
    if strength is None:
        strength = float(cfg.get('influence_strength', influence.DEFAULT_STRENGTH))
    influence.validate(mode, strength, weights)
    cfg.update(influence=mode, influence_strength=strength)
    temperature = float(cfg.get('logits_temperature', 2.0))
    if weights['lambda_logits'] and (not np.isfinite(temperature) or temperature <= 0):
        raise ValueError('Logits temperature must be finite and positive')
    device = device_for(args.device)
    torch.set_num_threads(cfg.get('threads', 2))
    seed = cfg.get('seed', 42)
    torch.manual_seed(seed); random.seed(seed); np.random.seed(seed)
    nodes = NodeDataset(args.nodes, 'train'); val = NodeDataset(args.nodes, 'val')
    if args.cache:
        graph_meta = json.loads((Path(args.cache) / 'metadata.json').read_text())
        if graph_meta != nodes.meta or manifest_hash(args.cache) != nodes.export_meta['source_manifest_sha256']:
            raise ValueError('Graph and node caches must use identical metadata and split manifests')
    kd = any(v for k, v in weights.items() if k != 'lambda_loc')
    teacher = None; teacher_state = {}; teacher_path = None; before = None
    if kd:
        teacher_path = args.teacher_checkpoint or cfg.get('teacher_checkpoint')
        if not teacher_path or not args.cache:
            raise ValueError('Distillation requires --cache and a Teacher checkpoint in config or CLI')
        teacher, teacher_state = load_teacher(teacher_path, nodes.meta, device)
        ds = WindowDataset(args.cache, 'train', teacher_state.get('config', {}).get('static_topology', False))
        # Validate every actual training node, not just metadata or batch sizes.
        print(f'Checking graph/node alignment for {len(ds):,} training windows', flush=True)
        for i in range(len(ds)):
            graph, node = ds[i], nodes[i]
            for key in ('x', 'service_id', 'candidate', 'y', 'target'):
                if not torch.equal(getattr(graph, key), getattr(node, key)):
                    raise ValueError(f'Graph/node cache alignment mismatch: {key}, window {i}')
            if graph.window_id != node.window_id:
                raise ValueError('Window order mismatch')
        before = parameter_digest(teacher)
    else:
        ds = nodes
    model_cfg = dict(node_dim=nodes[0].x.shape[-1], **cfg.get('model', {}))
    model_cfg.setdefault('hidden', 64)
    model_cfg.setdefault('output_dim', teacher_state.get('model_config', {}).get('hidden', 64))
    if args.context_localization:
        model_cfg['context_localization'] = True
    # Teacher construction consumes RNG; reset so all ablations share initialization.
    torch.manual_seed(seed); random.seed(seed); np.random.seed(seed)
    model = Student(**model_cfg).to(device)
    if (weights['lambda_repr'] or weights['lambda_context']) and model_cfg['output_dim'] != teacher_state['model_config'].get('hidden', 64):
        raise ValueError('Student output_dim must equal Teacher hidden for representation or context distillation')
    if weights['lambda_directed'] and model_cfg['hidden'] != model_cfg['output_dim']:
        raise ValueError('Directed distillation requires Student hidden == output_dim')
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.get('lr', .001))
    batch_size = args.batch_size if args.batch_size is not None else cfg.get('batch_size', 16)
    epochs = args.epochs if args.epochs is not None else cfg.get('epochs', 20)
    if batch_size < 1 or epochs < 1:
        raise ValueError('Batch size and epoch count must be positive')
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True,
                        generator=torch.Generator().manual_seed(seed))
    out = Path(args.output); out.mkdir(parents=True, exist_ok=True)
    history = []; best = (-1., -1., -1.); updates = 0
    for epoch in range(epochs):
        model.train(); sums, counts, influence_stats = {}, {}, {}
        for batch in loader:
            batch = batch.to(device)
            valid = getattr(batch, 'valid_node', torch.ones_like(batch.service_id, dtype=torch.bool))
            batch.candidate = batch.candidate & valid
            target = None
            if teacher is not None:
                with torch.no_grad():
                    target = teacher(batch)
            opt.zero_grad()
            output = model(batch.x, batch.batch, valid)
            loss, terms, n = objective(output, batch, weights, target, temperature, cfg.get('directed'),
                                       mode, strength, influence_stats)
            if not torch.isfinite(loss):
                raise ValueError('Nonfinite Student loss')
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 5); opt.step(); updates += 1
            for key, term in terms.items():
                sums[key] = sums.get(key, 0.) + float(term.detach()) * n[key]
                counts[key] = counts.get(key, 0) + n[key]
        rows, _ = predict(BatchAdapter(model), DataLoader(val, batch_size=batch_size), device)
        threshold = threshold_from(rows); report = metrics(rows, threshold)
        entry = dict(epoch=epoch, losses={k: sums[k] / max(counts[k], 1) for k in sums},
                     counts=counts, validation=report, optimizer_updates=updates)
        if mode != 'off':
            entry['mean_abs_weight_change'] = {
                name: float(influence_stats.get(name, 0.)) / counts[name] if counts[name] else None
                for name, weight in [('representation', 'lambda_repr'), ('relation', 'lambda_rel')]
                if weights[weight]
            }
        history.append(entry); print(json.dumps(entry), flush=True)
        if epoch == 0 and weights['lambda_rel'] and counts['relation'] == 0:
            print('Relation distillation is enabled but the training cache has no eligible observed call pairs.', flush=True)
        if epoch == 0 and weights['lambda_directed']:
            for hop in ('directed_1hop', 'directed_2hop'):
                if counts.get(hop) == 0:
                    print(f'No eligible callers for {hop} in this training cache.', flush=True)
        if epoch == 0 and weights['lambda_logits'] and counts['logits'] == 0:
            raise ValueError('Logits distillation requires labeled fault windows with at least two valid candidates')
        score = checkpoint_score(report, cfg.get('min_validation_f1'))
        if score > best:
            best = score
            torch.save(dict(kind='student', model=model.state_dict(), model_config=model_cfg,
                            threshold=threshold, metadata=nodes.meta, config=cfg, epoch=epoch,
                            validation=report, manifest_sha256=nodes.export_meta['source_manifest_sha256'],
                            teacher_checkpoint=str(teacher_path) if teacher_path else None), out / 'best.pt')
    unchanged = teacher is None or (parameter_digest(teacher) == before and all(p.grad is None for p in teacher.parameters()))
    if not unchanged:
        raise AssertionError('Frozen Teacher changed during Student training')
    dump(out / 'history.json', history)
    dump(out / 'training_audit.json', dict(teacher_used=kd, teacher_unchanged=unchanged,
                                         influence=mode, influence_strength=strength,
                                         teacher_digest=before, optimizer_updates=updates, device=str(device)))


def evaluate(args):
    device = device_for(args.device); torch.set_num_threads(2)
    model, state = load_student(args.checkpoint, device)
    ds = NodeDataset(args.nodes, args.split); assert_cache(ds, state)
    batch_size = args.batch_size or 16
    rows, elapsed = predict(BatchAdapter(model), DataLoader(ds, batch_size=batch_size), device)
    report = metrics(rows, state['threshold'])
    events = {e for r in ds.rows if r['y'] == 1 for e in r['event_ids']}
    detected = {e for pred, r in zip(rows, ds.rows, strict=True) if r['y'] == 1 and pred['probability'] >= state['threshold'] for e in r['event_ids']}
    report.update(independent_events=len(events), detected_events=len(detected),
                  event_recall=len(detected)/len(events) if events else None,
                  forward_seconds=elapsed, parameters=sum(p.numel() for p in model.parameters()),
                  batch_size=batch_size, device=str(device),
                  checkpoint_epoch=state['epoch'],
                  smoke_limit_per_group=ds.meta['smoke_limit_per_group'], protocol=ds.meta['config'].get('protocol', 'run'),
                  split_strategy=ds.meta['config'].get('split_strategy'),
                  kpi_normalization=ds.meta['config'].get('kpi_normalization', 'global-log1p'),
                  source_windows=ds.meta.get('source_windows'),
                  source_manifest_sha256=ds.export_meta['source_manifest_sha256'],
                  min_validation_f1=state['config'].get('min_validation_f1'),
                  context_localization=state['model_config'].get('context_localization', False),
                  influence=state['config'].get('influence', 'off'),
                  influence_strength=state['config'].get('influence_strength', 0.),
                  lambda_repr=state['config'].get('lambda_repr', 0),
                  lambda_rel=state['config'].get('lambda_rel', 0),
                  lambda_logits=state['config'].get('lambda_logits', 0),
                  lambda_context=state['config'].get('lambda_context', 0),
                  lambda_directed=state['config'].get('lambda_directed', 0))
    for row in rows:
        row['ranking'] = [ds.meta['services'][i] for i in row['ranking']]
        row['alert'] = row['probability'] >= state['threshold']
        row['top_k'] = row['ranking'][:args.top_k] if row['alert'] else []
    out = Path(args.output); out.mkdir(parents=True, exist_ok=True)
    dump(out / 'evaluation.json', report); dump(out / 'predictions.json', rows)
    print(json.dumps(report, indent=2))


@torch.no_grad()
def infer_payload(model, state, payload, device, top_k=5, raw=False):
    """No labels, edges, graph construction, or Teacher required."""
    x = torch.as_tensor(payload['x'], dtype=torch.float32, device=device)
    membership = torch.as_tensor(payload['node_to_window'], dtype=torch.long, device=device)
    ids = torch.as_tensor(payload['service_id'], dtype=torch.long, device=device)
    valid = torch.as_tensor(payload.get('valid_node', [True]*len(x)), dtype=torch.bool, device=device)
    candidate = torch.as_tensor(payload.get('candidate', [True]*len(x)), dtype=torch.bool, device=device) & valid
    if ids.shape != (len(x),) or (ids < 0).any() or (ids >= len(state['metadata']['services'])).any():
        raise ValueError('Invalid service IDs')
    if raw:
        x = NodeNormalizer(state['metadata'], device)(x.clone(), ids)
    if not torch.isfinite(x).all():
        raise ValueError('Nonfinite input')
    model.eval(); output = model(x, membership, valid)
    result = []
    for i, prob in enumerate(output['detection_logits'].sigmoid()):
        idx = torch.where((membership == i) & candidate)[0]
        if len(torch.unique(ids[membership == i])) != int((membership == i).sum()):
            raise ValueError('Duplicate service ID within window')
        order = idx[output['localization_logits'][idx].argsort(descending=True, stable=True)]
        names = [state['metadata']['services'][j] for j in ids[order].tolist()]
        alert = float(prob) >= state['threshold']
        result.append(dict(window=i, probability=float(prob), alert=alert, ranking=names,
                           localization_logits=output['localization_logits'][order].tolist(),
                           top_k=names[:top_k] if alert else []))
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument('command', choices=['export-nodes', 'train', 'evaluate', 'infer'])
    p.add_argument('--config', default=DEFAULT_CONFIG, help='Training config (default: configs/student_lcr.json)')
    p.add_argument('--cache'); p.add_argument('--nodes')
    p.add_argument('--output', required=True); p.add_argument('--checkpoint'); p.add_argument('--teacher-checkpoint')
    p.add_argument('--epochs', type=int); p.add_argument('--batch-size', type=int)
    p.add_argument('--influence', choices=influence.MODES, help='Training-only weighting of P and R')
    p.add_argument('--influence-strength', type=float, help='Nonnegative strength, zero restores uniform weights')
    p.add_argument('--min-validation-f1', type=float, help='Prefer gated MRR among epochs meeting this validation F1 floor')
    p.add_argument('--context-localization', action='store_true', help='Use each window’s pooled context for per-service ranking')
    p.add_argument('--device', default='auto', choices=['auto','cpu','cuda'])
    p.add_argument('--split', default='test', choices=['train','val','test'])
    p.add_argument('--input'); p.add_argument('--top-k', type=int, default=5)
    p.add_argument('--unnormalized', action='store_true', help='Input uses the checkpoint cache representation before z-score normalization')
    args = p.parse_args()
    if args.command != 'train' and (args.influence is not None or args.influence_strength is not None):
        p.error('Influence options only apply to train')
    required = {
        'export-nodes': ('cache',),
        'train': ('config', 'nodes'),
        'evaluate': ('nodes', 'checkpoint'),
        'infer': ('input', 'checkpoint'),
    }
    for name in required[args.command]:
        if getattr(args, name) is None:
            p.error(f'{args.command} requires --{name}')
    if args.batch_size is not None and args.batch_size < 1:
        p.error('--batch-size must be positive')
    if args.epochs is not None and args.epochs < 1:
        p.error('--epochs must be positive')
    if args.min_validation_f1 is not None and not 0 <= args.min_validation_f1 <= 1:
        p.error('--min-validation-f1 must be between 0 and 1')
    if args.command == 'export-nodes': export_nodes(args.cache, args.output)
    elif args.command == 'train': train(args)
    elif args.command == 'evaluate': evaluate(args)
    else:
        device = device_for(args.device); torch.set_num_threads(2)
        model, state = load_student(args.checkpoint, device)
        payload = json.loads(Path(args.input).read_text())
        dump(args.output, infer_payload(model, state, payload, device, args.top_k, args.unnormalized))

if __name__ == '__main__': main()
