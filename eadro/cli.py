"""Preprocess, train and evaluate the independent Eadro baseline."""

import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from teacher.cli import checkpoint_score, device_for, metrics, threshold_from
from teacher.data import dump

from .data import SPLIT_POLICIES, Windows, preprocess
from .model import Eadro, joint_loss
from teacher import re2ob


# Original inference uses two-class argmax, which sends exact ties to class 0.
ARGMAX_THRESHOLD = float(np.nextafter(.5, 1.))


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    rows = []
    forward = 0.
    for kpi, traces, logs, labels, targets in loader:
        inputs = tuple(x.to(device) for x in (kpi, traces, logs))
        if device.type == 'cuda':
            torch.cuda.synchronize(device)
        started = time.perf_counter()
        det, loc = model(*inputs)
        if device.type == 'cuda':
            torch.cuda.synchronize(device)
        forward += time.perf_counter() - started
        probability = det.softmax(-1)[:, 1].tolist()
        order = loc.argsort(dim=-1, descending=True, stable=True).tolist()
        rows.extend(dict(y=int(y), target=int(t), probability=p, ranking=r)
                    for y, t, p, r in zip(labels, targets, probability, order, strict=True))
    return rows, forward


def report_metrics(rows, threshold):
    report = metrics(rows, threshold)
    anomalous = [r for r in rows if r['y'] == 1 and r['target'] >= 0]
    for k in (3, 5):
        ranks = [r['ranking'].index(r['target']) + 1 if r['probability'] >= threshold else k + 1
                 for r in anomalous]
        report[f'gated_ndcg{k}'] = (float(np.mean([1 / np.log2(i + 1) if i <= k else 0
                                                  for i in ranks])) if ranks else None)
    return report


def train(args, device, *, model_class=Eadro, model_name='eadro', model_options=None):
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    train_data = Windows(args.cache, 'train')
    validation_data = Windows(args.cache, 'val')
    meta = train_data.meta
    if model_options is None:
        model_options = dict(kernel=args.kernel_size, graph_hidden=args.graph_hidden,
                             attention=args.temporal_attention)
    model_config = dict(services=len(meta['services']), steps=meta['steps'], log_dim=meta['log_dim'],
                        edge_index=meta['edge_index'], **model_options)
    if 'metric_dim' in meta:
        model_config['metric_dim'] = meta['metric_dim']
    model = model_class(**model_config).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    loader = DataLoader(train_data, batch_size=args.batch_size, shuffle=True,
                        generator=torch.Generator().manual_seed(args.seed))
    val = DataLoader(validation_data, batch_size=args.batch_size)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    if (out / 'best.pt').exists():
        raise FileExistsError(f'Use a fresh {model_name} model directory')
    history = []
    best = None
    started = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        model.train()
        total = 0.
        for batch_index, (kpi, traces, logs, y, target) in enumerate(loader, 1):
            optimizer.zero_grad(set_to_none=True)
            det, loc = model(kpi.to(device), traces.to(device), logs.to(device))
            loss = joint_loss(det, loc, y.to(device), target.to(device), args.alpha)
            if not torch.isfinite(loss):
                raise ValueError(f'Nonfinite {model_name} loss at epoch {epoch}, batch {batch_index}')
            loss.backward()
            if model_name == 'modify':
                try:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
                except RuntimeError as exc:
                    raise RuntimeError(f'MODIFy gradient clipping failed at epoch {epoch}, '
                                       f'batch {batch_index}: {exc}') from exc
            optimizer.step()
            total += float(loss.detach()) * len(y)
        rows, _ = predict(model, val, device)
        threshold = (threshold_from(rows) if args.threshold_policy == 'validation-f1'
                     else ARGMAX_THRESHOLD)
        report = report_metrics(rows, threshold)
        score = checkpoint_score(report, args.min_validation_f1)
        if best is None or score > best:
            best = score
            state = dict(model=model.state_dict(), model_config=model_config, metadata=meta,
                         threshold=threshold, threshold_policy=args.threshold_policy,
                         epoch=epoch, validation=report, seed=args.seed, lr=args.lr,
                         alpha=args.alpha, batch_size=args.batch_size)
            if model_name != 'eadro':
                state['model_name'] = model_name
            torch.save(state, out / 'best.pt')
        record = dict(epoch=epoch, loss=total / len(train_data), validation=report)
        history.append(record)
        print(json.dumps(record), flush=True)
    dump(out / 'history.json', history)
    dump(out / 'training.json', dict(seconds=time.perf_counter() - started, device=str(device),
                                     epochs=len(history), lr=args.lr, train_windows=len(train_data),
                                     validation_windows=len(validation_data),
                                     parameters=sum(p.numel() for p in model.parameters())))


def evaluate(args, device, *, model_class=Eadro, model_name='eadro'):
    started = time.perf_counter()
    state = torch.load(args.checkpoint, map_location=device, weights_only=True)
    if state.get('model_name', 'eadro') != model_name:
        raise ValueError(f'Expected a {model_name} checkpoint')
    ds = Windows(args.cache, args.split)
    if ds.meta != state['metadata']:
        raise ValueError('Checkpoint and Eadro cache metadata differ')
    model = model_class(**state['model_config']).to(device)
    model.load_state_dict(state['model'])
    batch_size = args.batch_size or state['batch_size']
    rows, forward = predict(model, DataLoader(ds, batch_size=batch_size), device)
    threshold = state['threshold']
    report = report_metrics(rows, threshold)
    services = ds.meta['services']
    valid = [r['target'] for r in ds.rows if r['y'] == 1 and r['target'] >= 0]
    unseen = set(valid) - ds.train_targets
    report.update(model=model_name, device=str(device), batch_size=batch_size, seed=state['seed'],
                  epoch=state['epoch'], threshold_policy=state['threshold_policy'],
                  source_windows=ds.meta['source_windows'], hawkes_backend=ds.meta['hawkes_backend'],
                  split_policy=ds.meta.get('split_policy', 'chronological'),
                  split_audit=ds.meta.get('split_audit'),
                  forward_seconds=forward, split=args.split,
                  parameters=sum(p.numel() for p in model.parameters()),
                  smoke_limit_per_group=ds.meta['smoke_limit_per_group'],
                  independent_events=len({e for r in ds.rows for e in r['event_ids']}),
                  root_label_coverage=dict(
                      train_services=[services[i] for i in sorted(ds.train_targets)],
                      unseen_services=[services[i] for i in sorted(unseen)],
                      unseen_windows=sum(i in unseen for i in valid),
                      valid_windows=len(valid)),
                  fixed_argmax=report_metrics(rows, ARGMAX_THRESHOLD))
    detected = set()
    for p, row in zip(rows, ds.rows, strict=True):
        p['window_id'] = f"{row['run']}:{row['end']:.3f}"
        p['target_service'] = services[p['target']] if p['target'] >= 0 else None
        p['ranking'] = [services[i] for i in p['ranking']]
        p['alert'] = p['probability'] >= threshold
        p['top_k'] = p['ranking'][:args.top_k] if p['alert'] else []
        if p['alert'] and row['y'] == 1:
            detected.update(row['event_ids'])
    report['detected_events'] = len(detected)
    events = report['independent_events']
    report['event_recall'] = len(detected) / events if events else None
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    dump(out / 'predictions.json', rows)
    report['test_seconds'] = time.perf_counter() - started
    dump(out / 'evaluation.json', report)
    print(json.dumps(report, indent=2))


def main(*, model_class=Eadro, model_name='eadro'):
    eadro = model_name == 'eadro'
    parser = argparse.ArgumentParser(description=f'Preprocess, train and evaluate {model_name}.')
    commands = parser.add_subparsers(dest='command', required=True)
    prep = commands.add_parser('preprocess')
    prep.add_argument('--config', required=True)
    prep.add_argument('--data-root')
    prep.add_argument('--cache', required=True)
    prep.add_argument('--window-cache', help='Match the exact windows of an existing Teacher cache')
    split_help = ('Defaults to upstream-random, or chronological with --window-cache'
                  if eadro else 'Defaults to chronological')
    prep.add_argument('--split-policy', choices=SPLIT_POLICIES, help=split_help)
    prep.add_argument('--test-ratio', type=float, default=.3,
                      help='Test fraction for upstream-random or run-temporal (default: 0.30)')
    prep.add_argument('--limit-per-group', type=int, default=0)
    prep.add_argument('--max-templates', type=int, default=32)
    prep.add_argument('--hawkes-backend', choices=('scipy', 'tick'), default='scipy')
    fit = commands.add_parser('train')
    test = commands.add_parser('evaluate')
    for command in (fit, test):
        command.add_argument('--cache', required=True)
        command.add_argument('--output', required=True)
        command.add_argument('--device', choices=('auto', 'cpu', 'cuda'), default='auto')
        command.add_argument('--threads', type=int, default=2)
    fit.add_argument('--epochs', type=int, default=50 if eadro else 20)
    fit.add_argument('--batch-size', type=int, default=256 if eadro else 16)
    fit.add_argument('--seed', type=int, default=42)
    fit.add_argument('--lr', type=float, default=.001)
    fit.add_argument('--alpha', type=float, default=.5)
    fit.add_argument('--graph-hidden', type=int, default=128)
    if eadro:
        fit.add_argument('--kernel-size', type=int, default=3)
        fit.add_argument('--temporal-attention', choices=('public', 'dot-product'), default='public')
    else:
        fit.add_argument('--noise-steps', type=int, default=100)
        fit.add_argument('--input-clip', type=float, default=20.,
                         help='Maximum absolute normalized KPI and trace input')
    fit.add_argument('--min-validation-f1', type=float)
    fit.add_argument('--threshold-policy', choices=('validation-f1', 'argmax'), default='validation-f1')
    test.add_argument('--checkpoint', required=True)
    test.add_argument('--split', choices=('val', 'test'), default='test')
    test.add_argument('--batch-size', type=int)
    test.add_argument('--top-k', type=int, default=5)
    args = parser.parse_args()
    if args.command == 'preprocess':
        if args.limit_per_group < 0 or args.max_templates < 1:
            parser.error('Use a nonnegative window limit and at least one log template')
        if not 0 < args.test_ratio < 1:
            parser.error('--test-ratio must be between 0 and 1')
        if args.window_cache and args.split_policy not in (None, 'chronological', re2ob.POLICY):
            parser.error('--window-cache requires a chronological or case-stratified split')
        cfg = json.loads(Path(args.config).read_text())
        if args.data_root:
            cfg['data_root'] = args.data_root
        policy = args.split_policy or (None if eadro or cfg['app'] == re2ob.APP else 'chronological')
        preprocess(cfg, args.cache, args.limit_per_group, args.max_templates,
                   args.hawkes_backend, args.window_cache, policy, args.test_ratio)
        return
    if args.threads < 1 or (args.batch_size is not None and args.batch_size < 1):
        parser.error('Thread count and batch size must be positive')
    torch.set_num_threads(args.threads)
    device = device_for(args.device)
    if args.command == 'train':
        if min(args.epochs, args.graph_hidden) < 1 or args.lr <= 0 or not 0 <= args.alpha <= 1:
            parser.error('Check epochs, graph width, learning rate and alpha')
        if args.min_validation_f1 is not None and not 0 <= args.min_validation_f1 <= 1:
            parser.error('--min-validation-f1 must be between 0 and 1')
        options = None
        if eadro:
            if args.kernel_size < 1:
                parser.error('--kernel-size must be positive')
        else:
            if args.noise_steps < 1:
                parser.error('--noise-steps must be positive')
            if not math.isfinite(args.input_clip) or args.input_clip <= 0:
                parser.error('--input-clip must be positive and finite')
            options = dict(graph_hidden=args.graph_hidden, noise_steps=args.noise_steps,
                           input_clip=args.input_clip)
        train(args, device, model_class=model_class, model_name=model_name, model_options=options)
    else:
        evaluate(args, device, model_class=model_class, model_name=model_name)


if __name__ == '__main__':
    main()
