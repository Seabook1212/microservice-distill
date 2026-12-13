"""Prepare, train and evaluate the ART anomaly detection baseline."""

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Callable, NamedTuple

import numpy as np
import torch
from scipy.stats import genpareto
from sklearn.metrics import f1_score
from torch_geometric.loader import DataLoader

from teacher.cli import device_for, metrics, threshold_from
from teacher.data import dump

from .data import PrefixGraphs, Windows, prepare
from .model import ART, deviations, diagnose
from .triage import fit_tree, predict_type


class ForecastMethod(NamedTuple):
    name: str
    model: type[torch.nn.Module]
    score: Callable


ART_METHOD = ForecastMethod('art', ART, diagnose)


def evt_threshold(scores, risk=.01, level=.95):
    """Fit the fixed peaks-over-threshold calibration used at evaluation."""
    scores = np.asarray(scores, dtype=np.float64)
    if len(scores) == 0 or not np.isfinite(scores).all():
        raise ValueError('EVT calibration requires finite normal validation scores')
    fallback = float(np.quantile(scores, 1 - risk, method='higher'))
    initial = np.quantile(scores, level)
    peaks = scores[scores > initial] - initial
    tail = len(peaks) / len(scores)
    if len(peaks) < 5 or np.unique(peaks).size < 2 or risk >= tail:
        return float(np.nextafter(fallback, np.inf)), 'empirical'
    shape, _, scale = genpareto.fit(peaks, floc=0)
    threshold = initial + genpareto.isf(risk / tail, shape, loc=0, scale=scale)
    if not np.isfinite(threshold):
        return float(np.nextafter(fallback, np.inf)), 'empirical'
    return float(np.nextafter(threshold, np.inf)), 'pareto'


def forecast_epoch(model, loader, device, optimizer=None, *, method_name='art'):
    model.train(optimizer is not None)
    total, observed = 0., 0
    with torch.set_grad_enabled(optimizer is not None):
        for batch_index, batch in enumerate(loader, 1):
            batch = batch.to(device)
            error, mask = deviations(model(batch.x, batch.edge_index), batch.x)
            count = int(mask.sum())
            if count == 0:
                continue
            loss = error.sum() / count
            if not torch.isfinite(loss):
                phase = 'train' if optimizer is not None else 'validation'
                raise ValueError(f'Nonfinite {method_name.upper()} forecast loss in {phase} batch {batch_index}')
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
            total += float(loss.detach()) * count
            observed += count
    if not observed:
        raise ValueError('Normal forecast windows must contain observed targets')
    return total / observed


@torch.no_grad()
def predict(model, dataset, batch_size, device, top_services, method=ART_METHOD):
    model.eval()
    elapsed, offset, rows = 0., 0, []
    for batch in DataLoader(dataset, batch_size=batch_size):
        batch = batch.to(device)
        if device.type == 'cuda':
            torch.cuda.synchronize(device)
        started = time.perf_counter()
        forecast = model(batch.x, batch.edge_index)
        if device.type == 'cuda':
            torch.cuda.synchronize(device)
        elapsed += time.perf_counter() - started
        error, _ = deviations(forecast, batch.x)
        sld, suspiciousness = method.score(
            error.reshape(-1, model.services, model.channels), top_services
        )
        scores = sld.sum(1)
        if not (torch.isfinite(scores).all() and torch.isfinite(suspiciousness).all()):
            raise ValueError(f'Nonfinite {method.name.upper()} anomaly score or service ranking')
        order = suspiciousness.argsort(dim=1, descending=True, stable=True)
        for row, score, ranking, vector in zip(dataset.rows[offset:offset + len(sld)],
                                               scores.tolist(), order.tolist(), sld.tolist(), strict=True):
            rows.append(dict(y=row['y'], target=row['target'], probability=score, ranking=ranking,
                             sld=vector, event_ids=row['event_ids'],
                             window_id=f"{row['run']}:{row['end']:.3f}"))
        offset += len(sld)
    return rows, elapsed


def fit_triage(rows, fault_types, max_clusters):
    by_event = defaultdict(list)
    for row in rows:
        if len(row['event_ids']) == 1:
            event = row['event_ids'][0]
            if fault_types.get(event):
                by_event[event].append(row['sld'])
    events = sorted(by_event)
    tree = fit_tree([np.mean(by_event[e], axis=0) for e in events],
                    [fault_types[e] for e in events], max_clusters)
    return tree, events


def train(args, graphs, device, method=ART_METHOD, model_options=None):
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    if (out / 'best.pt').exists():
        raise FileExistsError(f'Use a fresh {method.name.upper()} model directory')
    torch.manual_seed(args.seed)
    train_normal = Windows(graphs, 'train', label=0)
    val_normal = Windows(graphs, 'val', label=0)
    if not len(train_normal) or not len(val_normal):
        raise ValueError(f'{method.name.upper()} needs known-normal windows in train and validation')
    meta = train_normal.source.meta
    model_config = dict(services=len(meta['services']), channels=len(meta['features']), **(model_options or {}))
    model = method.model(**model_config).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    loader = DataLoader(train_normal, batch_size=args.batch_size, shuffle=True,
                        generator=torch.Generator().manual_seed(args.seed))
    val_loader = DataLoader(val_normal, batch_size=args.batch_size)
    history = []
    best_loss, weights, selected_epoch = float('inf'), None, 0
    started = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        loss = forecast_epoch(model, loader, device, optimizer, method_name=method.name)
        val_loss = forecast_epoch(model, val_loader, device, method_name=method.name)
        if val_loss < best_loss:
            best_loss, selected_epoch = val_loss, epoch
            weights = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        entry = dict(epoch=epoch, normal_train_mse=loss, normal_validation_mse=val_loss)
        history.append(entry)
        print(json.dumps(entry), flush=True)
    model.load_state_dict(weights)
    val_rows, _ = predict(model, Windows(graphs, 'val'), args.batch_size, device, args.top_services, method)
    evt, evt_method = evt_threshold([row['probability'] for row in val_rows if row['y'] == 0],
                                    args.risk, args.tail_level)
    threshold = evt if args.threshold_policy == 'evt' else threshold_from(val_rows)
    fault_types = graphs.meta['fault_types']
    positives, _ = predict(model, Windows(graphs, 'train', label=1), args.batch_size, device,
                           args.top_services, method)
    tree, triage_events = fit_triage(positives, fault_types, args.max_clusters)
    torch.save(dict(kind=method.name, model=weights, model_config=model_config, epoch=selected_epoch,
                    metadata=meta, graph_metadata=graphs.meta, threshold=threshold,
                    evt_threshold=evt, evt_method=evt_method, threshold_policy=args.threshold_policy,
                    seed=args.seed, batch_size=args.batch_size, top_services=args.top_services,
                    triage_tree=tree, triage_events=triage_events, validation=metrics(val_rows, threshold)),
               out / 'best.pt')
    dump(out / 'history.json', history)
    dump(out / 'training.json', dict(training_seconds=time.perf_counter() - started,
                                     epochs=args.epochs, selected_epoch=selected_epoch,
                                     normal_train_windows=len(train_normal), normal_val_windows=len(val_normal),
                                     triage_initialization_events=len(triage_events), device=str(device),
                                     parameters=sum(p.numel() for p in model.parameters())))


def evaluate(args, graphs, device, method=ART_METHOD):
    started = time.perf_counter()
    state = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    dataset = Windows(graphs, args.split)
    if (state.get('kind') != method.name or state['metadata'] != dataset.source.meta
            or state['graph_metadata'] != graphs.meta):
        raise ValueError(f'{method.name.upper()} checkpoint, node features and prefix graph cache must match')
    model = method.model(**state['model_config']).to(device)
    model.load_state_dict(state['model'])
    batch_size = args.batch_size or state['batch_size']
    rows, elapsed = predict(model, dataset, batch_size, device, state['top_services'], method)
    threshold = state['threshold']
    report = metrics(rows, threshold)
    report['fixed_evt'] = metrics(rows, state['evt_threshold'])
    types, predicted_types, correct_alerts = [], [], 0
    all_events, alerted_events = set(), set()
    services = state['metadata']['services']
    features = state['metadata']['features']
    for row in rows:
        evidence = row.pop('sld')
        predicted, channels = predict_type(state['triage_tree'], evidence)
        ids = row['event_ids']
        actual = graphs.meta['fault_types'].get(ids[0]) if len(ids) == 1 else None
        row['anomaly_score'] = row.pop('probability')
        row['alert'] = row['anomaly_score'] >= threshold
        row['target_service'] = services[row['target']] if row['target'] >= 0 else None
        row['ranking'] = [services[i] for i in row['ranking']]
        row['top_k'] = row['ranking'][:args.top_k] if row['alert'] else []
        row.update(fault_type=actual, predicted_fault_type=predicted if row['alert'] else None,
                   triage_channels=[features[i] for i in channels] if row['alert'] else [])
        if row['y'] == 1:
            all_events.update(ids)
            if row['alert']:
                alerted_events.update(ids)
            if actual is not None and predicted is not None:
                types.append(actual)
                predicted_types.append(predicted)
                correct_alerts += int(row['alert'] and actual == predicted)
    report.update(model=method.name, split=args.split, device=str(device), epoch=state['epoch'],
                  threshold_policy=state['threshold_policy'], evt_method=state['evt_method'],
                  source_windows=graphs.meta['source_windows'], split_audit=state['metadata'].get('split_audit'),
                  smoke_limit_per_group=state['metadata']['smoke_limit_per_group'], seed=state['seed'],
                  split_strategy=state['metadata']['config'].get('split_strategy'),
                  batch_size=batch_size, forward_seconds=elapsed,
                  parameters=sum(p.numel() for p in model.parameters()),
                  independent_events=len(all_events), detected_events=len(alerted_events),
                  event_recall=len(alerted_events) / len(all_events) if all_events else None,
                  failure_triage=dict(windows=len(types), training_events=len(state['triage_events']),
                                      weighted_f1=float(f1_score(types, predicted_types, average='weighted',
                                                                 zero_division=0)) if types else None,
                                      gated_accuracy=correct_alerts / len(types) if types else None))
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    dump(out / 'predictions.json', rows)
    report['test_seconds'] = time.perf_counter() - started
    dump(out / 'evaluation.json', report)
    print(json.dumps(report, indent=2))


def main(method=ART_METHOD):
    parser = argparse.ArgumentParser(description=f'Prepare, train and evaluate {method.name.upper()}.')
    commands = parser.add_subparsers(dest='command', required=True)
    prep = commands.add_parser('prepare')
    prep.add_argument('--data-root')
    fit = commands.add_parser('train')
    test = commands.add_parser('evaluate')
    for command in (prep, fit, test):
        command.add_argument('--cache', required=True, help='Teacher feature cache')
        command.add_argument('--output', required=True)
    for command in (fit, test):
        command.add_argument('--graphs', required=True, help='Prepared history-only call graphs')
        command.add_argument('--device', choices=('auto', 'cpu', 'cuda'), default='auto')
        command.add_argument('--threads', type=int, default=2)
    fit.add_argument('--epochs', type=int, default=20)
    fit.add_argument('--batch-size', type=int, default=16)
    fit.add_argument('--seed', type=int, default=42)
    fit.add_argument('--lr', type=float, default=.001)
    fit.add_argument('--top-services', type=int, default=3)
    fit.add_argument('--max-clusters', type=int, default=25)
    fit.add_argument('--threshold-policy', choices=('evt', 'validation-f1'), default='evt')
    fit.add_argument('--risk', type=float, default=.01)
    fit.add_argument('--tail-level', type=float, default=.95)
    if method != ART_METHOD:
        fit.add_argument('--config', help='JSON model settings')
    test.add_argument('--checkpoint', required=True)
    test.add_argument('--split', choices=('val', 'test'), default='test')
    test.add_argument('--batch-size', type=int)
    test.add_argument('--top-k', type=int, default=5)
    args = parser.parse_args()
    if args.command == 'prepare':
        prepare(args.cache, args.output, args.data_root)
        return
    if args.threads < 1 or (args.batch_size is not None and args.batch_size < 1):
        parser.error('Batch size and thread count must be positive')
    torch.set_num_threads(args.threads)
    device = device_for(args.device)
    graphs = PrefixGraphs(args.cache, args.graphs)
    if args.command == 'train':
        if (min(args.epochs, args.top_services, args.max_clusters) < 1 or not 0 < args.lr
                or not 0 < args.risk < 1 or not 0 < args.tail_level < 1):
            parser.error('Check epochs, top services, cluster limit, learning rate and EVT parameters')
        config_path = getattr(args, 'config', None)
        model_options = json.loads(Path(config_path).read_text())['model'] if config_path else None
        train(args, graphs, device, method, model_options)
    else:
        if args.top_k < 1:
            parser.error('--top-k must be positive')
        evaluate(args, graphs, device, method)


if __name__ == '__main__':
    main()
