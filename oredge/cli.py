"""Preprocess, train and evaluate the OrEdge detection baseline."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score, precision_recall_fscore_support
from torch.utils.data import DataLoader, Dataset

from eadro.data import SPLIT_POLICIES, Windows, preprocess
from teacher import re2ob
from teacher.cli import device_for, threshold_from
from teacher.data import dump

from .model import OrEdge, loss_fn


TRACE_MODES = ('latency-zero', 'latency-count')


class TrainingWindows(Dataset):
    """Attach partial service supervision to the shared training windows."""

    def __init__(self, windows, fraction):
        self.windows = windows
        nodes = len(windows.meta['services'])
        labels = np.zeros((len(windows.rows), nodes), dtype=np.int8)
        for index, row in enumerate(windows.rows):
            if row['y']:
                if 0 <= row['target'] < nodes:
                    labels[index, row['target']] = 1
                else:
                    labels[index] = -1
        # Match the released loader's per-service, per-class periodic label mask.
        # Do not mask the initial window-length prefix of training windows.
        maskable = np.arange(len(labels))[:, None] >= windows.meta['steps']
        if fraction < 1:
            for cls in (0, 1):
                labeled = labels == cls
                cumulative = np.cumsum(labeled & maskable, axis=0)
                labels[labeled & maskable & (cumulative % 10 >= 10 * fraction)] = -1
        self.labels = torch.from_numpy(labels)

    def __len__(self):
        return len(self.windows)

    def __getitem__(self, index):
        kpi, traces, logs, _, _ = self.windows[index]
        return kpi, traces, logs, self.labels[index]


def model_inputs(batch, device, trace_mode):
    kpi, traces, logs = batch[:3]
    if trace_mode == 'latency-zero':
        # Public Eadro chunks allocate two channels but write only channel 0.
        traces = torch.cat((traces, torch.zeros_like(traces)), dim=-1)
    return tuple(values.to(device) for values in (kpi, logs, traces))


def synchronize(device):
    if device.type == 'cuda':
        torch.cuda.synchronize(device)


@torch.inference_mode()
def predict(model, loader, device, trace_mode):
    model.eval()
    rows, timings = [], []
    for batch in loader:
        inputs = model_inputs(batch, device, trace_mode)
        synchronize(device)
        started = time.perf_counter()
        predictions = model(*inputs)['probability']
        synchronize(device)
        timings.append(time.perf_counter() - started)
        rows.extend(dict(y=y, probability=p) for y, p in
                    zip(batch[3].tolist(), predictions.tolist(), strict=True))
    if not rows or not all(np.isfinite(row['probability']) for row in rows):
        raise ValueError('OrEdge evaluation requires finite predictions on a nonempty split')
    return rows, timings


def detection_metrics(rows, threshold):
    y = np.array([row['y'] for row in rows])
    probabilities = np.array([row['probability'] for row in rows])
    precision, recall, f1, _ = precision_recall_fscore_support(
        y, probabilities >= threshold, average='binary', zero_division=0)
    return dict(windows=len(rows), positive=int(y.sum()), threshold=threshold,
                precision=float(precision), recall=float(recall), f1=float(f1),
                pr_auc_ap=float(average_precision_score(y, probabilities)) if len(set(y)) == 2 else None)


def model_sizes(model):
    params = sum(p.numel() for p in model.parameters())
    return dict(parameters=params, core_parameters=sum(p.numel() for p in model.core.parameters()),
                reconstruction_parameters=params - sum(p.numel() for p in model.classifier.parameters()))


def train(args, device):
    config = json.loads(Path(args.config).read_text())
    options = config['training']
    fraction = options['label_fraction']
    decay, floor = options['reconstruction_decay_epochs'], options['reconstruction_weight_floor']
    if not (0 < fraction <= 1 and type(decay) is int and 1 <= decay < args.epochs
            and 0 <= floor < 1 and options['lr'] > 0 and options['weight_decay'] >= 0
            and options['abnormal_weight'] > 0 and options['anomaly_margin'] >= 0
            and options['unlabeled_weight'] >= 0):
        raise ValueError('Check OrEdge training settings and allow epochs beyond reconstruction warmup')

    torch.manual_seed(args.seed)
    metadata = json.loads((Path(args.cache) / 'metadata.json').read_text())
    trace_mode = args.trace_mode
    if trace_mode == 'auto':
        trace_mode = 'latency-count' if metadata['app'] == re2ob.APP else 'latency-zero'
    trace_count = trace_mode == 'latency-count'
    train_data = Windows(args.cache, 'train', trace_count=trace_count)
    val_data = Windows(args.cache, 'val', trace_count=trace_count)
    training = TrainingWindows(train_data, fraction)
    meta = train_data.meta
    kpi, _, logs, _, _ = train_data[0]
    model_options = dict(config['model'], steps=meta['steps'], kpi_dim=kpi.shape[-1],
                         log_dim=logs.shape[-1], trace_dim=2,
                         lambda_orthogonal=config['orthogonal_weight_by_app'][meta['app']])
    model = OrEdge(**model_options).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=options['lr'], weight_decay=options['weight_decay'])
    schedule = torch.optim.lr_scheduler.StepLR(optimizer, step_size=100, gamma=.9)
    loader = DataLoader(training, batch_size=args.batch_size, shuffle=True,
                        generator=torch.Generator().manual_seed(args.seed))
    val = DataLoader(val_data, batch_size=args.batch_size)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    if (out / 'best.pt').exists():
        raise FileExistsError('Use a fresh OrEdge model directory')
    history, best = [], None
    started = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        model.train()
        sums = torch.zeros(3, dtype=torch.float64, device=device)
        rec_weight = max(1 / ((epoch - 1) // decay + 1), floor)
        for batch_index, batch in enumerate(loader, 1):
            labels = batch[-1].to(device)
            optimizer.zero_grad(set_to_none=True)
            losses = loss_fn(model(*model_inputs(batch, device, trace_mode)), labels, rec_weight,
                             options['abnormal_weight'], options['unlabeled_weight'],
                             options['anomaly_margin'])
            if not torch.isfinite(losses[0]):
                raise ValueError(f'Nonfinite OrEdge loss at epoch {epoch}, batch {batch_index}')
            losses[0].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10., error_if_nonfinite=True)
            optimizer.step()
            sums += torch.stack([loss.detach() for loss in losses]) * len(labels)
        schedule.step()
        rows, _ = predict(model, val, device, trace_mode)
        threshold = threshold_from(rows)
        report = detection_metrics(rows, threshold)
        # The reconstruction-only warmup cannot select an untrained classifier.
        if rec_weight < 1 and (best is None or report['f1'] > best):
            best = report['f1']
            torch.save(dict(model=model.state_dict(), model_config=model_options, metadata=meta,
                            trace_mode=trace_mode, threshold=threshold, seed=args.seed,
                            epoch=epoch, validation=report, batch_size=args.batch_size,
                            training=options), out / 'best.pt')
        average = (sums / len(training)).tolist()
        record = dict(epoch=epoch, reconstruction_weight=rec_weight,
                      loss=average[0], reconstruction_loss=average[1], classification_loss=average[2],
                      validation=report)
        history.append(record)
        print(json.dumps(record), flush=True)

    synchronize(device)
    dump(out / 'history.json', history)
    labels = training.labels
    dump(out / 'training.json', dict(training_seconds=time.perf_counter() - started,
                                    model='oredge', app=meta['app'], epochs=args.epochs,
                                    device=str(device), batch_size=args.batch_size, seed=args.seed,
                                    train_windows=len(training), validation_windows=len(val_data),
                                    source_windows=meta['source_windows'], model_config=model_options,
                                    trace_mode=trace_mode,
                                    training=options, labeled_normal_services=int((labels == 0).sum()),
                                    labeled_abnormal_services=int((labels == 1).sum()),
                                    unlabeled_services=int((labels < 0).sum()), **model_sizes(model)))


def evaluate(args, device):
    started = time.perf_counter()
    state = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    trace_count = state['trace_mode'] == 'latency-count'
    windows = Windows(args.cache, args.split, trace_count=trace_count)
    if windows.meta != state['metadata']:
        raise ValueError('OrEdge checkpoint/cache metadata mismatch')
    model = OrEdge(**state['model_config']).to(device)
    model.load_state_dict(state['model'])
    threshold = state['threshold']
    batch_size = args.batch_size if args.batch_size is not None else state['batch_size']
    rows, times = predict(model, DataLoader(windows, batch_size=batch_size), device, state['trace_mode'])
    report = detection_metrics(rows, threshold)
    events, detected = set(), set()
    for prediction, row in zip(rows, windows.rows, strict=True):
        prediction.update(window_id=f"{row['run']}:{row['end']:.3f}",
                          alert=prediction['probability'] >= threshold)
        if prediction['y']:
            events.update(row['event_ids'])
            if prediction['alert']:
                detected.update(row['event_ids'])
    report.update(model='oredge', app=windows.meta['app'], split=args.split, epoch=state['epoch'],
                  threshold_policy='validation-f1', independent_events=len(events),
                  detected_events=len(detected), event_recall=len(detected) / len(events) if events else None,
                  source_windows=windows.meta['source_windows'], split_policy=windows.meta['split_policy'],
                  smoke_limit_per_group=windows.meta['smoke_limit_per_group'], batch_size=batch_size,
                  hawkes_backend=windows.meta['hawkes_backend'], seed=state['seed'], device=str(device),
                  trace_mode=state['trace_mode'],
                  trace_features=(windows.meta['trace_with_count_features'] if trace_count
                                  else ['in_latency_ms', 'constant_zero']),
                  forward_seconds=sum(times), test_seconds=time.perf_counter() - started, **model_sizes(model))
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    dump(out / 'predictions.json', rows)
    dump(out / 'evaluation.json', report)
    print(json.dumps(report, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    prep = commands.add_parser('preprocess')
    prep.add_argument('--config', required=True, help='Dataset config')
    prep.add_argument('--data-root')
    prep.add_argument('--cache', required=True)
    prep.add_argument('--window-cache', help='Match the exact windows of a Teacher cache')
    prep.add_argument('--split-policy', choices=SPLIT_POLICIES)
    prep.add_argument('--test-ratio', type=float, default=.3)
    prep.add_argument('--limit-per-group', type=int, default=0)
    prep.add_argument('--re2ob-smoke-groups', type=int, default=0)
    prep.add_argument('--max-templates', type=int)
    prep.add_argument('--hawkes-backend', choices=('scipy', 'tick'), default='scipy')
    fit = commands.add_parser('train')
    test = commands.add_parser('evaluate')
    for command in (fit, test):
        command.add_argument('--cache', required=True)
        command.add_argument('--output', required=True)
        command.add_argument('--device', choices=('auto', 'cpu', 'cuda'), default='auto')
        command.add_argument('--threads', type=int, default=2)
        command.add_argument('--batch-size', type=int)
    fit.add_argument('--config', default='configs/oredge.json', help='Model and training config')
    fit.add_argument('--epochs', type=int, default=20)
    fit.add_argument('--seed', type=int, default=42)
    fit.add_argument('--trace-mode', choices=('auto', *TRACE_MODES), default='auto')
    test.add_argument('--checkpoint', required=True)
    test.add_argument('--split', choices=('val', 'test'), default='test')
    args = parser.parse_args()
    if args.command == 'preprocess':
        cfg = json.loads(Path(args.config).read_text())
        if args.data_root:
            cfg['data_root'] = args.data_root
        if args.re2ob_smoke_groups and cfg['app'] != re2ob.APP:
            parser.error('--re2ob-smoke-groups is specific to RE2-OB')
        if args.window_cache and (args.limit_per_group or args.re2ob_smoke_groups):
            parser.error('--window-cache inherits the source smoke limits')
        maximum = args.max_templates if args.max_templates is not None else {'TT': 59, 'SN': 6, 'RE2OB': 32}[cfg['app']]
        if min(args.limit_per_group, args.re2ob_smoke_groups) < 0 or maximum < 1 or not 0 < args.test_ratio < 1:
            parser.error('Check window/group limits, template count and test ratio')
        if args.re2ob_smoke_groups:
            cfg['re2ob_smoke_groups'] = args.re2ob_smoke_groups
        preprocess(cfg, args.cache, args.limit_per_group, maximum, args.hawkes_backend,
                   args.window_cache, args.split_policy, args.test_ratio, trace_count=True)
        return
    if args.threads < 1 or (args.batch_size is not None and args.batch_size < 1):
        parser.error('Thread count and batch size must be positive')
    torch.set_num_threads(args.threads)
    device = device_for(args.device)
    if args.command == 'train':
        args.batch_size = args.batch_size or 16
        train(args, device)
    else:
        evaluate(args, device)


if __name__ == '__main__':
    main()
