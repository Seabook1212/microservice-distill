"""Train, evaluate and run TVDiag on cached incident windows."""

import argparse
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import precision_recall_fscore_support
from torch_geometric.data import Batch
from torch_geometric.loader import DataLoader

from teacher.cli import device_for
from teacher.data import dump

from .data import IncidentCache, IncidentWindows
from .model import DiagnosisLoss, TVDiag, drop_non_root


def synchronize(device):
    if device.type == 'cuda':
        torch.cuda.synchronize(device)


def decoded(output, batch, services, classes, top_k, instance_services=None):
    roots, types, _ = output
    probabilities = types.softmax(dim=1).tolist()
    ptr = batch.ptr.tolist()
    service_ids = batch.service_id.tolist()
    candidate = batch.candidate.tolist()
    scores = roots.tolist()
    for i, (start, end) in enumerate(zip(ptr, ptr[1:])):
        ranking = sorted((j for j in range(start, end) if candidate[j]),
                         key=lambda j: scores[j], reverse=True)
        type_index = max(range(len(classes)), key=probabilities[i].__getitem__)
        row = dict(
            window_id=batch.window_id[i], ranking=[service_ids[j] for j in ranking],
            top_k=[dict(service=services[service_ids[j]], score=scores[j]) for j in ranking[:top_k]],
            predicted_type=classes[type_index],
            type_probabilities=dict(zip(classes, probabilities[i])),
        )
        if instance_services is not None:
            by_service = {}
            for j in ranking:
                node = service_ids[j]
                by_service.setdefault(instance_services[node], scores[j])
            row['top_k'] = [dict(instance=services[service_ids[j]],
                                 service=instance_services[service_ids[j]], score=scores[j])
                            for j in ranking[:top_k]]
            row['service_top_k'] = [dict(service=name, score=by_service[name]) for name in list(by_service)[:top_k]]
            row['service_ranking'] = list(by_service)
        yield row


@torch.inference_mode()
def predict(model, data, loader, device, top_k):
    model.eval()
    rows, seconds = [], 0.
    for batch in loader:
        batch = batch.to(device)
        synchronize(device)
        start = time.perf_counter()
        output = model(batch)
        synchronize(device)
        seconds += time.perf_counter() - start
        for row in decoded(output, batch, data.cache.services, data.cache.classes, top_k,
                           data.cache.instance_services):
            source = data.rows[len(rows)]
            root = source['target']
            # If the root service is unavailable or masked, its rank is undefined.
            rank = row['ranking'].index(root) + 1 if root in row['ranking'] else None
            row.update(file=source['file'], event_id=source['event_ids'][0], rank=rank,
                       actual_root=data.cache.services[root] if root >= 0 else None,
                       actual_type=source['fault_type'])
            if data.cache.native:
                service = source['root_service']
                ranked_services = row.pop('service_ranking')
                row.update(actual_service=service, service_rank=ranked_services.index(service) + 1
                           if service in ranked_services else None)
            row.pop('ranking')
            rows.append(row)
    return rows, seconds


def scores(rows, classes, trained_roots):
    def ranking_metrics(selected, field='rank'):
        ranks = [r[field] for r in selected]
        return dict(denominator=len(ranks),
                    **{f'top{k}': sum(rank is not None and rank <= k for rank in ranks) / len(ranks) if ranks else None
                       for k in (1, 3, 5)},
                    mrr=sum(1 / rank for rank in ranks if rank is not None) / len(ranks) if ranks else None,
                    mrr_at_3=sum(1 / rank for rank in ranks if rank is not None and rank <= 3) / len(ranks)
                    if ranks else None)

    valid = [r for r in rows if r['rank'] is not None]
    seen = [r for r in valid if r['actual_root'] in trained_roots]
    unseen = [r for r in valid if r['actual_root'] not in trained_roots]
    typed = [r for r in rows if r['actual_type']]
    y = [r['actual_type'] for r in typed]
    yhat = [r['predicted_type'] for r in typed]
    fti = dict(denominator=len(typed), support=dict(Counter(y)), missing_type_windows=len(rows) - len(typed),
               unseen_type_windows=sum(label not in classes for label in y), accuracy=None,
               macro_f1=None, weighted_precision=None, weighted_recall=None, weighted_f1=None)
    if typed:
        fti['accuracy'] = sum(a == b for a, b in zip(y, yhat)) / len(typed)
        fti['macro_f1'] = float(precision_recall_fscore_support(y, yhat, average='macro', zero_division=0)[2])
        weighted = precision_recall_fscore_support(y, yhat, average='weighted', zero_division=0)
        fti.update(zip(('weighted_precision', 'weighted_recall', 'weighted_f1'), map(float, weighted[:3])))
    report = dict(windows=len(rows), independent_events=len({r['event_id'] for r in rows}),
                  localization=ranking_metrics(valid), seen_root=ranking_metrics(seen),
                  unseen_root=ranking_metrics(unseen), failure_type=fti)
    service_rows = [r for r in rows if r.get('actual_service')]
    if service_rows:
        report['service_localization'] = ranking_metrics(service_rows, 'service_rank')
        report['service_localization']['missing_candidate_windows'] = sum(r['service_rank'] is None
                                                                          for r in service_rows)
    return report


def make_model(cache, options):
    return TVDiag(cache.columns, cache.steps, len(cache.classes),
                  **dict(options, project_input=not cache.native))


def train(args, device):
    cfg = json.loads(Path(args.config).read_text()) if args.config else {}
    settings = cfg.get('tvdiag', {})
    seed = args.seed if args.seed is not None else cfg.get('seed', 42)
    epochs = args.epochs if args.epochs is not None else settings.get('epochs', cfg.get('epochs', 20))
    batch_size = args.batch_size if args.batch_size is not None else settings.get('batch_size', cfg.get('batch_size', 16))
    drop = settings.get('node_drop', 0.2)
    model_options = settings.get('model', {})
    loss_options = settings.get('loss', {})
    if epochs < 1 or batch_size < 1 or not 0 <= drop < 1 or model_options.get('layers', 2) < 1:
        raise ValueError('Positive epochs, batch size and layer count required, with 0 <= node_drop < 1')
    if loss_options.get('temperature', 0.3) <= 0 or loss_options.get('contrast_weight', 0.1) < 0:
        raise ValueError('Use positive temperature and nonnegative contrast_weight')
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(args.threads if args.threads is not None else cfg.get('threads', 2))
    cache = IncidentCache(args.cache, args.data_root, args.static_topology)
    if cfg and cfg.get('app', cache.app) != cache.app:
        raise ValueError('Configuration app does not match the window cache')
    training, validation = (IncidentWindows(cache, split) for split in ('train', 'val'))
    trained_roots = sorted({cache.services[r['target']] for r in training.rows if r['target'] >= 0})
    if not cache.classes or not trained_roots:
        raise ValueError('TVDiag training requires at least one mapped root and one known fault type')
    if not len(validation):
        raise ValueError('TVDiag requires an incident validation split for checkpoint selection')

    model = make_model(cache, model_options).to(device)
    loss_fn = DiagnosisLoss(**loss_options).to(device)
    optimizer = torch.optim.Adam([*model.parameters(), *loss_fn.parameters()],
                                 lr=settings.get('lr', cfg.get('lr', 0.001)),
                                 weight_decay=settings.get('weight_decay', 0.0001))

    def collate(graphs):
        augmented = [drop_non_root(graph, drop) for graph in graphs] if drop else []
        return Batch.from_data_list(graphs + [a for a, g in zip(augmented, graphs) if a is not g])

    train_loader = torch.utils.data.DataLoader(training, batch_size=batch_size, shuffle=True, collate_fn=collate)
    val_loader = DataLoader(validation, batch_size=batch_size)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    audit = cache.audit()
    dump(out / 'data_audit.json', audit)
    if any(audit['event_overlap'].values()):
        print('The source split shares injection events across splits. See data_audit.json.', flush=True)
    metadata = dict(model='tvdiag', app=cache.app, model_options=model_options, loss_options=loss_options,
                    input_mode='instance-fasttext' if cache.native else 'shared-input',
                    fault_types=cache.classes, trained_roots=trained_roots, node_drop=drop,
                    seed=seed, batch_size=batch_size, static_topology=args.static_topology,
                    feature_signature=cache.feature_signature, source_windows=cache.source_windows)
    history, best = [], (-1., -1.)
    started = time.perf_counter()
    for epoch in range(1, epochs + 1):
        model.train()
        totals = Counter()
        for batch in train_loader:
            batch = batch.to(device)
            optimizer.zero_grad()
            loss, parts = loss_fn(model(batch), batch)
            if not torch.isfinite(loss):
                raise FloatingPointError(f'Nonfinite TVDiag loss at epoch {epoch}')
            loss.backward()
            optimizer.step()
            totals.update(loss=float(loss.detach()), **{k: float(v) for k, v in parts.items()})
        report = scores(predict(model, validation, val_loader, device, 1)[0], cache.classes, trained_roots)
        selection = (report['localization']['mrr'], report['failure_type']['macro_f1'])
        selection = tuple(-1. if value is None else value for value in selection)
        if epoch == 1 or selection > best:
            best = selection
            tmp = out / 'best.pt.tmp'
            torch.save(dict(metadata, epoch=epoch, state_dict=model.state_dict(),
                            loss_state_dict=loss_fn.state_dict(), validation=report), tmp)
            tmp.replace(out / 'best.pt')
        epoch_record = dict(epoch=epoch, updates=len(train_loader),
                            losses={k: v / len(train_loader) for k, v in totals.items() if not k.endswith('_labels')},
                            root_labels=int(totals['root_labels']), type_labels=int(totals['type_labels']),
                            validation=report, elapsed_seconds=time.perf_counter() - started)
        history.append(epoch_record)
        print(json.dumps(epoch_record), flush=True)
    dump(out / 'history.json', dict(metadata, epochs=history, device=str(device),
                                    training_seconds=time.perf_counter() - started))


def load(args, device, with_labels):
    state = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    if state.get('model') != 'tvdiag':
        raise ValueError('Expected a TVDiag checkpoint')
    cache = IncidentCache(args.cache, args.data_root, state['static_topology'], with_labels)
    if cache.feature_signature != state['feature_signature'] or cache.source_windows != state['source_windows']:
        raise ValueError('Checkpoint and window cache differ in features, window manifest or split')
    classes = state['fault_types']
    if with_labels and cache.classes != classes:
        raise ValueError('Training fault type vocabulary has changed since checkpoint creation')
    cache.classes = classes
    model = make_model(cache, state['model_options']).to(device)
    model.load_state_dict(state['state_dict'])
    return model, cache, state


def evaluate(args, device):
    started = time.perf_counter()
    model, cache, state = load(args, device, with_labels=True)
    data = IncidentWindows(cache, args.split)
    if not len(data):
        raise ValueError(f'No labeled incident windows in {args.split}')
    batch_size = args.batch_size if args.batch_size is not None else state['batch_size']
    rows, seconds = predict(model, data, DataLoader(data, batch_size=batch_size), device, args.top_k)
    report = scores(rows, cache.classes, state['trained_roots'])
    report.update(model='tvdiag', app=cache.app, split=args.split, condition='known_incident',
                  input_mode=state.get('input_mode', 'shared-input'),
                  localization_level='instance' if cache.native else 'service',
                  epoch=state['epoch'], seed=state['seed'], fault_types=cache.classes,
                  parameters=sum(p.numel() for p in model.parameters()), device=str(device),
                  batch_size=batch_size, forward_seconds=seconds, elapsed_seconds=time.perf_counter() - started,
                  data_audit=cache.audit())
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    dump(out / 'evaluation.json', report)
    with (out / 'predictions.jsonl').open('w') as file:
        for row in rows:
            file.write(json.dumps(row, allow_nan=False) + '\n')
    print(json.dumps(report, indent=2))


@torch.inference_mode()
def diagnose(args, device):
    model, cache, state = load(args, device, with_labels=False)
    model.eval()
    batch = Batch.from_data_list([cache.graph(args.window_file)]).to(device)
    row = next(decoded(model(batch), batch, cache.services, state['fault_types'], args.top_k,
                       cache.instance_services))
    row.pop('ranking')
    row.pop('service_ranking', None)
    print(json.dumps(row, indent=2, allow_nan=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    prepare = commands.add_parser('preprocess', help='Extract raw instance graphs and fit alert embeddings')
    prepare.add_argument('--config', required=True, help='TT or SN JSON configuration')
    prepare.add_argument('--cache', required=True, help='Output directory for the instance-level cache')
    prepare.add_argument('--data-root', help='Override the path to raw observations and injection records')
    prepare.add_argument('--window-cache', help='Optional Teacher cache supplying the exact incident windows and split')
    prepare.add_argument('--fasttext-augment-min', type=int)
    for name, handler in [('train', train), ('evaluate', evaluate), ('diagnose', diagnose)]:
        cmd = commands.add_parser(name)
        cmd.set_defaults(handler=handler)
        cmd.add_argument('--cache', required=True, help='Native TVDiag cache or shared-input Teacher cache')
        cmd.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
        cmd.add_argument('--threads', type=int)
        cmd.add_argument('--data-root', help='Override path to the original TT or SN fault records')
        if name in ('train', 'evaluate'):
            cmd.add_argument('--output', required=True)
            cmd.add_argument('--batch-size', type=int)
        if name == 'train':
            cmd.add_argument('--config', help='App JSON config with optional tvdiag settings')
            cmd.add_argument('--epochs', type=int)
            cmd.add_argument('--seed', type=int)
            cmd.add_argument('--static-topology', action='store_true', help='Include the optional TT call prior')
        else:
            cmd.add_argument('--checkpoint', required=True)
            cmd.add_argument('--top-k', type=int, default=5)
            if name == 'evaluate':
                cmd.add_argument('--split', choices=['train', 'val', 'test'], default='test')
            else:
                cmd.add_argument('--window-file', required=True, help='Manifest file name of a window to diagnose')
    args = parser.parse_args()
    if args.command == 'preprocess':
        from .preprocess import preprocess
        preprocess(args)
        return
    for option in ('threads', 'top_k', 'batch_size', 'epochs'):
        value = getattr(args, option, None)
        if value is not None and value < 1:
            parser.error(f'--{option.replace("_", "-")} must be positive')
    try:
        device = device_for(args.device)
    except RuntimeError as exc:
        parser.error(str(exc))
    if args.command != 'train':
        torch.set_num_threads(args.threads or 2)
    args.handler(args, device)


if __name__ == '__main__':
    main()
