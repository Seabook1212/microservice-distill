"""Build incident graphs with raw Jaeger instance IDs and supervised FastText alerts."""

import json
import pickle
import random
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from urllib.parse import unquote

import numpy as np
import torch
from torch_geometric.data import Data

from teacher.cache_storage import create_cache
from teacher.data import SNAdapter, TTAdapter, discover, dump, split_segments, window_identity

from .alerts import MODALITIES, TraceDetector, historical_samples, read_instance_run, resolve_root, window_alerts
from .data import NATIVE_FORMAT


def incident_plan(runs, cfg, window_cache):
    if window_cache:
        source = Path(window_cache)
        meta = json.loads((source / 'metadata.json').read_text())
        if meta['config']['app'] != cfg['app']:
            raise ValueError('The window cache belongs to a different application')
        for key in ('trace_shift_seconds', 'log_shift_seconds'):
            if cfg[key] != meta['config'][key]:
                raise ValueError(f'Timestamp configuration differs from the window cache: {key}')
        manifest = json.loads((source / 'manifest.json').read_text())
        fields = ('file', 'run', 'start', 'end', 'split', 'y', 'event_ids')
        windows = [{key: row[key] for key in fields} for row in manifest
                   if row['y'] == 1 and len(row['event_ids']) == 1]
        provenance = dict(
            split_strategy=meta['config'].get('split_strategy', meta['config'].get('protocol', 'run')),
            smoke_limit_per_group=meta.get('smoke_limit_per_group', 0),
        )
        return windows, window_identity(manifest), meta['config'].get('positive_overlap', 1.0), provenance

    segments = split_segments(runs, cfg.get('protocol', 'run'), cfg.get('development_fold'))
    rows = []
    for run in runs:
        if run['normal']:
            continue
        name = run['name']
        split, start, end = segments[name][0]
        faults = run['meta']['faults']
        for i, fault in enumerate(faults):
            lo, hi = fault['start'], fault['start'] + fault['duration']
            if lo < start or hi > end or lo >= hi:
                continue
            if any(j != i and min(hi, other['start'] + other['duration']) > max(lo, other['start'])
                   for j, other in enumerate(faults)):
                continue
            rows.append(dict(file=f'window_{len(rows):06d}.pt', run=name, start=lo, end=hi,
                             split=split, y=1, event_ids=[f'{name}:{i}']))
    return rows, None, 1.0, {}


def fit_fasttext(fasttext, modality, documents, working, dim, epochs, augment_min, seed):
    """Train the upstream two-pass classifier and sum unique event vectors at encode time."""
    initial = working / f'{modality}-train.txt'
    by_label = defaultdict(list)
    counts = Counter()
    with initial.open('w') as file:
        for row, graph, _ in documents('train'):
            for node, modalities in graph.items():
                words = modalities[modality]
                if not words or (row['root'] is None and row['root_service'] == unquote(node.split('@')[0])):
                    continue
                if node == row['root'] and not row['fault_type']:
                    continue
                label = f'__label__{node}|{row["fault_type"] if node == row["root"] else "normal"}'
                sentence = f'{label} {" ".join(words)}\n'
                file.write(sentence)
                counts[label] += 1
                if len(by_label[label]) < augment_min:
                    by_label[label].append(words)
    if not counts:
        # An empty modality has the same zero representation as an empty alert document.
        return None, dict(training_documents=0, augmented_documents=0, vocabulary=0)
    options = dict(dim=dim, epoch=epochs, minCount=1, minn=0, maxn=0, thread=1, verbose=0)
    model = fasttext.train_supervised(str(initial), **options)
    total = 0
    if augment_min:
        rng = random.Random(seed)
        nearest = {}
        with initial.open('a') as file:
            for label, examples in by_label.items():
                for _ in range(max(0, augment_min - counts[label])):
                    words = rng.choice(examples).copy()
                    i = rng.randrange(len(words))
                    token = words[i]
                    if token not in nearest:
                        matches = model.get_nearest_neighbors(token, k=1)
                        nearest[token] = matches[0][1] if matches else None
                    if nearest[token] is not None:
                        words[i] = nearest[token]
                        file.write(f'{label} {" ".join(words)}\n')
                        total += 1
        if total:
            model = fasttext.train_supervised(str(initial), **options)
    summary = dict(training_documents=sum(counts.values()), augmented_documents=total,
                   vocabulary=len(model.words))
    return model, summary


def preprocess(args):
    try:
        import fasttext
    except ImportError as exc:
        raise RuntimeError('Install FastText 0.9.2 for raw TVDiag preprocessing. See tvdiag/README.md.') from exc

    cfg = json.loads(Path(args.config).read_text())
    if args.data_root:
        cfg['data_root'] = args.data_root
    options = cfg.get('tvdiag', {}).get('alerts', {})
    dim = options.get('embedding_dim', 128)
    epochs = options.get('fasttext_epochs', 5)
    augment_min = args.fasttext_augment_min
    if augment_min is None:
        augment_min = options.get('fasttext_augment_min', 1000)
    contamination = options.get('trace_contamination', 0.05)
    min_trace_samples = options.get('trace_min_samples', 20)
    seed = cfg.get('seed', 42)
    if dim < 1 or epochs < 1 or augment_min < 0 or not 0 < contamination <= 0.5 or min_trace_samples < 2:
        raise ValueError('Invalid TVDiag alert extraction or FastText settings')

    output = create_cache(args.cache)
    if (output / 'manifest.json').exists() or (output / 'metadata.json').exists():
        raise FileExistsError(f'Cache already exists: {output}')
    all_runs = discover(cfg, output)
    rows, source_windows, positive_overlap, provenance = incident_plan(all_runs, cfg, args.window_cache)
    files = {row['file'] for row in rows}
    if len(files) != len(rows) or any(Path(file).name != file for file in files):
        raise ValueError('Expected unique window file names without directory components')
    by_run = defaultdict(list)
    for row in rows:
        by_run[row['run']].append(row)
    raw = {run['name']: run for run in all_runs if run['name'] in by_run}
    if raw.keys() != by_run.keys():
        raise ValueError('Raw data is missing runs from the requested incident window manifest')
    for name in by_run:
        by_run[name].sort(key=lambda row: row['start'])
    adapter = TTAdapter if cfg['app'] == 'TT' else SNAdapter
    detector = TraceDetector(seed, contamination, min_trace_samples)
    with tempfile.TemporaryDirectory(prefix='alerts-', dir=output) as directory:
        working = Path(directory)
        instances, audit = {}, {}
        run_files = {}
        for i, (name, run) in enumerate(raw.items()):
            print(f'Reading instances from {name}', flush=True)
            data = read_instance_run(run, cfg, adapter)
            instances.update(data['nodes'])
            audit[name] = data['audit']
            run_files[name] = working / f'raw_{i}.pkl'
            run_files[name].write_bytes(pickle.dumps(data))
            del data

        def staged_runs():
            for name, file in run_files.items():
                yield name, pickle.loads(file.read_bytes())

        metric_stats, drain, rare = historical_samples(staged_runs, by_run, detector)
        docs_by_split = defaultdict(list)
        skipped = Counter()
        for i, (name, data) in enumerate(staged_runs()):
            trace_alerts = detector.trace_alerts(data['calls'])
            file = working / f'docs_{i}.pkl'
            with file.open('wb') as stream:
                for row in by_run[name]:
                    event_run, index = row['event_ids'][0].rsplit(':', 1)
                    if event_run != name or int(index) < 0:
                        raise ValueError(f'Invalid event identifier: {row["event_ids"][0]}')
                    fault = raw[name]['meta']['faults'][int(index)]
                    overlap = min(row['end'], fault['start'] + fault['duration']) - max(row['start'], fault['start'])
                    fraction = overlap / (row['end'] - row['start'])
                    if fraction + 1e-8 < positive_overlap:
                        raise ValueError(f'Fault and source window differ: {row["file"]}')
                    graph, edges = window_alerts(data, row, metric_stats, drain, rare, trace_alerts)
                    if not graph:
                        skipped[row['split']] += 1
                        continue
                    assigned = resolve_root(fault, adapter, data)
                    service = data['nodes'][assigned][0] if assigned else adapter.fault_service(fault['name'])
                    row = dict(row, root=assigned if assigned in graph else None, root_service=service,
                               fault_type=fault.get('fault') or None)
                    pickle.dump((row, graph, edges), stream)
                    if file not in docs_by_split[row['split']]:
                        docs_by_split[row['split']].append(file)

        def documents(split):
            for file in docs_by_split[split]:
                with file.open('rb') as stream:
                    while stream.peek(1):
                        row, graph, edges = pickle.load(stream)
                        if row['split'] == split:
                            yield row, graph, edges

        encoders, embedding_audit = {}, {}
        for modality in MODALITIES:
            print(f'Fitting {modality} FastText', flush=True)
            model, report = fit_fasttext(fasttext, modality, documents, working, dim, epochs, augment_min, seed)
            encoders[modality] = ({token: model.get_word_vector(token) for token in model.words}
                                  if model is not None else {})
            if model is not None:
                model.save_model(str(output / f'{modality}.bin'))
            embedding_audit[modality] = report
        if not any(encoders.values()):
            raise ValueError('No training alerts were available for any modality')

        catalog = sorted(instances)
        ids = {node: i for i, node in enumerate(catalog)}
        manifest, coverage = [], Counter()
        for split in ('train', 'val', 'test'):
            for row, documents_by_node, edges in documents(split):
                nodes = sorted(documents_by_node)
                local = {node: i for i, node in enumerate(nodes)}
                features = np.zeros((len(nodes), 1, len(MODALITIES) * dim), dtype=np.float32)
                for j, node in enumerate(nodes):
                    for k, name in enumerate(MODALITIES):
                        tokens = documents_by_node[node][name]
                        vectors = [encoders[name][word] for word in tokens if word in encoders[name]]
                        if vectors:
                            features[j, 0, k * dim:(k + 1) * dim] = np.sum(vectors, axis=0)
                        coverage[split, name, 'alerts'] += len(tokens)
                        coverage[split, name, 'oov'] += len(tokens) - len(vectors)
                edge_index = torch.tensor([(local[a], local[b]) for a, b in edges],
                                          dtype=torch.long).reshape(-1, 2).T.contiguous()
                graph = Data(x=torch.from_numpy(features), edge_index=edge_index,
                             service_id=torch.tensor([ids[node] for node in nodes]),
                             candidate=torch.ones(len(nodes), dtype=torch.bool), num_nodes=len(nodes))
                torch.save(graph, output / row['file'])
                manifest.append(dict(row, target=ids.get(row['root'], -1)))
        if set(row['split'] for row in manifest) != {'train', 'val', 'test'}:
            raise ValueError('An incident split is empty after constructing Jaeger instance graphs')
    meta = dict(format=NATIVE_FORMAT, config=cfg, instance_catalog=catalog,
                instance_services=[instances[node][0] for node in catalog],
                embedding_dim=dim, source_window_manifest=source_windows,
                missing_instance_graphs=dict(skipped),
                sample_unit='matched_windows' if args.window_cache else 'fault_event', **provenance,
                alert_settings=dict(fasttext_epochs=epochs, fasttext_augment_min=augment_min,
                                    trace_contamination=contamination, trace_min_samples=min_trace_samples, seed=seed))
    dump(output / 'metadata.json', meta)
    dump(output / 'manifest.json', manifest)
    dump(output / 'alerts_audit.json', dict(runs=audit, fasttext=embedding_audit,
                                           skipped_no_instances=dict(skipped),
                                           coverage={':'.join(key): value for key, value in coverage.items()},
                                           metric_baselines=len(metric_stats), trace_forests=len(detector.forests),
                                           log_templates=len(drain.templates), rare_log_templates=len(rare)))
    print(json.dumps(dict(app=cfg['app'], windows=dict(Counter(r['split'] for r in manifest)),
                          mapped_roots=dict(Counter(r['split'] for r in manifest if r['target'] >= 0)),
                          fasttext=embedding_audit), indent=2), flush=True)
