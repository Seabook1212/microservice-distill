import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch_geometric.loader import DataLoader

from . import event_split
from .data import preprocess, WindowDataset, dump, protocol_config
from .edge_gru import EDGE_SEQUENCE_FEATURES
from .model import GRAPH_ENCODERS, LOCALIZATION_MODES, TEMPORAL_ENCODERS, Teacher, loss_fn
from .normalization import KPI_NORMALIZATIONS


def device_for(name):
    if name == 'cpu':
        return torch.device('cpu')
    if torch.cuda.is_available():
        return torch.device('cuda')
    if name == 'auto':
        return torch.device('cpu')
    if torch.version.cuda is None:
        raise RuntimeError('CUDA requested, but this PyTorch build has no NVIDIA CUDA support.')
    raise RuntimeError(
        f'CUDA requested, but PyTorch {torch.__version__} (CUDA {torch.version.cuda}) '
        'cannot access an NVIDIA GPU. Check nvidia-smi and GPU access in this session.'
    )


@torch.no_grad()
def predict(model,loader,device, *, record_gate=False):
    model.eval(); rows=[]; duration=0
    for batch in loader:
        batch=batch.to(device)
        if device.type=='cuda':torch.cuda.synchronize(device)
        start=time.perf_counter();o=model(batch)
        if device.type=='cuda':torch.cuda.synchronize(device)
        duration+=time.perf_counter()-start
        gates = {k: o[k].mean(-1).tolist() for k in ('local_gate', 'graph_gate') if record_gate and k in o}
        for i in range(batch.num_graphs):
            lo=int(batch.ptr[i]);hi=int(batch.ptr[i+1]);valid=torch.where(batch.candidate[lo:hi])[0]
            ordered=valid[torch.argsort(o['localization_logits'][lo+valid],descending=True,stable=True)]
            rows.append(dict(window_id=batch.window_id[i],y=int(batch.y[i]),target=int(batch.target[i]),probability=float(o['detection_logits'][i].sigmoid()),ranking=batch.service_id[lo+ordered].tolist()))
            if gates:
                ids = batch.service_id[lo:hi].tolist()
                for key, values in gates.items():
                    rows[-1][key] = dict(zip(ids, values[lo:hi]))
    return rows,duration


def threshold_from(rows):
    from sklearn.metrics import precision_recall_curve
    y=[r['y'] for r in rows];p=[r['probability'] for r in rows]
    if len(set(y))!=2:raise ValueError('Validation requires both classes for threshold selection')
    precision,recall,thresholds=precision_recall_curve(y,p)
    score=2*precision[:-1]*recall[:-1]/np.maximum(precision[:-1]+recall[:-1],1e-12)
    return float(thresholds[int(np.argmax(score))])


def threshold_at_fpr(rows, max_fpr):
    """Choose the lowest threshold respecting the negative-window budget, including ties."""
    negatives = sorted((r['probability'] for r in rows if r['y'] == 0), reverse=True)
    if not negatives or len(negatives) == len(rows):
        raise ValueError('Calibration requires both classes in validation')
    budget = int(max_fpr * len(negatives))
    # All ties at the first disallowed score must be rejected under the >= alert rule.
    return float(np.nextafter(negatives[budget], np.inf)) if budget < len(negatives) else 0.0


def calibrate(args, device):
    state = torch.load(args.checkpoint, map_location=device, weights_only=False)
    cfg = state.get('config', {})
    torch.set_num_threads(cfg.get('threads', 2))
    ds = WindowDataset(args.cache, 'val', cfg.get('static_topology', False))
    if ds.meta != state['metadata']:
        raise ValueError('Checkpoint/cache metadata mismatch')
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    checkpoint = out / 'best.pt'
    if checkpoint.exists():
        raise FileExistsError(checkpoint)
    model = Teacher(**state['model_config']).to(device)
    model.load_state_dict(state['model'])
    rows, _ = predict(model, DataLoader(ds, batch_size=cfg.get('batch_size', 16)), device)
    threshold = threshold_at_fpr(rows, args.max_validation_fpr)
    negatives = [r for r in rows if r['y'] == 0]
    false_positives = sum(r['probability'] >= threshold for r in negatives)
    report = dict(split='val', source_checkpoint=str(Path(args.checkpoint).resolve()),
                  original_threshold=state['threshold'], threshold=threshold,
                  max_validation_fpr=args.max_validation_fpr,
                  negatives=len(negatives), false_positives=false_positives,
                  validation_fpr=false_positives / len(negatives),
                  validation_fault_runs=sorted({r['run'] for r in ds.rows if r['y'] == 1}),
                  validation=metrics(rows, threshold))
    state.update(threshold=threshold, calibration=report)
    torch.save(state, checkpoint)
    dump(out / 'calibration.json', report)
    print(json.dumps(report, indent=2))


def metrics(rows,threshold):
    from sklearn.metrics import average_precision_score, precision_recall_fscore_support
    y=[r['y'] for r in rows];p=[r['probability'] for r in rows]
    precision,recall,f1,_=precision_recall_fscore_support(y,np.asarray(p)>=threshold,average='binary',zero_division=0)
    valid=[r for r in rows if r['y']==1 and r['target']>=0]
    ranks=[r['ranking'].index(r['target'])+1 for r in valid]
    def avg(v):return float(np.mean(v)) if len(v) else None
    result=dict(windows=len(rows),positive=sum(y),threshold=threshold,precision=float(precision),recall=float(recall),f1=float(f1),pr_auc_ap=float(average_precision_score(y,p)) if len(set(y))==2 else None,localization_denominator=len(valid),mrr=avg([1/r for r in ranks]),gated_mrr=avg([(r['probability']>=threshold)/rank for r,rank in zip(valid,ranks)]))
    for k in (1,3,5):
        result[f'top{k}']=avg([rank<=k for rank in ranks]);result[f'gated_top{k}']=avg([rank<=k and r['probability']>=threshold for r,rank in zip(valid,ranks)])
    return result


def checkpoint_score(report, min_f1=None):
    f1 = report['f1']
    mrr = report['gated_mrr']
    if min_f1 is not None and f1 >= min_f1 and mrr is not None:
        return (1, mrr, f1)
    return (0, f1, mrr if mrr is not None else -1.)


def train(args,cfg,device):
    torch.manual_seed(cfg.get('seed',42));np.random.seed(cfg.get('seed',42));random.seed(cfg.get('seed',42));torch.set_num_threads(cfg.get('threads',2))
    static_topology = cfg.get('static_topology', False)
    min_f1 = cfg.get('min_validation_f1')
    ds=WindowDataset(args.cache,'train',static_topology);val=WindowDataset(args.cache,'val',static_topology)
    if cfg['model'].get('edge_gru_hidden', 0) and ds.meta.get('edge_sequence_features') != EDGE_SEQUENCE_FEATURES:
        raise ValueError('Edge GRU requires a fresh Teacher cache. Preprocess with --edge-sequences.')
    out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    model_cfg=dict(node_dim=ds[0].x.shape[-1],edge_dim=ds[0].edge_attr.shape[-1],**cfg['model'])
    if model_cfg.get('input_clip') or model_cfg.get('statistical_shortcut'):
        if not ds.normalizer.kpi_width:
            raise ValueError('Input clipping and statistical shortcut require --kpi-normalization service-zscore')
        model_cfg['kpi_width'] = ds.normalizer.kpi_width
        if model_cfg.get('statistical_shortcut'):
            available = ds.normalizer.kpi_count > 0
            if not available.all():
                model_cfg['kpi_available'] = available.tolist()
    model=Teacher(**model_cfg).to(device);opt=torch.optim.AdamW(model.parameters(),lr=cfg.get('lr',.001))
    # Encoder initialization consumes different amounts of RNG across variants.
    shuffle_rng = torch.Generator().manual_seed(cfg.get('seed', 42))
    loader=DataLoader(ds,batch_size=cfg.get('batch_size',16),shuffle=True,generator=shuffle_rng)
    history=[];best=(-1., -1., -1.)
    if device.type == 'cuda':
        torch.cuda.synchronize(device)
    started = time.perf_counter()
    for epoch in range(args.epochs or cfg.get('epochs',20)):
        model.train(); losses=[]
        for batch in loader:
            batch=batch.to(device);opt.zero_grad();output=model(batch)
            loss,det,loc,count=loss_fn(output,batch,cfg.get('lambda_loc',1))
            if not torch.isfinite(loss):raise ValueError('Nonfinite loss')
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5);opt.step()
            losses.append([float(det.detach()),float(loc.detach()),count])
        predictions,elapsed=predict(model,DataLoader(val,batch_size=cfg.get('batch_size',16)),device)
        threshold=threshold_from(predictions);report=metrics(predictions,threshold)
        history.append(dict(epoch=epoch,detection_loss=float(np.mean([x[0] for x in losses])),localization_loss=float(np.mean([x[1] for x in losses])),localization_samples=sum(x[2] for x in losses),validation=report))
        score = checkpoint_score(report, min_f1)
        if score > best:
            best=score;torch.save(dict(model=model.state_dict(),model_config=model_cfg,threshold=threshold,metadata=ds.meta,epoch=epoch,config=cfg,validation=report),out/'best.pt')
        print(json.dumps(history[-1]),flush=True)
    if device.type == 'cuda':
        torch.cuda.synchronize(device)
    dump(out/'history.json',history)
    dump(out/'training.json', dict(
        training_seconds=time.perf_counter() - started, epochs=len(history),
        batch_size=loader.batch_size, device=str(device), seed=cfg.get('seed',42),
        train_windows=len(ds), validation_windows=len(val),
        kpi_normalization=ds.normalizer.mode,
        parameters=sum(p.numel() for p in model.parameters()), model_config=model_cfg,
    ))
    if min_f1 is not None and best[0] != 1:
        print('No epoch met the validation F1 floor with a defined gated MRR. Using the best validation F1 checkpoint.', file=sys.stderr)


def evaluate(args,device):
    started = time.perf_counter()
    state=torch.load(args.checkpoint,map_location=device,weights_only=False)
    cfg = state.get('config', {})
    torch.set_num_threads(cfg.get('threads', 2))
    static_topology = cfg.get('static_topology', False)
    ds=WindowDataset(args.cache,args.split,static_topology)
    if ds.meta!=state['metadata']:raise ValueError('Checkpoint/cache metadata mismatch')
    model=Teacher(**state['model_config']).to(device);model.load_state_dict(state['model'])
    rows,elapsed=predict(model,DataLoader(ds,batch_size=cfg.get('batch_size',16)),device,record_gate=True)
    report=metrics(rows,state['threshold'])
    events = set()
    detected_events = set()
    for prediction, window in zip(rows, ds.rows, strict=True):
        if prediction['y'] != 1:
            continue
        events.update(window['event_ids'])
        if prediction['probability'] >= state['threshold']:
            detected_events.update(window['event_ids'])
    report.update(
        independent_events=len(events), detected_events=len(detected_events),
        event_recall=len(detected_events) / len(events) if events else None,
        forward_seconds=elapsed,
        device=str(device), batch_size=cfg.get('batch_size', 16), seed=cfg.get('seed',42),
        parameters=sum(p.numel() for p in model.parameters()), model_config=state['model_config'],
        peak_cuda_bytes=torch.cuda.max_memory_allocated() if device.type=='cuda' else None,
        checkpoint_epoch=state['epoch'], smoke_limit_per_group=ds.meta['smoke_limit_per_group'],
        protocol=ds.meta['config'].get('protocol', 'run'),
        split_strategy=ds.meta['config'].get('split_strategy'),
        source_windows=ds.meta.get('source_windows'),
        split_audit=ds.meta.get('split_audit'),
        log_features=ds.meta['config'].get('log_features', 'levels'),
        kpi_normalization=ds.normalizer.mode,
        static_topology=static_topology, min_validation_f1=cfg.get('min_validation_f1'),
        selected_validation_f1=state.get('validation', {}).get('f1'),
        selected_validation_gated_mrr=state.get('validation', {}).get('gated_mrr'),
        context_localization=state['model_config'].get('context_localization', False),
        localization_mode=model.localization_mode,
        development_fold=ds.meta['config'].get('development_fold'),
        max_validation_fpr=state.get('calibration', {}).get('max_validation_fpr'),
    )
    negatives = [r for r in rows if r['y'] == 0]
    report['false_positives'] = sum(r['probability'] >= state['threshold'] for r in negatives)
    report['false_positive_rate'] = report['false_positives'] / len(negatives) if negatives else None
    for row in rows:
        row['ranking']=[ds.meta['services'][i] for i in row['ranking']]
        for key in ('local_gate', 'graph_gate'):
            if key in row:
                row[key] = {ds.meta['services'][i]: g for i, g in row[key].items()}
        row['alert']=row['probability']>=state['threshold'];row['top_k']=row['ranking'][:args.top_k] if row['alert'] else []
    out=Path(args.output);out.mkdir(parents=True,exist_ok=True);dump(out/'predictions.json',rows)
    report['test_seconds'] = time.perf_counter() - started
    dump(out/'evaluation.json',report);print(json.dumps(report,indent=2))


def main():
    p=argparse.ArgumentParser();p.add_argument('command',choices=['preprocess','train','evaluate','calibrate']);p.add_argument('--config');p.add_argument('--data-root');p.add_argument('--cache',required=True);p.add_argument('--output',default='artifacts/model');p.add_argument('--checkpoint');p.add_argument('--limit-per-group',type=int,default=0);p.add_argument('--epochs',type=int);p.add_argument('--device',default='auto',choices=['auto','cpu','cuda']);p.add_argument('--split',default='test',choices=['train','val','test']);p.add_argument('--top-k',type=int,default=5)
    p.add_argument('--protocol', choices=['run', 'eadro', 're2ob'], help='Window and split protocol for preprocessing')
    p.add_argument('--re2ob-fold', type=int, choices=(1, 2, 3), help='RE2-OB case rotation for preprocessing')
    p.add_argument('--re2ob-smoke-groups', type=int, help='Limit RE2-OB to this many service/fault groups')
    p.add_argument('--split-policy', choices=['upstream-random', 'fault-event'],
                   help='TT/SN Eadro windows with shuffled windows or whole fault events')
    p.add_argument('--event-ratio', choices=tuple(event_split.FOLDS),
                   help='Train/validation/test injection allocation (default 1:1:1)')
    p.add_argument('--event-fold', type=int,
                   help='Test fold, 1-3 for 1:1:1 or 1-5 for 7:1:2 (default 1)')
    p.add_argument('--log-features', choices=['levels', 'drain_hawkes'], help='Log features for preprocessing')
    p.add_argument('--kpi-normalization', choices=KPI_NORMALIZATIONS, help='KPI scaling for preprocessing')
    p.add_argument('--eadro-window-cache', help='Match the windows of an existing Eadro comparison cache')
    p.add_argument('--development-fold', type=int, help='Hold out the numbered development fault run for validation')
    p.add_argument('--max-validation-fpr', type=float, help='Maximum validation normal-window false-positive rate')
    p.add_argument('--static-topology', action='store_true', help='Add static TT dependency edges during training')
    p.add_argument('--min-validation-f1', type=float, help='Prefer gated MRR among checkpoints meeting this F1 floor')
    p.add_argument('--batch-size', type=int, help='Override the training batch size')
    p.add_argument('--context-localization', action='store_true', help='Use graph context in per-service localization')
    p.add_argument('--localization-mode', choices=LOCALIZATION_MODES,
                   help='Teacher ranking features for training (default graph)')
    p.add_argument('--temporal-encoder', choices=TEMPORAL_ENCODERS, help='Override the Teacher temporal encoder for training')
    p.add_argument('--graph-encoder', choices=GRAPH_ENCODERS, help='Override the Teacher graph encoder for training')
    p.add_argument('--edge-sequences', action='store_true', help='Preprocess per-slice trace features for Edge GRU')
    p.add_argument('--edge-gru-hidden', type=int, help='Training only: GATv2 edge GRU width (0 disables it)')
    p.add_argument('--input-clip', type=float, help='Symmetric bound on GRU input KPI z-scores (0 disables)')
    p.add_argument('--node-mlp', action=argparse.BooleanOptionalAction,
                   help='Refine the local state in concat localization')
    p.add_argument('--statistical-shortcut', action=argparse.BooleanOptionalAction,
                   help='Append masked KPI summaries and service ranks to concat localization')
    p.add_argument('--seed', type=int, help='Training seed only, independent of the cached split')
    args=p.parse_args()
    if args.command != 'train' and any(v is not None for v in
                                        (args.input_clip, args.node_mlp, args.statistical_shortcut)):
        p.error('Teacher input and localization switches are training options. Evaluation uses the checkpoint.')
    if args.localization_mode is not None and args.command != 'train':
        p.error('--localization-mode is a training option. Evaluation uses the checkpoint.')
    if args.event_fold is not None or args.event_ratio is not None:
        if args.command != 'preprocess' or args.split_policy != 'fault-event':
            p.error('--event-fold and --event-ratio require preprocess --split-policy fault-event')
        max_fold = event_split.FOLDS[args.event_ratio or event_split.EQUAL]
        if args.event_fold is not None and not 1 <= args.event_fold <= max_fold:
            p.error('Invalid --event-fold for this --event-ratio')
    if args.edge_sequences and args.command != 'preprocess':
        p.error('--edge-sequences is a preprocessing option')
    if (args.edge_gru_hidden is not None or args.seed is not None) and args.command != 'train':
        p.error('--edge-gru-hidden and --seed are training options')
    if args.epochs is not None and args.epochs < 1:
        p.error('--epochs must be positive')
    if args.command == 'calibrate':
        if not args.checkpoint or args.split != 'test':
            p.error('calibrate requires --checkpoint and always uses validation; omit --split')
        if args.max_validation_fpr is None or not 0 <= args.max_validation_fpr <= 1:
            p.error('calibrate requires --max-validation-fpr between 0 and 1')
    cfg=json.loads(Path(args.config).read_text()) if args.config else None
    if args.data_root:cfg['data_root']=args.data_root
    if args.re2ob_fold is not None:
        if args.command != 'preprocess' or not cfg or cfg['app'] != 'RE2OB':
            p.error('--re2ob-fold requires preprocessing an RE2-OB config')
        cfg['re2ob_fold'] = args.re2ob_fold
    if args.command == 'preprocess':
        if args.event_ratio is not None:
            cfg['event_ratio'] = args.event_ratio
        if args.event_fold is not None:
            cfg['event_fold'] = args.event_fold
        if args.edge_sequences:
            cfg['edge_sequences'] = True
        if args.re2ob_smoke_groups is not None:
            if cfg['app'] != 'RE2OB' or args.re2ob_smoke_groups < 0:
                p.error('--re2ob-smoke-groups is a nonnegative RE2-OB preprocessing option')
            cfg['re2ob_smoke_groups'] = args.re2ob_smoke_groups
        if args.development_fold is not None:
            cfg['development_fold'] = args.development_fold
        if args.log_features:
            cfg['log_features'] = args.log_features
        if args.kpi_normalization:
            cfg['kpi_normalization'] = args.kpi_normalization
        cfg = protocol_config(cfg, args.protocol or cfg.get('protocol', 'run'))
        preprocess(cfg,args.cache,args.limit_per_group,args.eadro_window_cache,args.split_policy)
        return
    try:
        device = device_for(args.device)
    except RuntimeError as exc:
        p.error(str(exc))
    print(f'Using {device} (PyTorch {torch.__version__})', file=sys.stderr, flush=True)
    if args.command == 'train':
        if args.seed is not None:
            cfg['seed'] = args.seed
        if args.edge_gru_hidden is not None:
            if args.edge_gru_hidden < 0:
                p.error('--edge-gru-hidden must be nonnegative')
            cfg['model']['edge_gru_hidden'] = args.edge_gru_hidden
        if args.temporal_encoder:
            cfg['model']['temporal_encoder'] = args.temporal_encoder
        if args.graph_encoder:
            cfg['model']['graph_encoder'] = args.graph_encoder
        if args.context_localization:
            cfg['model']['context_localization'] = True
        if args.localization_mode:
            cfg['model']['localization_mode'] = args.localization_mode
        for key in ('input_clip', 'node_mlp', 'statistical_shortcut'):
            if getattr(args, key) is not None:
                cfg['model'][key] = getattr(args, key)
        if args.static_topology:
            cfg['static_topology'] = True
        if args.min_validation_f1 is not None:
            if not 0 <= args.min_validation_f1 <= 1:
                p.error('--min-validation-f1 must be between 0 and 1')
            cfg['min_validation_f1'] = args.min_validation_f1
        if args.batch_size is not None:
            if args.batch_size < 1:
                p.error('--batch-size must be positive')
            cfg['batch_size'] = args.batch_size
        train(args,cfg,device)
    elif args.command == 'calibrate':
        calibrate(args,device)
    else:
        evaluate(args,device)

if __name__=='__main__':main()
