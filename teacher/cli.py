import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch_geometric.loader import DataLoader

from .data import preprocess, WindowDataset, dump
from .model import Teacher, loss_fn


def device_for(name):
    if name=='auto': return torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    return torch.device(name)


@torch.no_grad()
def predict(model,loader,device):
    model.eval(); rows=[]; duration=0
    for batch in loader:
        batch=batch.to(device)
        if device.type=='cuda':torch.cuda.synchronize()
        start=time.perf_counter();o=model(batch)
        if device.type=='cuda':torch.cuda.synchronize()
        duration+=time.perf_counter()-start
        for i in range(batch.num_graphs):
            lo=int(batch.ptr[i]);hi=int(batch.ptr[i+1]);valid=torch.where(batch.candidate[lo:hi])[0]
            ordered=valid[torch.argsort(o['localization_logits'][lo+valid],descending=True,stable=True)]
            rows.append(dict(window_id=batch.window_id[i],y=int(batch.y[i]),target=int(batch.target[i]),probability=float(o['detection_logits'][i].sigmoid()),ranking=batch.service_id[lo+ordered].tolist()))
    return rows,duration


def threshold_from(rows):
    from sklearn.metrics import precision_recall_curve
    y=[r['y'] for r in rows];p=[r['probability'] for r in rows]
    if len(set(y))!=2:raise ValueError('Validation requires both classes for threshold selection')
    precision,recall,thresholds=precision_recall_curve(y,p)
    score=2*precision[:-1]*recall[:-1]/np.maximum(precision[:-1]+recall[:-1],1e-12)
    return float(thresholds[int(np.argmax(score))])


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


def train(args,cfg):
    torch.manual_seed(cfg.get('seed',42));np.random.seed(cfg.get('seed',42));random.seed(cfg.get('seed',42));torch.set_num_threads(cfg.get('threads',2))
    device=device_for(args.device);ds=WindowDataset(args.cache,'train');val=WindowDataset(args.cache,'val')
    out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    model_cfg=dict(node_dim=ds[0].x.shape[-1],edge_dim=ds[0].edge_attr.shape[-1],**cfg['model'])
    model=Teacher(**model_cfg).to(device);opt=torch.optim.AdamW(model.parameters(),lr=cfg.get('lr',.001))
    loader=DataLoader(ds,batch_size=cfg.get('batch_size',16),shuffle=True)
    history=[];best=-1.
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
        if report['f1']>best:
            best=report['f1'];torch.save(dict(model=model.state_dict(),model_config=model_cfg,threshold=threshold,metadata=ds.meta,epoch=epoch,config=cfg),out/'best.pt')
        print(json.dumps(history[-1]),flush=True)
    dump(out/'history.json',history)


def evaluate(args):
    torch.set_num_threads(2);device=device_for(args.device);state=torch.load(args.checkpoint,map_location=device,weights_only=False)
    ds=WindowDataset(args.cache,args.split)
    if ds.meta!=state['metadata']:raise ValueError('Checkpoint/cache metadata mismatch')
    model=Teacher(**state['model_config']).to(device);model.load_state_dict(state['model'])
    rows,elapsed=predict(model,DataLoader(ds,batch_size=16),device);report=metrics(rows,state['threshold'])
    report.update(independent_events=len({e for r in ds.rows for e in r['event_ids']}),forward_seconds=elapsed,peak_cuda_bytes=torch.cuda.max_memory_allocated() if device.type=='cuda' else None,checkpoint_epoch=state['epoch'],smoke_limit_per_group=ds.meta['smoke_limit_per_group'])
    for row in rows:
        row['ranking']=[ds.meta['services'][i] for i in row['ranking']]
        row['alert']=row['probability']>=state['threshold'];row['top_k']=row['ranking'][:args.top_k] if row['alert'] else []
    out=Path(args.output);out.mkdir(parents=True,exist_ok=True);dump(out/'evaluation.json',report);dump(out/'predictions.json',rows);print(json.dumps(report,indent=2))


def main():
    p=argparse.ArgumentParser();p.add_argument('command',choices=['preprocess','train','evaluate']);p.add_argument('--config');p.add_argument('--data-root');p.add_argument('--cache',required=True);p.add_argument('--output',default='artifacts/model');p.add_argument('--checkpoint');p.add_argument('--limit-per-group',type=int,default=0);p.add_argument('--epochs',type=int);p.add_argument('--device',default='auto',choices=['auto','cpu','cuda']);p.add_argument('--split',default='test',choices=['train','val','test']);p.add_argument('--top-k',type=int,default=5);args=p.parse_args()
    cfg=json.loads(Path(args.config).read_text()) if args.config else None
    if args.data_root:cfg['data_root']=args.data_root
    if args.command=='preprocess':preprocess(cfg,args.cache,args.limit_per_group)
    elif args.command=='train':train(args,cfg)
    else:evaluate(args)

if __name__=='__main__':main()
