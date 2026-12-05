from collections import Counter
import numpy as np
import torch
from torch_geometric.data import Batch
from teacher.data import make_graph, label_window, calls_from_trace, TTAdapter, SNAdapter
from teacher.model import Teacher, loss_fn

CFG=dict(slice_seconds=5,bidirectional=True)

def graph(calls=()):
    d,_=make_graph(0,60,{}, {},calls,3,CFG)
    d.y=torch.tensor([1.]);d.target=torch.tensor([1]);d.window_id='fixture';return d


def test_alignment_and_boundaries():
    assert TTAdapter.fault_service('dockercomposemanifests_ts-route-service_1')=='ts-route-service'
    assert SNAdapter.fault_service('socialnetwork-user-service-1')=='user-service'
    f=[dict(start=10,duration=120,target=1)]
    assert label_window(10,70,f,False)[:2]==(1,1)
    assert label_window(0,60,f,False)[0] is None
    assert label_window(130,190,f,False)[0] is None
    assert label_window(130,190,[],True)[:2]==(0,-1)
    d=graph([(0,0,1,2,None,None,'excluded'),(5,0,1,2,0,None,'included'),(60,1,2,2,None,None,'included'),(61,0,2,3,None,None,'future')])
    assert d.original_edge_index.tolist()==[[0,1],[1,2]]
    assert d.x[1,0,11]>0 and d.x[2,-1,11]>0
    assert d.edge_attr[:,7].sum()==0
    assert d.x[1,0,13]==0 and d.x[1,0,30]==1 # observed zero error


def test_trace_direction_completion_and_dedup():
    def span(id,p,service,start=0,duration=1):
        return dict(traceID='t',spanID=id,processID=service,references=[dict(refType='CHILD_OF',traceID='t',spanID=p)] if p else [],startTime=start,duration=duration,tags=[])
    trace=dict(processes={'a':{'serviceName':'a'},'b':{'serviceName':'b'}},spans=[span('root',None,'a'),span('client','root','a'),span('server','client','b',1000000,2000000)])
    calls=list(calls_from_trace(trace,{'a':0,'b':1},0,Counter()))
    assert len(calls)==1 and calls[0][:4]==(3.,0,1,2000.)


def test_batch_empty_graph_masks_losses_and_streaming():
    torch.manual_seed(1)
    a=graph();b=graph([(20,0,1,12,None,None,'e')]);b.y[:]=0;b.target[:]=-1
    batch=Batch.from_data_list([a,b]);assert torch.equal(batch.batch[batch.edge_index[0]],batch.batch[batch.edge_index[1]])
    assert batch.original_edge_index.tolist()==[[3],[4]]
    model=Teacher(34,9,hidden=8,heads=2,dropout=0)
    output=model(batch);loss,_,_,count=loss_fn(output,batch);assert count==1 and torch.isfinite(loss)
    loss.backward();assert model.gru.weight_ih_l0.grad is not None
    assert output['h_teacher'].shape==(6,8)
    single=model(Batch.from_data_list([a]))
    torch.testing.assert_close(single['h_teacher'],output['h_teacher'][:3])
    hidden=None
    for j in range(12): local,hidden=model.step(batch.x[:,j],hidden)
    torch.testing.assert_close(local,output['h_local'])
    batch.target[:]=-1
    assert loss_fn(model(batch),batch)[3]==0
    assert torch.isfinite(loss_fn(model(batch),batch)[0])


def test_masked_candidate():
    d=graph();d.candidate[1]=False
    b=Batch.from_data_list([d]);m=Teacher(34,9,hidden=8,heads=2)
    assert loss_fn(m(b),b)[3]==0


def test_evaluation_denominator_and_validation_threshold():
    from teacher.cli import metrics, threshold_from
    rows=[dict(y=1,target=0,probability=.9,ranking=[0,1]),dict(y=1,target=1,probability=.1,ranking=[1,0]),dict(y=0,target=-1,probability=.2,ranking=[0,1])]
    result=metrics(rows,.5)
    assert result['localization_denominator']==2
    assert result['top1']==1 and result['gated_top1']==.5
    assert result['mrr']==1 and result['gated_mrr']==.5
    assert threshold_from(rows) in [.1,.2,.9]
