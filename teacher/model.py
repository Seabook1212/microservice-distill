import torch
from torch import nn
from torch.nn import functional as F
from torch_geometric.nn import GATv2Conv, global_mean_pool, global_max_pool


class Teacher(nn.Module):
    def __init__(self, node_dim, edge_dim, hidden=64, layers=2, heads=4, dropout=.1,
                 context_localization=False):
        super().__init__()
        self.project=nn.Sequential(nn.Linear(node_dim,hidden),nn.ReLU())
        self.gru=nn.GRU(hidden,hidden,batch_first=True)
        self.gats=nn.ModuleList([GATv2Conv(hidden,hidden,heads=heads,concat=False,edge_dim=edge_dim,dropout=dropout,add_self_loops=False) for _ in range(layers)])
        self.norms=nn.ModuleList([nn.LayerNorm(hidden) for _ in range(layers)])
        self.dropout=dropout
        self.detection=nn.Sequential(nn.Linear(2*hidden,hidden),nn.ReLU(),nn.Linear(hidden,1))
        self.context_localization = context_localization
        localization_dim = 3 * hidden if context_localization else hidden
        self.localization=nn.Sequential(nn.Linear(localization_dim,hidden//2),nn.ReLU(),nn.Linear(hidden//2,1))

    def step(self, time_slice, hidden=None):
        """[N,F], [1,N,D] -> [N,D], [1,N,D]. Caller owns reset/history."""
        value,state=self.gru(self.project(time_slice).unsqueeze(1),hidden)
        return value[:,0],state

    def forward(self, batch):
        _,state=self.gru(self.project(batch.x))
        local=state[0];h=local
        for gat,norm in zip(self.gats,self.norms):
            h=norm(h+F.dropout(F.elu(gat(h,batch.edge_index,batch.edge_attr)),p=self.dropout,training=self.training))
        pooled=torch.cat([global_mean_pool(h,batch.batch),global_max_pool(h,batch.batch)],-1)
        localization_input = torch.cat([h, pooled[batch.batch]], dim=-1) if self.context_localization else h
        return dict(h_local=local,h_teacher=h,detection_logits=self.detection(pooled).flatten(),localization_logits=self.localization(localization_input).flatten(),node_to_window=batch.batch,service_id=batch.service_id,window_ids=batch.window_id,original_edge_index=batch.original_edge_index)


def loss_fn(output,batch,lambda_loc=1.):
    detection=F.binary_cross_entropy_with_logits(output['detection_logits'],batch.y)
    losses=[]
    for i in range(batch.num_graphs):
        target=int(batch.target[i]); lo=int(batch.ptr[i]);hi=int(batch.ptr[i+1])
        if batch.y[i]!=1 or target<0:continue
        candidates=torch.where(batch.candidate[lo:hi])[0]
        match=torch.where(candidates==target)[0]
        if not len(match):continue
        losses.append(F.cross_entropy(output['localization_logits'][lo+candidates].unsqueeze(0),match[:1]))
    localization=torch.stack(losses).mean() if losses else output['localization_logits'].sum()*0
    return detection+lambda_loc*localization, detection,localization,len(losses)
