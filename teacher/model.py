import math

import torch
from torch import nn
from torch.nn import functional as F
from torch_geometric.nn import GATv2Conv, Linear, global_mean_pool, global_max_pool

from .edge_gru import EdgeGRU
from .graph_encoders import DSNN, Dune, GDT
from .shortcut import SHORTCUT_DIM, STATS_PER_KPI, window_statistics
from .temporal import MambaSL, TemporalTransformer

TEMPORAL_ENCODERS = ('gru', 'mambasl', 'transformer')
GRAPH_ENCODERS = ('gatv2', 'gdt', 'dune', 'dsnn')
DUAL_GATE_MODES = ('independent', 'residual')
GATED_MODES = ('gated', 'complementary', *DUAL_GATE_MODES)
LOCALIZATION_MODES = ('graph', 'local', 'concat', *GATED_MODES)


def window_context(h, membership):
    return torch.cat([global_mean_pool(h, membership), global_max_pool(h, membership)], dim=-1)


def channel_gate(hidden):
    return nn.Sequential(nn.Linear(2 * hidden, hidden // 2), nn.ReLU(),
                         nn.Linear(hidden // 2, hidden), nn.Sigmoid())


class Teacher(nn.Module):
    def __init__(self, node_dim, edge_dim, hidden=64, layers=2, heads=4, dropout=.1,
                 context_localization=False, temporal_encoder='gru', graph_encoder='gatv2',
                 temporal_options=None, graph_options=None, edge_gru_hidden=0, localization_mode='graph',
                 input_clip=0., kpi_width=0, node_mlp=False, statistical_shortcut=False, kpi_available=None):
        super().__init__()
        if temporal_encoder not in TEMPORAL_ENCODERS or graph_encoder not in GRAPH_ENCODERS:
            raise ValueError(f'Unknown Teacher encoders: {temporal_encoder}, {graph_encoder}')
        if type(edge_gru_hidden) is not int or edge_gru_hidden < 0:
            raise ValueError('edge_gru_hidden must be a nonnegative integer')
        if edge_gru_hidden and graph_encoder != 'gatv2':
            raise ValueError('Edge GRU requires graph_encoder=gatv2')
        if not math.isfinite(input_clip) or input_clip < 0:
            raise ValueError('input_clip must be finite and nonnegative')
        if input_clip and temporal_encoder != 'gru':
            raise ValueError('Input clipping requires the GRU encoder')
        if (node_mlp or statistical_shortcut) and localization_mode != 'concat':
            raise ValueError('Node MLP and statistical shortcut require localization_mode=concat')
        if (input_clip or statistical_shortcut) and (
                type(kpi_width) is not int or node_dim % 2 or not 0 < kpi_width <= node_dim // 2):
            raise ValueError('Expected kpi_width and paired feature/mask channels')
        self.input_clip = input_clip
        self.kpi_width = kpi_width
        # Stored in model_config so restored Teachers use the training fold's coverage.
        available = None if kpi_available is None else torch.as_tensor(kpi_available, dtype=torch.bool)
        if available is not None and (available.ndim != 2 or available.shape[1] != kpi_width):
            raise ValueError('Expected kpi_available with shape [services, kpi_width]')
        self.register_buffer('kpi_available', available, persistent=False)
        self.temporal_encoder = temporal_encoder
        if localization_mode not in LOCALIZATION_MODES:
            raise ValueError(f'Unknown localization mode: {localization_mode}')
        self.localization_mode = localization_mode
        self.graph_encoder = graph_encoder
        temporal_options = temporal_options or {}
        graph_options = graph_options or {}
        if temporal_encoder != 'mambasl':
            self.project=nn.Sequential(nn.Linear(node_dim,hidden),nn.ReLU())
        if temporal_encoder == 'gru':
            if temporal_options:
                raise ValueError('GRU does not accept temporal_options')
            self.gru=nn.GRU(hidden,hidden,batch_first=True)
        elif temporal_encoder == 'transformer':
            self.temporal = TemporalTransformer(hidden, **{'dropout': dropout, **temporal_options})
        else:
            self.temporal = MambaSL(node_dim, hidden, **{'dropout': dropout, **temporal_options})
        if graph_encoder == 'gatv2':
            if graph_options:
                raise ValueError('GATv2 does not accept graph_options')
            self.gats=nn.ModuleList([GATv2Conv(hidden,hidden,heads=heads,concat=False,edge_dim=edge_dim,dropout=dropout,add_self_loops=False) for _ in range(layers)])
            self.norms=nn.ModuleList([nn.LayerNorm(hidden) for _ in range(layers)])
        elif graph_encoder == 'gdt':
            self.graph = GDT(hidden, edge_dim, layers, heads, dropout, **graph_options)
        else:
            encoder = Dune if graph_encoder == 'dune' else DSNN
            self.graph = encoder(hidden, edge_dim, layers, dropout, **graph_options)
        self.dropout=dropout
        self.detection=nn.Sequential(nn.Linear(2*hidden,hidden),nn.ReLU(),nn.Linear(hidden,1))
        self.context_localization = context_localization
        localization_dim = 3 * hidden if context_localization else hidden
        self.localization=nn.Sequential(nn.Linear(localization_dim,hidden//2),nn.ReLU(),nn.Linear(hidden//2,1))
        # Preserve baseline initialization and the subsequent dropout stream.
        with torch.random.fork_rng(devices=[]):
            if localization_mode in ('concat', 'complementary', *DUAL_GATE_MODES):
                self.localization[0] = nn.Linear(2 * localization_dim, hidden // 2)
            if localization_mode in GATED_MODES:
                self.local_gate = channel_gate(hidden)
            if localization_mode in DUAL_GATE_MODES:
                self.graph_gate = channel_gate(hidden)
        self.node_mlp = self.shortcut = None
        if node_mlp:
            with torch.random.fork_rng(devices=[]):
                self.node_mlp = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(),
                                              nn.Linear(hidden, hidden))
        if statistical_shortcut:
            with torch.random.fork_rng(devices=[]), torch.no_grad():
                self.shortcut = nn.Sequential(nn.Linear(STATS_PER_KPI * kpi_width, SHORTCUT_DIM),
                                              nn.ReLU())
                # Keep D0's node, mean and max columns identical at initialization.
                blocks = 3 if context_localization else 1
                old = self.localization[0]
                expanded = nn.Linear(blocks * (2 * hidden + SHORTCUT_DIM), old.out_features)
                expanded.weight.view(old.out_features, blocks, -1)[:, :, :2 * hidden].copy_(
                    old.weight.view(old.out_features, blocks, -1))
                expanded.bias.copy_(old.bias)
                self.localization[0] = expanded
        self.edge_gru = None
        if edge_gru_hidden:
            # Initialize the entire baseline first. Preserve its weights and the
            # CPU RNG stream used for dropout when comparing at the same seed.
            with torch.random.fork_rng(devices=[]), torch.no_grad():
                self.edge_gru = EdgeGRU(edge_gru_hidden)
                for gat in self.gats:
                    expanded = Linear(edge_dim + edge_gru_hidden, heads * hidden,
                                      bias=False, weight_initializer='glorot')
                    expanded.weight[:, :edge_dim].copy_(gat.lin_edge.weight)
                    gat.lin_edge = expanded
                    gat.edge_dim = edge_dim + edge_gru_hidden

    def gru_input(self, x):
        if not self.input_clip:
            return x
        k = self.kpi_width
        return torch.cat([x[..., :k].clamp(-self.input_clip, self.input_clip), x[..., k:]], dim=-1)

    def step(self, time_slice, hidden=None):
        """[N,F], [1,N,D] -> [N,D], [1,N,D]. Caller owns reset/history."""
        if self.temporal_encoder != 'gru':
            raise ValueError('Teacher.step is available for GRU only')
        value,state=self.gru(self.project(self.gru_input(time_slice)).unsqueeze(1),hidden)
        return value[:,0],state

    def forward(self, batch):
        if self.temporal_encoder == 'gru':
            _, state = self.gru(self.project(self.gru_input(batch.x)))
            local = state[0]
        else:
            valid = getattr(batch, 'time_valid', None)
            sequence = batch.x
            if self.temporal_encoder == 'transformer':
                if valid is not None:
                    sequence = sequence.masked_fill(~valid[..., None], 0)
                sequence = self.project(sequence)
            local = self.temporal(sequence, valid)
        h = local
        if self.graph_encoder == 'gatv2':
            edge_attr = batch.edge_attr
            if self.edge_gru is not None:
                edge_attr = torch.cat((edge_attr, self.edge_gru(batch)), dim=-1)
            for gat,norm in zip(self.gats,self.norms):
                h=norm(h+F.dropout(F.elu(gat(h,batch.edge_index,edge_attr)),p=self.dropout,training=self.training))
        else:
            h = self.graph(h, batch)
        pooled = window_context(h, batch.batch)
        features = h
        gates = {}
        if self.localization_mode == 'local':
            features = local
        elif self.localization_mode == 'concat':
            parts = [self.node_mlp(local) if self.node_mlp is not None else local, h]
            if self.shortcut is not None:
                parts.append(self.shortcut(window_statistics(batch, self.kpi_width, self.kpi_available)))
            features = torch.cat(parts, dim=-1)
        elif self.localization_mode in GATED_MODES:
            pair = torch.cat([local, h], dim=-1)
            local_gate = self.local_gate(pair)
            graph_gate = self.graph_gate(pair) if self.localization_mode in DUAL_GATE_MODES else 1 - local_gate
            # Diagnostics always report sigmoid values, before the F3 residual.
            gates = dict(local_gate=local_gate, graph_gate=graph_gate)
            if self.localization_mode == 'residual':
                local_gate, graph_gate = 1 + local_gate, 1 + graph_gate
            left, right = local_gate * local, graph_gate * h
            features = left + right if self.localization_mode == 'gated' else torch.cat([left, right], dim=-1)

        # In local mode even the ranking context must be independent of edges.
        localization_input = features
        if self.context_localization:
            context = pooled if self.localization_mode == 'graph' else window_context(features, batch.batch)
            localization_input = torch.cat([features, context[batch.batch]], dim=-1)
        output = dict(h_local=local, h_teacher=h, h_localization=features,
                      detection_logits=self.detection(pooled).flatten(),
                      localization_logits=self.localization(localization_input).flatten(),
                      node_to_window=batch.batch, service_id=batch.service_id,
                      window_ids=batch.window_id, original_edge_index=batch.original_edge_index)
        output.update(gates)
        return output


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
