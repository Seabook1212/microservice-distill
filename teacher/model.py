import math
from copy import deepcopy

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
                 input_clip=0., kpi_width=0, node_mlp=False, statistical_shortcut=False, kpi_available=None,
                 direction_aware=False, edge_conditioned=False, local_detection=False,
                 stats_detection=False, graph_correction=False):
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
        if (local_detection or graph_correction) and not node_mlp:
            raise ValueError('Local detection and graph correction require node_mlp')
        if stats_detection and not statistical_shortcut:
            raise ValueError('Statistics detection requires statistical_shortcut')
        if graph_correction and not context_localization:
            raise ValueError('Graph correction requires context_localization')
        self.local_detection = local_detection
        self.stats_detection = stats_detection
        self.graph_correction = graph_correction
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
        self.direction_aware = direction_aware
        self.edge_conditioned = edge_conditioned
        if edge_conditioned and graph_encoder != 'gatv2':
            raise ValueError('Edge-conditioned messages require GATv2')
        if direction_aware and (graph_encoder != 'gatv2' or edge_dim not in (9, 10)):
            raise ValueError('Direction-aware GATv2 requires service edges with a direction channel')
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

        self.edge_values = None
        if edge_conditioned:
            # Keep initialization and dropout RNG identical for the common layers.
            with torch.random.fork_rng(devices=[]):
                self.edge_values = nn.ModuleList()
                for _ in self.gats:
                    project = nn.Linear(edge_dim + edge_gru_hidden, hidden, bias=False)
                    nn.init.xavier_uniform_(project.weight, gain=.1)
                    self.edge_values.append(project)
        if direction_aware:
            self.reverse_edge_values = deepcopy(self.edge_values)
            # Independent parameters with identical initialization in the two directions.
            self.reverse_gats = deepcopy(self.gats)
            self.reverse_norms = deepcopy(self.norms)
            with torch.random.fork_rng(devices=[]), torch.no_grad():
                self.direction_fusion = nn.Linear(2 * hidden, hidden, bias=False)
                self.direction_fusion.weight.copy_(torch.eye(hidden).repeat(1, 2) * .5)

        # Preserve the baseline graph detector and RNG. New inputs start at zero weight.
        extra = (hidden if local_detection else 0) + (SHORTCUT_DIM if stats_detection else 0)
        if extra:
            with torch.random.fork_rng(devices=[]), torch.no_grad():
                old = self.detection[0]
                expanded = nn.Linear(old.in_features + 2 * extra, hidden)
                expanded.weight.zero_()
                expanded.weight[:, :old.in_features].copy_(old.weight)
                expanded.bias.copy_(old.bias)
                self.detection[0] = expanded
        if graph_correction:
            with torch.random.fork_rng(devices=[]):
                self.local_head = nn.Sequential(nn.Linear(3 * hidden, hidden // 2), nn.ReLU(),
                                                nn.Linear(hidden // 2, 1))
                # The concat head sees graph, local and optional KPI evidence.
                self.correction_gate = nn.Linear(self.localization[0].in_features // 3, 1)
                nn.init.zeros_(self.correction_gate.weight)
                nn.init.zeros_(self.correction_gate.bias)
                nn.init.zeros_(self.localization[-1].weight)
                nn.init.zeros_(self.localization[-1].bias)

    def _propagate(self, h, edges, attrs, gats, norms, edge_values):
        for layer, (gat, norm) in enumerate(zip(gats, norms)):
            if edge_values is None:
                messages = gat(h, edges, attrs)
            else:
                messages, (used_edges, alpha) = gat(h, edges, attrs, return_attention_weights=True)
                # concat=False averages the heads. Sharing W_e across heads gives
                # mean_h(alpha_h * W_e e) = mean_h(alpha_h) * W_e e.
                values = edge_values[layer](attrs) * alpha.mean(dim=1, keepdim=True)
                messages = messages.index_add(0, used_edges[1], values)
            h = norm(h + F.dropout(F.elu(messages), p=self.dropout, training=self.training))
        return h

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
            if self.direction_aware:
                # Channel 8 is direction even with TT static edges or extra Edge GRU features.
                # Caller -> callee carries upstream context. Reverse edges carry downstream context.
                forward = batch.edge_attr[:, 8] > 0
                reverse = batch.edge_attr[:, 8] < 0
                upstream = self._propagate(local, batch.edge_index[:, forward], edge_attr[forward],
                                           self.gats, self.norms, self.edge_values)
                downstream = self._propagate(local, batch.edge_index[:, reverse], edge_attr[reverse],
                                             self.reverse_gats, self.reverse_norms, self.reverse_edge_values)
                h = self.direction_fusion(torch.cat((upstream, downstream), dim=-1))
            else:
                h = self._propagate(local, batch.edge_index, edge_attr, self.gats, self.norms, self.edge_values)
        else:
            h = self.graph(h, batch)
        pooled = window_context(h, batch.batch)
        detection_parts = [pooled]
        features = h
        gates = {}
        if self.localization_mode == 'local':
            features = local
        elif self.localization_mode == 'concat':
            refined = self.node_mlp(local) if self.node_mlp is not None else local
            parts = [refined, h]
            if self.local_detection or self.graph_correction:
                local_pool = window_context(refined, batch.batch)
                if self.local_detection:
                    detection_parts.append(local_pool)
            if self.shortcut is not None:
                stats = self.shortcut(window_statistics(batch, self.kpi_width, self.kpi_available))
                parts.append(stats)
                if self.stats_detection:
                    detection_parts.append(window_context(stats, batch.batch))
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
        detection_input = torch.cat(detection_parts, dim=-1) if len(detection_parts) > 1 else pooled
        logits = self.localization(localization_input).flatten()
        if self.graph_correction:
            local_input = torch.cat((refined, local_pool[batch.batch]), dim=-1)
            local_logits = self.local_head(local_input).flatten()
            gate = self.correction_gate(features).sigmoid()
            gates.update(local_logits=local_logits, graph_gate=gate, correction_logits=logits)
            logits = local_logits + gate.flatten() * logits
        output = dict(h_local=local, h_teacher=h, h_localization=features,
                      detection_logits=self.detection(detection_input).flatten(),
                      localization_logits=logits,
                      node_to_window=batch.batch, service_id=batch.service_id,
                      window_ids=batch.window_id, original_edge_index=batch.original_edge_index)
        output.update(gates)
        return output


def hard_negative_loss(logits, batch, margin):
    """Mean hinge against the highest scoring eligible non-root in each mapped fault."""
    start, end = batch.ptr[:-1], batch.ptr[1:]
    target = batch.target.view(-1)
    root = start + target
    valid = (batch.y.view(-1) == 1) & (target >= 0) & (root < end)
    # The placeholder index for unmapped windows never contributes to the loss.
    root = torch.where(valid, root, 0)
    valid = valid & batch.candidate[root]
    other = batch.candidate & (torch.arange(logits.numel(), device=logits.device) != root[batch.batch])
    hardest = logits.new_full(target.shape, -torch.inf)
    hardest.scatter_reduce_(0, batch.batch, logits.masked_fill(~other, -torch.inf), reduce='amax')
    valid = valid & (hardest != -torch.inf)
    hinge = F.relu(margin + hardest - logits[root])
    count = valid.sum()
    return hinge.masked_fill(~valid, 0).sum() / count.clamp_min(1), count


def localization_loss(logits, batch):
    """Shared candidate mask and mapped-positive rule for both ranking heads."""
    losses=[]
    for i in range(batch.num_graphs):
        target=int(batch.target[i]); lo=int(batch.ptr[i]);hi=int(batch.ptr[i+1])
        if batch.y[i]!=1 or target<0:continue
        candidates=torch.where(batch.candidate[lo:hi])[0]
        match=torch.where(candidates==target)[0]
        if not len(match):continue
        losses.append(F.cross_entropy(logits[lo+candidates].unsqueeze(0),match[:1]))
    return (torch.stack(losses).mean() if losses else logits.sum() * 0), len(losses)


def loss_fn(output, batch, lambda_loc=1.):
    detection = F.binary_cross_entropy_with_logits(output['detection_logits'], batch.y)
    localization, count = localization_loss(output['localization_logits'], batch)
    return detection + lambda_loc * localization, detection, localization, count
