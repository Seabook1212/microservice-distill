"""Eadro modality encoders, static graph pooling and joint classifier."""

import torch
from torch import nn
from torch.nn import functional as F
from torch_geometric.nn import GATv2Conv, global_add_pool
from torch_geometric.utils import softmax


class TemporalBranch(nn.Module):
    def __init__(self, channels, width, steps, kernel, attention='public'):
        super().__init__()
        self.left_pad = kernel - 1
        self.conv = nn.Conv1d(channels, width, kernel)
        self.norm = nn.BatchNorm1d(width)
        self.attention = attention
        if attention == 'public':
            self.score = nn.Parameter(torch.empty(steps, width))
            self.bias = nn.Parameter(torch.zeros(steps))
            nn.init.xavier_uniform_(self.score)
        elif attention == 'dot-product':
            self.qkv = nn.Linear(width, 3 * width)
        else:
            raise ValueError(f'Unknown Eadro temporal attention: {attention}')

    def forward(self, x):
        hidden = self.norm(self.conv(F.pad(x.transpose(1, 2), (self.left_pad, 0))))
        hidden = hidden.relu().transpose(1, 2)
        if self.attention == 'dot-product':
            q, k, v = self.qkv(hidden).chunk(3, dim=-1)
            return F.scaled_dot_product_attention(q, k, v).mean(1)
        weights = ((hidden * self.score).sum(-1) + self.bias).tanh()
        return (hidden * weights.unsqueeze(-1)).sum(1)


class Eadro(nn.Module):
    def __init__(self, services, steps, log_dim, edge_index, kernel=3, graph_hidden=128,
                 attention='public', metric_dim=7):
        super().__init__()
        self.services = services
        self.metrics_branch = TemporalBranch(metric_dim, 64, steps, kernel, attention)
        self.trace_branch = TemporalBranch(1, 64, steps, kernel, attention)
        self.log_branch = nn.Linear(log_dim, 16)
        self.fusion = nn.Sequential(nn.Linear(64 + 64 + 16, 128), nn.GLU())
        self.gat = GATv2Conv(64, graph_hidden, heads=4, add_self_loops=False,
                             negative_slope=.2, share_weights=False)
        self.pool_gate = nn.Linear(graph_hidden, 1)
        self.detect = nn.Sequential(nn.Linear(graph_hidden, 64), nn.ReLU(), nn.Linear(64, 2))
        self.locate = nn.Sequential(nn.Linear(graph_hidden, 64), nn.ReLU(), nn.Linear(64, services))
        self.register_buffer('edge_index', torch.as_tensor(edge_index, dtype=torch.long))

    def forward(self, metrics, traces, logs):
        batch_size = metrics.size(0)
        kpi = self.metrics_branch(metrics.flatten(0, 1))
        trace = self.trace_branch(traces.flatten(0, 1))
        log = self.log_branch(logs.flatten(0, 1))
        nodes = self.fusion(torch.cat((trace, log, kpi), dim=-1))
        offsets = torch.arange(batch_size, device=nodes.device) * self.services
        edges = (self.edge_index[:, None, :] + offsets[None, :, None]).flatten(1)
        nodes = self.gat(nodes, edges).reshape(nodes.size(0), 4, -1).amax(1)
        window = torch.arange(batch_size, device=nodes.device).repeat_interleave(self.services)
        weights = softmax(self.pool_gate(nodes), window, num_nodes=batch_size)
        pooled = global_add_pool(weights * nodes, window, size=batch_size)
        return self.detect(pooled), self.locate(pooled)


def joint_loss(detection, localization, labels, targets, alpha):
    detection_loss = F.cross_entropy(detection, labels)
    valid = (labels == 1) & (targets >= 0)
    localization_loss = (F.cross_entropy(localization[valid], targets[valid])
                         if valid.any() else localization.sum() * 0)
    return alpha * detection_loss + (1 - alpha) * localization_loss
