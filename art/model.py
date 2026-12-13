"""Channel attention, temporal prediction and ART deviation scores."""

import torch
from torch import nn
from torch.nn import functional as F
from torch_geometric.nn import SAGEConv


class ART(nn.Module):
    def __init__(self, services, channels, heads=2, hidden=32, graph_hidden=64, dropout=.3):
        super().__init__()
        self.services = services
        self.channels = channels
        self.padding = (-services) % heads
        width = services + self.padding
        self.channels_encoder = nn.TransformerEncoderLayer(
            d_model=width, nhead=heads, dim_feedforward=2 * width, batch_first=True)
        self.temporal = nn.GRU(channels, hidden, bias=False, batch_first=True)
        self.graph = nn.ModuleList([SAGEConv(hidden, graph_hidden), SAGEConv(graph_hidden, hidden)])
        self.dropout = nn.Dropout(dropout)
        self.regressor = nn.Linear(hidden, channels)

    def forward(self, x, edges):
        # No target-time feature is available to the forecaster.
        steps = x.size(1) - 1
        history = x[:, :steps, :self.channels].reshape(-1, self.services, steps, self.channels)
        tokens = history.permute(0, 2, 3, 1).reshape(-1, self.channels, self.services)
        encoded = F.leaky_relu(self.channels_encoder(F.pad(tokens, (0, self.padding))))
        sequence = encoded[..., :self.services].reshape(-1, steps, self.channels, self.services)
        sequence = sequence.permute(0, 3, 1, 2).reshape(-1, steps, self.channels)
        _, state = self.temporal(sequence)
        nodes = F.leaky_relu(state[-1])
        for layer in self.graph:
            nodes = self.dropout(F.leaky_relu(layer(nodes, edges)))
        return F.leaky_relu(self.regressor(nodes))


def deviations(prediction, x):
    channels = prediction.size(-1)
    target, observed = x[:, -1, :].split(channels, dim=-1)
    return (prediction - target).square() * observed, observed


def diagnose(ild, top_services, *, weighted=True):
    strength = ild.sum(-1)
    top = strength.topk(min(top_services, ild.size(1)), dim=1).indices
    selected = ild.gather(1, top[..., None].expand(-1, -1, ild.size(-1)))
    if weighted:
        selected = selected * strength.gather(1, top).unsqueeze(-1)
    sld = selected.sum(1)
    similarity = F.cosine_similarity(ild, sld.unsqueeze(1), dim=-1)
    return sld, similarity
