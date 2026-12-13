"""STAR normal-state forecaster for batched service windows."""

import torch
from torch import nn
from torch.nn import functional as F

from art.model import diagnose as deviation_scores


class TemporalAdaptiveNormalization(nn.Module):
    """Use multi-scale context to adapt channel attention's normalization."""

    def __init__(self, width, kernels=(2, 4, 8), eps=1e-5):
        super().__init__()
        self.eps = eps
        self.filters = nn.ModuleList(
            nn.Conv1d(width, width, kernel, padding=kernel // 2) for kernel in kernels
        )
        self.context = nn.Sequential(
            nn.Linear(width * len(kernels), 4 * width),
            nn.LeakyReLU(),
            nn.Linear(4 * width, 4 * width),
        )
        self.mix = nn.Parameter(torch.ones(width))
        self.offset = nn.Parameter(torch.zeros(width))

    def normalize(self, tokens):
        # The artifact runs TAN on telemetry-channel tokens for each input slice.
        signal = tokens.transpose(1, 2)
        context = torch.cat([layer(signal).mean(dim=-1) for layer in self.filters], dim=-1)
        gain, shift, out_gain, out_shift = self.context(context[:, None, :]).chunk(4, dim=-1)
        spread, center = torch.std_mean(tokens, dim=1, correction=int(tokens.size(1) > 1), keepdim=True)
        spread = spread + self.eps
        standard = (tokens - center) / spread
        adapted = standard * gain + shift
        normalized = standard * self.mix + adapted * (1 - self.mix) + self.offset
        return normalized, (center, spread, gain, shift, out_gain, out_shift)

    def safe_divisor(self, value):
        return torch.where(value < 0, value.clamp(max=-self.eps), value.clamp(min=self.eps))

    def restore(self, tokens, stats):
        center, spread, gain, shift, out_gain, out_shift = stats
        unshifted = (tokens - self.offset) / self.safe_divisor(self.mix)
        restored = ((unshifted - shift) / self.safe_divisor(gain + self.eps)) * spread + center
        return restored * out_gain + out_shift


class SpatialAdaptiveNormalization(nn.Module):
    """Compute degree and feature statistics independently in each window."""

    def __init__(self, width, max_degree=100, eps=1e-5):
        super().__init__()
        self.embedding = nn.Embedding(max_degree, width)
        self.gain = nn.Parameter(torch.ones(width))
        self.bias = nn.Parameter(torch.zeros(width))
        self.eps = eps

    def forward(self, nodes, degrees):
        # nodes: [windows, services, features]; degrees: [windows, services]
        degree_features = self.embedding(degrees.clamp(max=self.embedding.num_embeddings - 1))
        correction = int(nodes.size(1) > 1)
        degree_bias, degree_gain = torch.std_mean(
            degree_features, dim=1, correction=correction, keepdim=True
        )
        spread, center = torch.std_mean(nodes, dim=1, correction=correction, keepdim=True)
        return (nodes - center) / (spread + self.eps) * (self.gain + degree_gain) + self.bias + degree_bias


class CallGraphEncoder(nn.Module):
    def __init__(self, hidden, graph_hidden, output, layers, dropout, max_degree):
        super().__init__()
        self.input_projection = nn.Linear(hidden, graph_hidden) if hidden != graph_hidden else nn.Identity()
        widths = [graph_hidden] * layers + [output]
        self.message_projections = nn.ModuleList(
            nn.Linear(source, target) for source, target in zip(widths[:-1], widths[1:])
        )
        self.dropout = nn.Dropout(dropout)
        self.normalization = SpatialAdaptiveNormalization(output, max_degree)
        self.skip_projection = nn.Linear(hidden, output) if hidden != output else nn.Identity()

    def forward(self, nodes, edge_index, services):
        incoming, destinations = edge_index
        h = self.input_projection(nodes)
        for index, project in enumerate(self.message_projections):
            # Match DGL GraphConv(norm='none'): sum incoming messages, with a learned bias.
            pooled = torch.zeros_like(h).index_add(0, destinations, h[incoming])
            update = project(pooled)
            if index and update.shape == h.shape:
                update = update + h
            h = update if index == len(self.message_projections) - 1 else self.dropout(F.leaky_relu(update))
        degrees = torch.bincount(destinations, minlength=nodes.size(0)).reshape(-1, services)
        h = self.normalization(h.reshape(-1, services, h.size(-1)), degrees).flatten(0, 1)
        return h + self.skip_projection(nodes)


class STAR(nn.Module):
    def __init__(self, services, channels, heads=2, transformer_layers=1, hidden=32,
                 gru_layers=1, graph_hidden=64, graph_output=32, graph_layers=2,
                 dropout=.3, max_degree=100):
        super().__init__()
        if min(services, channels, heads, transformer_layers, hidden, gru_layers,
               graph_hidden, graph_output, graph_layers, max_degree) < 1 or not 0 <= dropout < 1:
            raise ValueError('STAR dimensions and layer counts must be positive, with dropout in [0, 1)')
        self.services = services
        self.channels = channels
        self.padding = (-services) % heads
        width = services + self.padding
        self.temporal_normalization = TemporalAdaptiveNormalization(services)
        layer = nn.TransformerEncoderLayer(width, heads, dim_feedforward=4 * width, batch_first=True)
        self.channel_attention = nn.TransformerEncoder(layer, transformer_layers, enable_nested_tensor=False)
        self.temporal = nn.GRU(channels, hidden, gru_layers, bias=False, batch_first=True)
        self.graph = CallGraphEncoder(hidden, graph_hidden, graph_output, graph_layers, dropout, max_degree)
        self.regressor = nn.Linear(graph_output, channels)

    def forward(self, x, edge_index):
        # The final slice is available to scoring only.
        history = x[:, :-1, :self.channels]
        steps = history.size(1)
        tokens = history.reshape(-1, self.services, steps, self.channels)
        tokens = tokens.permute(0, 2, 3, 1).reshape(-1, self.channels, self.services)
        tokens, stats = self.temporal_normalization.normalize(tokens)
        attended = F.leaky_relu(self.channel_attention(F.pad(tokens, (0, self.padding))))
        restored = self.temporal_normalization.restore(attended[..., :self.services], stats)
        sequences = restored.reshape(-1, steps, self.channels, self.services)
        sequences = sequences.permute(0, 3, 1, 2).reshape(-1, steps, self.channels)
        _, state = self.temporal(sequences)
        spatial = self.graph(F.leaky_relu(state[-1]), edge_index, self.services)
        return F.leaky_relu(self.regressor(spatial))


def diagnose(deviation, top_services):
    # The published STAR artifact selects the top services by L1 and sums their vectors.
    return deviation_scores(deviation, top_services, weighted=False)
