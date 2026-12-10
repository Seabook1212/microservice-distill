"""Window-local graph encoders with the Teacher's flat PyG node order."""

import math

import torch
from torch import nn
from torch.nn import functional as F
from torch_geometric.utils import to_dense_batch


def dense_nodes(x, batch):
    nodes, valid = to_dense_batch(x, batch.batch, batch_size=batch.num_graphs)
    positions = torch.arange(x.size(0), device=x.device) - batch.ptr[batch.batch]
    return nodes, valid, positions


def directed_edges(batch):
    """Select actual directed edges and static priors, without synthetic reversals."""
    # TT static topology appends its indicator after the base direction column.
    forward = batch.edge_attr[:, 8] > 0
    return batch.edge_index[:, forward], batch.edge_attr[forward]


def shortest_hops(adjacency, max_hops):
    """Directed shortest distances, with a separate unreachable bucket."""
    width = adjacency.size(-1)
    unreachable = width + 1
    distances = torch.full_like(adjacency, unreachable, dtype=torch.long)
    distances.masked_fill_(adjacency, 1)
    distances.diagonal(dim1=-2, dim2=-1).zero_()
    for k in range(width):
        distances = torch.minimum(distances, distances[:, :, k, None] + distances[:, None, k, :])
    return torch.where(distances == unreachable, max_hops + 1, distances.clamp_max(max_hops))


class GDTBlock(nn.Module):
    def __init__(self, hidden, heads, dropout):
        super().__init__()
        self.heads = heads
        self.dropout = dropout
        self.norm = nn.LayerNorm(hidden)
        self.qkv = nn.Linear(hidden, 3 * hidden)
        self.output = nn.Linear(hidden, hidden)
        self.ffn = nn.Sequential(
            nn.LayerNorm(hidden), nn.Linear(hidden, 2 * hidden), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(2 * hidden, hidden),
        )

    def forward(self, x, bias):
        b, n, d = x.shape
        q, k, v = self.qkv(self.norm(x)).reshape(b, n, 3, self.heads, d // self.heads).permute(
            2, 0, 3, 1, 4
        ).unbind(0)
        values = F.scaled_dot_product_attention(
            q, k, v, attn_mask=bias, dropout_p=self.dropout if self.training else 0.0
        )
        x = x + F.dropout(self.output(values.transpose(1, 2).reshape(b, n, d)),
                          self.dropout, self.training)
        return x + F.dropout(self.ffn(x), self.dropout, self.training)


class GDT(nn.Module):
    def __init__(self, hidden, edge_dim, layers, heads, dropout, shortest_path=False, max_hops=8):
        super().__init__()
        if heads < 1 or hidden % heads or max_hops < 1:
            raise ValueError("GDT requires heads dividing hidden and positive max_hops")
        self.edge_bias = nn.Linear(edge_dim, heads)
        self.reverse_bias = nn.Linear(edge_dim, heads)
        self.hops = nn.Embedding(max_hops + 2, heads) if shortest_path else None
        self.max_hops = max_hops
        self.blocks = nn.ModuleList(GDTBlock(hidden, heads, dropout) for _ in range(layers))

    def biases(self, nodes, valid, positions, batch):
        b, n, _ = nodes.shape
        src, dst = batch.edge_index
        # A caller sends a message to a callee: the callee queries the caller.
        # Keep parallel messages (including real and synthetic reverse) by summing projected biases.
        index = (batch.batch[dst] * n + positions[dst]) * n + positions[src]
        attr = batch.edge_attr
        projected = torch.where(attr[:, 8:9] < 0, self.reverse_bias(attr), self.edge_bias(attr))
        bias = projected.new_zeros(b * n * n, projected.size(-1)).index_add(0, index, projected)
        bias = bias.reshape(b, n, n, -1)
        if self.hops is not None:
            src, dst = directed_edges(batch)[0]
            adjacency = torch.zeros((b, n, n), dtype=torch.bool, device=nodes.device)
            adjacency[batch.batch[dst], positions[dst], positions[src]] = True
            bias = bias + self.hops(shortest_hops(adjacency, self.max_hops))
        return bias.permute(0, 3, 1, 2).masked_fill(~valid[:, None, None, :], float("-inf"))

    def forward(self, x, batch):
        nodes, valid, positions = dense_nodes(x, batch)
        bias = self.biases(nodes, valid, positions, batch)
        for block in self.blocks:
            nodes = block(nodes, bias)
        return nodes[valid]


def complex_features(x):
    return torch.cat((x.real, x.imag), dim=-1)


def complex_relu(x):
    return x.masked_fill(x.real < 0, 0)


class DuneBlock(nn.Module):
    def __init__(self, width, edge_dim, step_size):
        super().__init__()
        self.edge_weight = nn.Linear(edge_dim, 2)
        self.mix_real = nn.Linear(width, width, bias=False)
        self.mix_imag = nn.Linear(width, width, bias=False)
        self.step_size = step_size

    def operator(self, nodes, index, edge_attr):
        b, n, _ = nodes.shape
        weights = self.edge_weight(edge_attr)
        values = torch.complex(weights[:, 0], weights[:, 1])
        adj = values.new_zeros(b * n * n).index_add(0, index, values).reshape(b, n, n)
        # Degree normalization uses support, so rescaling retains a skew-Hermitian generator.
        degree = values.real.new_zeros(b * n).index_add(
            0, index // n, torch.ones_like(values.real)
        ).index_add(0, (index // (n * n)) * n + index % n, torch.ones_like(values.real))
        scale = degree.reshape(b, n).clamp_min(1).rsqrt()
        adj = scale[..., :, None] * adj * scale[..., None, :]
        generator = ((adj - adj.mH) + 1j * (adj + adj.mH)) * (self.step_size / 4)
        return torch.linalg.matrix_exp(generator)

    def forward(self, nodes, index, edge_attr, connected):
        mix = torch.complex(self.mix_real.weight, self.mix_imag.weight).T
        updated = self.operator(nodes, index, edge_attr) @ (nodes @ mix)
        return torch.where(connected[..., None], complex_relu(updated), nodes)


class Dune(nn.Module):
    def __init__(self, hidden, edge_dim, layers, dropout, step_size=1.0):
        super().__init__()
        if hidden % 2 or step_size <= 0:
            raise ValueError("Dune requires an even hidden width and positive step_size")
        self.blocks = nn.ModuleList(DuneBlock(hidden // 2, edge_dim, step_size) for _ in range(layers))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, batch):
        nodes, valid, positions = dense_nodes(x, batch)
        b, n, _ = nodes.shape
        edges, attr = directed_edges(batch)
        src, dst = edges
        index = (batch.batch[dst] * n + positions[dst]) * n + positions[src]
        connected = torch.zeros((b, n), dtype=torch.bool, device=x.device)
        connected[batch.batch[src], positions[src]] = True
        connected[batch.batch[dst], positions[dst]] = True
        nodes = torch.complex(*nodes.chunk(2, dim=-1))
        for block in self.blocks:
            nodes = block(nodes, index, attr, connected)
            nodes = nodes * self.dropout(torch.ones_like(nodes.real))
        result = complex_features(nodes)[valid]
        return torch.where(connected[valid][:, None], result, x)


class DSNNBlock(nn.Module):
    def __init__(self, stalk, channels, edge_dim, dropout):
        super().__init__()
        width = stalk * channels
        self.maps = nn.Sequential(nn.Linear(2 * width + edge_dim, width), nn.Tanh(),
                                  nn.Linear(width, 2 * stalk), nn.Tanh())
        self.left = nn.Linear(stalk, stalk, bias=False)
        self.right = nn.Linear(channels, channels, bias=False)
        self.epsilon = nn.Parameter(torch.zeros(stalk, 1))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, edges, attr, phase):
        src, dst = edges
        width = x.size(1) * x.size(2)
        # Use both endpoint features, keeping caller and callee positions distinct.
        a, b = self.maps(torch.cat((x[src].real.reshape(-1, width),
                                    x[dst].real.reshape(-1, width), attr), dim=-1)).chunk(2, dim=-1)
        diagonal = (1 + torch.zeros_like(x.real[..., 0]).index_add(0, src, a.square())
                    .index_add(0, dst, b.square())).rsqrt()
        left = (a * diagonal[src])[..., None]
        right = (b * diagonal[dst])[..., None] * phase[:, None, None]
        mixed = self.left.weight.to(x.dtype) @ x @ self.right.weight.to(x.dtype).T
        mixed = mixed * self.dropout(torch.ones_like(mixed.real))
        # Apply (delta D^-1/2)^* (delta D^-1/2) without forming a dense Laplacian.
        difference = left * mixed[src] - right * mixed[dst]
        laplacian = torch.zeros_like(x).index_add(0, src, left * difference).index_add(
            0, dst, -right.conj() * difference
        )
        return (1 + self.epsilon.tanh()) * x - complex_relu(laplacian)


class DSNN(nn.Module):
    def __init__(self, hidden, edge_dim, layers, dropout, stalk=4, charge=0.25):
        super().__init__()
        if stalk < 1 or hidden % (2 * stalk) or not 0 < charge < 0.5:
            raise ValueError("DSNN requires 2*stalk dividing hidden and 0 < charge < 0.5")
        self.stalk = stalk
        self.charge = charge
        self.blocks = nn.ModuleList(
            DSNNBlock(stalk, hidden // (2 * stalk), edge_dim, dropout) for _ in range(layers)
        )

    def forward(self, x, batch):
        edges, attr = directed_edges(batch)
        if edges.size(1) == 0:
            return x
        src, dst = edges
        n = x.size(0)
        codes = (src * n + dst).sort().values
        reverse = dst * n + src
        reciprocal = codes[torch.searchsorted(codes, reverse).clamp_max(codes.size(0) - 1)] == reverse
        angle = (~reciprocal).to(x.dtype) * (2 * math.pi * self.charge)
        phase = torch.polar(torch.ones_like(angle), angle)
        features = torch.complex(*x.chunk(2, dim=-1)).reshape(n, self.stalk, -1)
        for block in self.blocks:
            features = block(features, edges, attr, phase)
        connected = torch.zeros(n, dtype=torch.bool, device=x.device)
        connected[edges.flatten()] = True
        result = complex_features(features.flatten(1))
        return torch.where(connected[:, None], result, x)
