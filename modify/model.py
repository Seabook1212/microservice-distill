"""Trace diffusion and adaptive convolutional fusion for MODIFy."""

import torch
from torch import nn
from torch.nn import functional as F
from torch_geometric.nn import GATv2Conv, global_add_pool
from torch_geometric.utils import softmax


class TemporalEncoder(nn.Module):
    def __init__(self, channels, steps, width=64):
        super().__init__()
        self.projection = nn.Linear(channels, width)
        layer = nn.TransformerEncoderLayer(width, nhead=4, dim_feedforward=4 * width,
                                           batch_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers=2)
        self.readout = nn.Parameter(torch.empty(steps, width))
        self.bias = nn.Parameter(torch.zeros(steps))
        nn.init.xavier_uniform_(self.readout)

    def forward(self, values):
        encoded = self.encoder(self.projection(values))
        scores = ((encoded * self.readout).sum(-1) + self.bias).tanh()
        return (encoded * scores.unsqueeze(-1)).sum(dim=1)


class TraceDiffusion(nn.Module):
    def __init__(self, steps):
        super().__init__()
        beta = torch.linspace(1e-5, .01, steps)
        self.register_buffer('retention', (1 - beta).cumprod(0))
        self.denoiser = nn.Sequential(
            nn.Conv1d(2, 64, 3, padding=1), nn.ReLU(),
            nn.Conv1d(64, 128, 3, padding=1), nn.ReLU(),
            nn.Conv1d(128, 64, 3, padding=1), nn.ReLU(),
            nn.Conv1d(64, 2, 3, padding=1),
        )

    def forward(self, latency):
        # The public feature builder reserves a second trace channel filled with zeros.
        values = torch.cat((latency, torch.zeros_like(latency)), dim=-1)
        if self.training:
            timestep = torch.randint(self.retention.numel(), (values.size(0),),
                                     device=values.device)
            keep = self.retention[timestep, None, None]
            values = keep.sqrt() * values + (1 - keep).sqrt() * torch.randn_like(values)
        return self.denoiser(values.transpose(1, 2)).transpose(1, 2)


class AdaptiveFusion(nn.Module):
    """Multi-scale depthwise convolution, gated fusion, and channel recalibration."""

    def __init__(self, channels, width=128):
        super().__init__()
        inner = 2 * width // 3
        self.split = nn.Linear(channels, 2 * inner)
        self.scales = nn.ModuleList(
            nn.Conv2d(inner, inner, kernel, padding=kernel // 2, groups=inner)
            for kernel in (3, 5)
        )
        self.scale_logits = nn.Parameter(torch.zeros(len(self.scales)))
        self.channel_gate = nn.Sequential(nn.Linear(inner, inner // 4), nn.ReLU(),
                                          nn.Linear(inner // 4, inner), nn.Sigmoid())
        self.output = nn.Linear(inner, width)

    def forward(self, features):
        content, gate = self.split(features).chunk(2, dim=-1)
        # Each window has its own service grid. The public topology uses a width of one.
        grid = content.transpose(1, 2).unsqueeze(-1)
        weights = self.scale_logits.softmax(dim=0)
        mixed = sum(weight * conv(grid) for weight, conv in zip(weights, self.scales, strict=True))
        fused = F.gelu(mixed.squeeze(-1).transpose(1, 2)) * gate.sigmoid()
        return self.output(fused * self.channel_gate(fused.mean(dim=1)).unsqueeze(1))


class MODIFy(nn.Module):
    def __init__(self, services, steps, log_dim, edge_index, graph_hidden=128,
                 noise_steps=100, input_clip=None, metric_dim=7):
        super().__init__()
        self.services = services
        self.input_clip = input_clip
        self.trace_diffusion = TraceDiffusion(noise_steps)
        self.trace_encoder = TemporalEncoder(2, steps)
        self.metric_encoder = TemporalEncoder(metric_dim, steps)
        self.log_encoder = nn.Linear(log_dim, 16)
        self.fusion = AdaptiveFusion(64 + 64 + 16)
        self.graph = GATv2Conv(128, graph_hidden, heads=4, add_self_loops=False)
        self.pool_gate = nn.Linear(graph_hidden, 1)
        self.detect = nn.Sequential(nn.Linear(graph_hidden, 64), nn.ReLU(), nn.Linear(64, 2))
        self.locate = nn.Sequential(nn.Linear(graph_hidden, 64), nn.ReLU(), nn.Linear(64, services))
        self.register_buffer('edge_index', torch.as_tensor(edge_index, dtype=torch.long))

    def forward(self, metrics, traces, logs):
        if self.input_clip is not None:
            metrics = metrics.clamp(-self.input_clip, self.input_clip)
            traces = traces.clamp(-self.input_clip, self.input_clip)
        batch_size = metrics.size(0)
        trace = self.trace_encoder(self.trace_diffusion(traces.flatten(0, 1)))
        kpi = self.metric_encoder(metrics.flatten(0, 1))
        log = self.log_encoder(logs.flatten(0, 1))
        features = torch.cat((trace, log, kpi), dim=-1)
        nodes = self.fusion(features.reshape(batch_size, self.services, -1)).flatten(0, 1)
        window_ids = torch.arange(batch_size, device=nodes.device)
        offsets = window_ids * self.services
        edges = (self.edge_index[:, None, :] + offsets[None, :, None]).flatten(1)
        nodes = self.graph(nodes, edges).reshape(nodes.size(0), 4, -1).amax(dim=1)
        window = window_ids.repeat_interleave(self.services)
        weights = softmax(self.pool_gate(nodes), window, num_nodes=batch_size)
        pooled = global_add_pool(weights * nodes, window, size=batch_size)
        return self.detect(pooled), self.locate(pooled)
