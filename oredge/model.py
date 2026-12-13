"""The released OrEdge Legendre model on service-level telemetry."""

import math

import torch
from torch import nn
from torch.nn import functional as F


def legendre_basis(steps, degree):
    time = torch.linspace(-1., 1., steps)
    rows = [torch.ones_like(time), time]
    for k in range(2, degree):
        rows.append(((2 * k - 1) * time * rows[-1] - (k - 1) * rows[-2]) / k)
    return torch.stack(rows)


class OrthogonalCore(nn.Module):
    """Time normalization, constrained mixing, low-pass filtering and reconstruction."""

    def __init__(self, steps, degree):
        super().__init__()
        self.register_buffer('basis', legendre_basis(steps, degree))
        self.register_buffer('keep', torch.arange(degree) < degree // 2)
        self.mixing = nn.Parameter(torch.empty(degree, degree))
        nn.init.xavier_uniform_(self.mixing)
        self.project = nn.Linear(degree, degree)

    def forward(self, series):
        mean = series.mean(dim=-2, keepdim=True)
        scale = series.std(dim=-2, keepdim=True) + 1e-5
        coefficients = ((series - mean) / scale).transpose(-1, -2) @ self.basis.T
        positive = F.softplus(self.mixing)
        mixing = positive / (positive.sum(dim=-1, keepdim=True) + 1e-8)
        low = (coefficients @ mixing.T) * self.keep
        reconstructed = self.project(low) @ self.basis
        return reconstructed.transpose(-1, -2) * scale + mean


class MetricLogAttention(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.query = nn.Linear(width, width, bias=False)
        self.key = nn.Linear(width, width, bias=False)
        self.value = nn.Linear(width, width, bias=False)
        self.output = nn.Linear(width, width)
        self.norm = nn.LayerNorm(width)

    def forward(self, tokens):
        query, key = F.elu(self.query(tokens)) + 1, F.elu(self.key(tokens)) + 1
        summary = key.transpose(-1, -2) @ self.value(tokens)
        normalizer = query @ key.sum(dim=-2).unsqueeze(-1) + 1e-6
        return self.norm(tokens + self.output((query @ summary) / normalizer))


class ModalityProjection(nn.Module):
    def __init__(self, channels, embedding, latent, steps):
        super().__init__()
        self.embed = nn.Linear(channels, embedding)
        self.encode = nn.Linear(embedding, latent)
        self.decode = nn.Sequential(nn.Linear(latent, embedding), nn.Linear(embedding, channels))
        angles = torch.arange(steps).unsqueeze(-1) * torch.exp(
            torch.arange(0, embedding, 2) * (-math.log(10000) / embedding))
        position = torch.empty(steps, embedding)
        position[:, 0::2] = angles.sin()
        position[:, 1::2] = angles[:, :embedding // 2].cos()
        self.register_buffer('position', position)

    def forward(self, values):
        return self.encode(self.embed(values) + self.position)


class OrEdge(nn.Module):
    """Consume KPI, log and trace tensors in service order, with no graph input."""

    def __init__(self, steps, kpi_dim, log_dim, trace_dim, degree=5, latent=10,
                 metric_embedding=8, log_embedding=32, trace_embedding=8,
                 classifier_hidden=128, lambda_orthogonal=.5, lambda_time=1.):
        super().__init__()
        dims = (kpi_dim, log_dim, trace_dim)
        if (not 2 <= degree <= steps or min(*dims, latent, classifier_hidden, metric_embedding,
                                            log_embedding, trace_embedding) < 1):
            raise ValueError('Check OrEdge projection widths and 2 <= degree <= window steps')
        if not (lambda_time > 0 and lambda_orthogonal >= 0):
            raise ValueError('Check OrEdge reconstruction weights')
        self.steps = steps
        self.lambda_orthogonal = lambda_orthogonal
        self.lambda_time = lambda_time
        self.metric = ModalityProjection(kpi_dim, metric_embedding, latent, steps)
        self.log = ModalityProjection(log_dim, log_embedding, latent, steps)
        self.trace = ModalityProjection(trace_dim, trace_embedding, latent, steps)
        self.core = OrthogonalCore(steps, degree)
        self.attention = MetricLogAttention(latent)
        self.classifier = nn.Sequential(nn.Linear(sum(dims), classifier_hidden), nn.LeakyReLU(),
                                        nn.Linear(classifier_hidden, 2))
        coefficients = self.core.basis.T * ((2 * torch.arange(degree) + 1) / steps)
        self.register_buffer('loss_projection', coefficients)

    def error_features(self, residual):
        # Project each channel's temporal residual independently.
        orthogonal = residual.transpose(-1, -2) @ self.loss_projection
        return (self.lambda_time * residual[..., -1, :].square()
                + self.lambda_orthogonal * orthogonal.square().mean(-1))

    def forward(self, kpi, logs, traces):
        # kpi and traces are [B,N,T,C]. logs is [B,N,L] and constant across T.
        logs = logs.unsqueeze(-2).expand(-1, -1, self.steps, -1)
        local_metric = self.core(self.metric(kpi)).mean(dim=-2)
        local_log = self.core(self.log(logs)).mean(dim=-2)
        metric, log = self.attention(torch.stack((local_metric, local_log), dim=-2)).unbind(dim=-2)
        errors = torch.cat((
            self.error_features(self.metric.decode(metric).unsqueeze(-2) - kpi),
            self.error_features(self.log.decode(log).unsqueeze(-2) - logs),
            self.error_features(self.trace.decode(self.core(self.trace(traces))) - traces),
        ), dim=-1)
        logits = self.classifier(errors)
        probability = logits.softmax(dim=-1)[..., 1].amax(dim=-1)
        return dict(probability=probability, service_logits=logits, errors=errors)


def loss_fn(output, labels, reconstruction_weight, abnormal_weight=96., unlabeled_weight=.01,
            anomaly_margin=1.):
    """Use masked service labels only for auxiliary supervision during training."""
    energy = output['errors'].mean(-1)
    normal, abnormal = labels == 0, labels == 1
    known = normal | abnormal
    reconstruction = torch.where(normal, energy, torch.where(
        abnormal, F.relu(energy - anomaly_margin), unlabeled_weight * energy)).mean()
    logits = output['service_logits']
    targets = torch.stack((normal, abnormal), dim=-1).to(logits.dtype)
    weights = logits.new_tensor([1., abnormal_weight])
    per_label = F.binary_cross_entropy_with_logits(logits, targets, reduction='none', weight=weights)
    classification = (per_label * known.unsqueeze(-1)).sum() / (2 * known.sum().clamp_min(1))
    total = reconstruction_weight * reconstruction + (1 - reconstruction_weight) * classification
    return total, reconstruction, classification
