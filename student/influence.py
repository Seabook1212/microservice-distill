"""Training-only, window-local InfGraND adaptation for P and R distillation."""
import math

import torch
from torch.nn import functional as F
from torch_geometric.utils import to_dense_batch


MODES = ('off', 'topology', 'fault')
DEFAULT_STRENGTH = 2.0


def validate(mode, strength, weights):
    if mode not in MODES or not math.isfinite(strength) or strength < 0:
        raise ValueError('Expected influence off/topology/fault and a finite, nonnegative strength')
    if mode != 'off' and not (weights['lambda_repr'] or weights['lambda_rel']):
        raise ValueError('Influence weighting requires representation (P) or relation (R) distillation')


def structural_scores(local, adjacency):
    """InfGraND Eq. 4–5 approximation over reachable non-self pairs per window."""
    width = adjacency.size(-1)
    eye = torch.eye(width, dtype=torch.bool, device=local.device)
    links = (adjacency | eye).float()
    scale = links.sum(-1).rsqrt()
    propagation = scale.unsqueeze(-1) * links * scale.unsqueeze(-2)
    two = propagation.bmm(propagation)
    reachable = (two > 0) & ~eye
    similarity = F.normalize(local, dim=-1).bmm(F.normalize(two.bmm(local), dim=-1).transpose(1, 2))
    lo = similarity.masked_fill(~reachable, 1.).amin((1, 2), keepdim=True)
    hi = similarity.masked_fill(~reachable, -1.).amax((1, 2), keepdim=True)
    # Constant similarities give equal credit to each reachable source.
    credit = torch.where(hi - lo > 1e-6, (similarity - lo) / (hi - lo).clamp_min(1e-6), 1.)
    credit = credit.masked_fill(~reachable, 0.)
    # Rows are sources, columns are targets. Split each target's credit across sources.
    mass = credit.sum(1, keepdim=True)
    credit = torch.where(mass > 0, credit, reachable.float())
    global_score = (credit / credit.sum(1, keepdim=True).clamp_min(1e-8)).sum(-1)
    return global_score / global_score.amax(-1, keepdim=True).clamp_min(1e-8)


def edge_severity(batch, observed):
    """Join forward, non-static message attributes to observed arcs by graph and endpoints."""
    attr = batch.edge_attr
    if attr.size(1) not in (9, 10):
        raise ValueError('Fault influence needs the standard trace edge attributes')
    keep = attr[:, 8] > 0
    if attr.size(1) == 10:
        keep &= attr[:, 9] == 0
    src, dst = batch.edge_index
    keep &= (src >= 0) & (dst >= 0) & (src < batch.num_nodes) & (dst < batch.num_nodes)
    src, dst = src[keep], dst[keep]
    same = batch.batch[src] == batch.batch[dst]
    attrs = attr[keep][same]
    src, dst = src[same], dst[same]
    # Log durations give 1 - (1+p50_ms)/(1+p95_ms), a tail-spread proxy.
    tail = -torch.expm1((attrs[:, 2] - attrs[:, 3]).clamp_max(0))
    rates = attrs[:, 4:6].masked_fill(~attrs[:, 6:8].bool(), 0.).clamp(0., 1.)
    severity = torch.maximum(tail, rates.amax(-1))
    window = batch.batch[src]
    start = batch.ptr[window]
    width = observed.size(-1)
    index = (window * width + src - start) * width + dst - start
    dense = severity.new_zeros(observed.shape)
    dense.view(-1).scatter_reduce_(0, index, severity, reduce='amax')
    dense.masked_fill_(~observed, 0.)
    return torch.maximum(dense, dense.transpose(1, 2))


def unit_mean(scores, group, windows, strength):
    """Preserve the total contribution of each window, even in mixed batches."""
    raw = 1. + strength * scores
    total = raw.new_zeros(windows).index_add_(0, group, raw)
    count = raw.new_zeros(windows).index_add_(0, group, torch.ones_like(raw))
    return raw / (total / count.clamp_min(1))[group]


@torch.no_grad()
def influence_weights(batch, target, valid, edges, pairs, mode, strength):
    """Return weights aligned to valid nodes and canonical unordered pairs."""
    group = batch.batch
    windows = batch.num_graphs
    local, real = to_dense_batch(target['h_local'].detach(), group, batch_size=windows)
    pos = torch.arange(len(group), device=group.device) - batch.ptr[group]
    observed = torch.zeros((*real.shape, real.size(1)), device=group.device, dtype=torch.bool)
    src, dst = edges
    observed[group[src], pos[src], pos[dst]] = True
    adjacency = observed | observed.transpose(1, 2)
    topology = structural_scores(local, adjacency)[real]
    a, b = pairs
    if mode == 'fault':
        severity = edge_severity(batch, observed)
        incident = severity.amax(-1)[real]
        values, mask = batch.x.chunk(2, dim=-1)
        z = values.masked_fill(~mask.bool(), 0.).clamp(-6., 6.)
        rms = (z.square().sum((1, 2)) / mask.sum((1, 2)).clamp_min(1)).sqrt()
        deviation = rms / (1. + rms)
        gate = target['detection_logits'].detach().sigmoid()
        evidence = (deviation + incident) * .5
        priority = .5 * (1. + topology) * evidence
        pair = .5 * (priority[a] + priority[b])
        pair = .5 * (pair + severity[group[a], pos[a], pos[b]]) * gate[group[a]]
        node = priority * gate[group]
    else:
        node = topology
        pair = .5 * (node[a] + node[b])
    return (unit_mean(node[valid], group[valid], windows, strength),
            unit_mean(pair, group[a], windows, strength))
