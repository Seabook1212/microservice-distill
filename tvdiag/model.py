"""PyG adaptation of TVDiag's modality-specific GraphSAGE diagnosis model."""

import torch
import torch.nn.functional as F
from torch import nn
from torch_geometric.data import Data
from torch_geometric.nn import SAGEConv, global_max_pool
from torch_geometric.utils import subgraph, to_dense_batch


class ModalityEncoder(nn.Module):
    def __init__(self, input_size, embedding, hidden, output, layers, dropout, project_input):
        super().__init__()
        self.projection = (nn.Sequential(nn.Linear(input_size, embedding), nn.ReLU())
                           if project_input else nn.Identity())
        sizes = [embedding if project_input else input_size] + [hidden] * (layers - 1) + [output]
        self.sage = nn.ModuleList(SAGEConv(a, b, aggr='mean', bias=False)
                                  for a, b in zip(sizes, sizes[1:]))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, edges):
        x = self.projection(x.flatten(1))
        for layer in self.sage[:-1]:
            x = layer(self.dropout(x), edges).relu()
        return self.sage[-1](self.dropout(x), edges)


class TVDiag(nn.Module):
    def __init__(self, columns, steps, classes, embedding=128, hidden=64, graph_out=32,
                 layers=2, dropout=0.1, head_hidden=64, project_input=True):
        super().__init__()
        self.encoders = nn.ModuleDict({
            name: ModalityEncoder(steps * len(indices), embedding, hidden, graph_out, layers, dropout,
                                  project_input)
            for name, indices in columns.items()
        })
        for name, indices in columns.items():
            self.register_buffer(f'{name}_columns', torch.tensor(indices), persistent=False)
        width = graph_out * len(columns)
        self.locator = nn.Sequential(nn.Linear(width, head_hidden), nn.ReLU(), nn.Linear(head_hidden, 1))
        self.classifier = nn.Sequential(nn.Linear(width, head_hidden), nn.ReLU(), nn.Linear(head_hidden, classes))

    def forward(self, batch):
        nodes = {name: encoder(batch.x.index_select(-1, getattr(self, f'{name}_columns')), batch.edge_index)
                 for name, encoder in self.encoders.items()}
        pooled = {name: global_max_pool(x, batch.batch, size=batch.num_graphs) for name, x in nodes.items()}
        root_logits = self.locator(torch.cat(list(nodes.values()), dim=-1)).squeeze(-1)
        type_logits = self.classifier(torch.cat(list(pooled.values()), dim=-1))
        return root_logits, type_logits, pooled


def drop_non_root(graph, fraction):
    """Remove non-culprit nodes in a training view while preserving service IDs."""
    eligible = torch.where(~graph.root)[0]
    # Without a mapped culprit, its identity cannot be protected during augmentation.
    if not graph.root.any():
        return graph
    count = min(len(eligible), int(graph.num_nodes * fraction))
    if not count:
        return graph
    keep = torch.ones(graph.num_nodes, dtype=torch.bool)
    keep[eligible[torch.randperm(len(eligible))[:count]]] = False
    edges, _ = subgraph(keep, graph.edge_index, relabel_nodes=True)
    active = torch.bincount(edges[1], minlength=int(keep.sum())) > 0
    isolated = torch.where(~active)[0]
    edges = torch.cat((edges, isolated.repeat(2, 1)), dim=1)
    return Data(x=graph.x[keep], edge_index=edges, candidate=graph.candidate[keep],
                service_id=graph.service_id[keep], root=graph.root[keep], root_label=graph.root_label,
                type_label=graph.type_label, window_id=graph.window_id, num_nodes=int(keep.sum()))


def task_contrast(embeddings, labels, temperature):
    """Each positive pair competes against the anchor's different-label negatives."""
    embeddings = F.normalize(embeddings[labels >= 0], dim=-1)
    labels = labels[labels >= 0]
    similarity = embeddings @ embeddings.T / temperature
    equal = labels[:, None] == labels[None, :]
    diagonal = torch.eye(len(labels), dtype=torch.bool, device=labels.device)
    positive = equal & ~diagonal & (~equal).any(dim=1, keepdim=True)
    negatives = similarity.masked_fill(equal, torch.finfo(similarity.dtype).min)
    log_negative_sum = torch.logsumexp(negatives, dim=1, keepdim=True)
    pair_loss = F.softplus(log_negative_sum - similarity)
    return pair_loss.masked_fill(~positive, 0).sum() / positive.sum().clamp_min(1)


class DiagnosisLoss(nn.Module):
    def __init__(self, temperature=0.3, contrast_weight=0.1, dynamic_weight=True):
        super().__init__()
        self.temperature = temperature
        self.contrast_weight = contrast_weight
        self.log_variances = nn.Parameter(torch.zeros(4)) if dynamic_weight else None

    def forward(self, output, batch):
        root_logits, type_logits, pooled = output
        zero = type_logits.sum() * 0
        roots = batch.root_label >= 0
        types = batch.type_label >= 0
        loc, fti = zero, zero
        if roots.any():
            logits, _ = to_dense_batch(root_logits, batch.batch)
            candidates, _ = to_dense_batch(batch.candidate, batch.batch)
            root, _ = to_dense_batch(batch.root, batch.batch)
            loc = F.cross_entropy(logits[roots].masked_fill(~candidates[roots], -torch.inf),
                                  root[roots].long().argmax(dim=1))
        if types.any():
            fti = F.cross_entropy(type_logits[types], batch.type_label[types])

        task, cross = zero, zero
        if self.contrast_weight:
            for name, labels in [('metric', batch.root_label), ('trace', batch.root_label),
                                 ('log', batch.type_label)]:
                task = task + task_contrast(pooled[name], labels, self.temperature)
            metric = F.normalize(pooled['metric'], dim=-1)
            same_window = torch.arange(len(metric), device=metric.device)
            for name in ('trace', 'log'):
                other = F.normalize(pooled[name], dim=-1)
                cross = cross + F.cross_entropy(metric @ other.T / self.temperature, same_window)
        terms = torch.stack((loc, fti, self.contrast_weight * task, self.contrast_weight * cross))
        if self.log_variances is None:
            total = terms.sum()
        else:
            active = torch.stack((roots.any(), types.any(), task.detach() > 0, cross.detach() > 0))
            weighted = 0.5 * torch.exp(-self.log_variances) * terms + F.softplus(self.log_variances)
            total = (active * weighted).sum()
        return total, dict(rcl=loc.detach(), fti=fti.detach(), task_contrast=task.detach(),
                           cross_modal=cross.detach(), root_labels=roots.sum(), type_labels=types.sum())
