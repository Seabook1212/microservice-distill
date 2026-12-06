import torch
from torch.nn import functional as F
from teacher.model import loss_fn


def check_alignment(batch, target):
    for key, expected in [('node_to_window', batch.batch), ('service_id', batch.service_id)]:
        if not torch.equal(target[key], expected):
            raise ValueError(f'Teacher/Student {key} mismatch')
    if target['window_ids'] != batch.window_id or target['h_teacher'].shape[0] != batch.x.shape[0]:
        raise ValueError('Teacher/Student window or node-count mismatch')


def relation_pairs(edges, membership, valid):
    """Canonical unordered observed pairs; reject invalid/cross-window endpoints."""
    if edges.ndim != 2 or edges.shape[0] != 2:
        raise ValueError('Expected original_edge_index=[2,E]')
    in_range = ((edges >= 0) & (edges < membership.numel())).all(0)
    edges = edges[:, in_range]
    a, b = edges
    keep = (a != b) & (membership[a] == membership[b]) & valid[a] & valid[b]
    return edges[:, keep].sort(dim=0).values.t().unique(dim=0).t()


def objective(output, batch, weights, target=None):
    supervised, det, loc, nloc = loss_fn(output, batch, weights['lambda_loc'])
    zero = output['h_student'].sum() * 0
    representation, relation = zero, zero
    nr = npairs = 0
    valid = getattr(batch, 'valid_node', torch.ones_like(batch.service_id, dtype=torch.bool))
    if weights['lambda_repr'] or weights['lambda_rel']:
        if target is None:
            raise ValueError('Enabled distillation requires Teacher targets')
        check_alignment(batch, target)
        teacher = target['h_teacher'].detach()
        student = output['h_student']
        if weights['lambda_repr']:
            if student.shape != teacher.shape:
                raise ValueError('Representation distillation requires matching dimensions')
            nr = int(valid.sum())
            if nr:
                representation = F.mse_loss(F.normalize(student[valid], dim=-1),
                                             F.normalize(teacher[valid], dim=-1))
        if weights['lambda_rel']:
            pairs = relation_pairs(batch.original_edge_index, batch.batch, valid)
            npairs = pairs.shape[1]
            if npairs:
                a, b = pairs
                relation = F.mse_loss(F.cosine_similarity(student[a], student[b]),
                                      F.cosine_similarity(teacher[a], teacher[b]))
    total = supervised + weights['lambda_repr'] * representation + weights['lambda_rel'] * relation
    return total, dict(detection=det, localization=loc, representation=representation, relation=relation), dict(
        detection=batch.num_graphs, localization=nloc, representation=nr, relation=npairs)
