import torch
from torch.nn import functional as F
from teacher.model import loss_fn
from .model import pool_context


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


def localization_logits_loss(student, teacher, batch, valid, temperature):
    """Match the distribution of candidate ranks within labeled fault windows."""
    losses = []
    ptr = batch.ptr.tolist()
    labels = zip(batch.y.tolist(), batch.target.tolist(), strict=True)
    for lo, hi, (y, target) in zip(ptr[:-1], ptr[1:], labels, strict=True):
        if y != 1 or not 0 <= target < hi - lo:
            continue
        eligible = batch.candidate[lo:hi] & valid[lo:hi]
        candidates = torch.where(eligible)[0]
        if candidates.numel() < 2 or not eligible[target]:
            continue
        indices = lo + candidates
        student_log_probs = F.log_softmax(student[indices] / temperature, dim=0)
        teacher_log_probs = F.log_softmax(teacher[indices].detach() / temperature, dim=0)
        losses.append(F.kl_div(student_log_probs, teacher_log_probs, reduction='sum', log_target=True))
    if not losses:
        return student.sum() * 0, 0
    return torch.stack(losses).mean() * temperature ** 2, len(losses)


def objective(output, batch, weights, target=None, temperature=2.0):
    supervised, det, loc, nloc = loss_fn(output, batch, weights['lambda_loc'])
    zero = output['h_student'].sum() * 0
    representation, relation, logits, context = zero, zero, zero, zero
    nr = npairs = nlogits = ncontext = 0
    logits_weight = weights.get('lambda_logits', 0)
    context_weight = weights.get('lambda_context', 0)
    valid = getattr(batch, 'valid_node', torch.ones_like(batch.service_id, dtype=torch.bool))
    if weights['lambda_repr'] or weights['lambda_rel'] or logits_weight or context_weight:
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
        if logits_weight:
            logits, nlogits = localization_logits_loss(
                output['localization_logits'], target['localization_logits'], batch, valid, temperature
            )
        if context_weight:
            teacher_context = pool_context(teacher, batch.batch, valid, batch.num_graphs)
            student_context = output['graph_context']
            if student_context.shape != teacher_context.shape:
                raise ValueError('Context distillation requires matching pooled dimensions')
            distance = F.normalize(student_context, dim=-1) - F.normalize(teacher_context, dim=-1)
            context = distance.square().sum(dim=-1).mean()
            ncontext = batch.num_graphs
    total = (supervised + weights['lambda_repr'] * representation + weights['lambda_rel'] * relation
             + logits_weight * logits + context_weight * context)
    return total, dict(detection=det, localization=loc, representation=representation, relation=relation,
                       logits=logits, context=context), dict(
        detection=batch.num_graphs, localization=nloc, representation=nr, relation=npairs,
        logits=nlogits, context=ncontext)
