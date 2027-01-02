import math

import torch
from torch.nn import functional as F
from torch_geometric.utils import to_dense_adj, to_dense_batch
from teacher.model import loss_fn
from .influence import DEFAULT_STRENGTH, influence_weights
from .model import pool_context


def check_alignment(batch, target):
    for key, expected in [('node_to_window', batch.batch), ('service_id', batch.service_id)]:
        if not torch.equal(target[key], expected):
            raise ValueError(f'Teacher/Student {key} mismatch')
    if target['window_ids'] != batch.window_id or target['h_teacher'].shape[0] != batch.x.shape[0]:
        raise ValueError('Teacher/Student window or node-count mismatch')


def observed_edges(edges, membership, valid):
    """Keep valid caller -> callee edges before any grouping or traversal."""
    if edges.ndim != 2 or edges.shape[0] != 2:
        raise ValueError('Expected original_edge_index=[2,E]')
    in_range = ((edges >= 0) & (edges < membership.numel())).all(0)
    edges = edges[:, in_range]
    a, b = edges
    keep = (a != b) & (membership[a] == membership[b]) & valid[a] & valid[b]
    return edges[:, keep]


def unordered_pairs(edges):
    return edges.sort(dim=0).values.t().unique(dim=0).t()


def relation_pairs(edges, membership, valid):
    """Canonical unordered observed pairs for the original cosine loss."""
    return unordered_pairs(observed_edges(edges, membership, valid))


def hop_masks(batch, valid, max_hops):
    """[B, Nmax, Nmax] per shortest directed distance, with callers on rows."""
    edges = observed_edges(batch.original_edge_index, batch.batch, valid)
    direct = to_dense_adj(edges, batch.batch, batch_size=batch.num_graphs).bool()
    if max_hops == 1:
        return (direct,)
    adjacency = direct.float()
    indirect = (adjacency.bmm(adjacency) > 0) & ~direct
    indirect.diagonal(dim1=-2, dim2=-1).zero_()
    return direct, indirect


def role_scores(local, final, batch, width, symmetric):
    """Compare a caller's pre-aggregation state with a callee's final state."""
    if local.shape != final.shape:
        raise ValueError('Directed distillation requires equal local and final widths within each model')
    states, _ = to_dense_batch(torch.cat((local, final), -1), batch.batch,
                               max_num_nodes=width, batch_size=batch.num_graphs)
    src, dst = states.chunk(2, dim=-1)
    scores = F.normalize(src, dim=-1).bmm(F.normalize(dst, dim=-1).transpose(1, 2))
    return (scores + scores.transpose(1, 2)) * .5 if symmetric else scores


def directed_loss(output, target, batch, valid, *, temperature=.25, max_hops=2, symmetric=False):
    """KL over reachable destinations plus a fixed zero reference per caller and hop."""
    if max_hops not in (1, 2) or not math.isfinite(temperature) or temperature <= 0:
        raise ValueError('Directed distillation needs max_hops 1 or 2 and a finite positive temperature')
    def distribution(scores, mask):
        # A singleton softmax would always be 1. Include a neutral reference
        # even for branching callers. Finite masking avoids 0 * (-inf - -inf).
        logits = (scores / temperature).masked_fill(~mask, torch.finfo(scores.dtype).min)
        return F.log_softmax(F.pad(logits, (0, 1), value=0.), dim=-1)

    masks = hop_masks(batch, valid, max_hops)
    width = masks[0].size(-1)
    with torch.no_grad():
        teacher = role_scores(target['h_local'], target['h_teacher'], batch, width, symmetric)
    student = role_scores(output['h_local_student'], output['h_student'], batch, width, symmetric)
    losses, counts = {}, {}
    total = student.sum() * 0
    for hop, mask in enumerate(masks, 1):
        active = mask.any(-1)
        kl = F.kl_div(distribution(student, mask), distribution(teacher, mask),
                      reduction='none', log_target=True).sum(-1)
        hop_sum = (kl * active).sum()
        key = f'directed_{hop}hop'
        counts[key] = int(active.sum())
        losses[key] = hop_sum / max(counts[key], 1)
        total = total + hop_sum
    counts['directed'] = sum(counts.values())
    losses['directed'] = total / max(counts['directed'], 1)
    return losses, counts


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


def temporal_loss(student, teacher, valid, mode):
    """[nodes, snapshots, width]. Normalize each state before taking differences."""
    if student.shape != teacher.shape or student.ndim != 3 or student.size(1) < 2:
        raise ValueError('Temporal distillation requires matching node, snapshot and feature dimensions')
    s = F.normalize(student[valid], dim=-1)
    t = F.normalize(teacher.detach()[valid], dim=-1)
    if mode == 'state':
        error = (s - t).square().mean(-1)
    elif mode == 'delta':
        error = (s.diff(dim=1) - t.diff(dim=1)).square().sum(-1)
    else:
        raise ValueError('Active temporal distillation requires state or delta')
    return error.sum() / max(error.numel(), 1), error.numel()


def objective(output, batch, weights, target=None, temperature=2.0, directed_options=None,
              influence='off', influence_strength=DEFAULT_STRENGTH, influence_stats=None,
              temporal_mode='off', context_projection=None):
    supervised, det, loc, nloc = loss_fn(output, batch, weights['lambda_loc'])
    zero = output['h_student'].sum() * 0
    representation, relation, logits, context = zero, zero, zero, zero
    nr = npairs = nlogits = ncontext = 0
    logits_weight = weights.get('lambda_logits', 0)
    context_weight = weights.get('lambda_context', 0)
    directed_weight = weights.get('lambda_directed', 0)
    temporal_weight = weights.get('lambda_temporal', 0)
    extra_losses, extra_counts = {}, {}
    valid = getattr(batch, 'valid_node', torch.ones_like(batch.service_id, dtype=torch.bool))
    if weights['lambda_repr'] or weights['lambda_rel'] or logits_weight or context_weight or directed_weight or temporal_weight:
        if target is None:
            raise ValueError('Enabled distillation requires Teacher targets')
        check_alignment(batch, target)
        teacher = target['h_teacher'].detach()
        student = output['h_student']
        weighted = influence != 'off' and influence_strength > 0
        if weighted or weights['lambda_rel']:
            edges = observed_edges(batch.original_edge_index, batch.batch, valid)
            pairs = unordered_pairs(edges)
        if weighted:
            node_w, pair_w = influence_weights(batch, target, valid, edges, pairs, influence, influence_strength)
            if influence_stats is not None:
                for name, values in [('representation', node_w), ('relation', pair_w)]:
                    influence_stats[name] = influence_stats.get(name, 0.) + (values - 1.).abs().sum()
        if weights['lambda_repr']:
            if student.shape != teacher.shape:
                raise ValueError('Representation distillation requires matching dimensions')
            nr = int(valid.sum())
            if nr:
                s, t = F.normalize(student[valid], dim=-1), F.normalize(teacher[valid], dim=-1)
                representation = ((s - t).square().mean(-1) * node_w).mean() if weighted else F.mse_loss(s, t)
        if weights['lambda_rel']:
            npairs = pairs.shape[1]
            if npairs:
                a, b = pairs
                s, t = F.cosine_similarity(student[a], student[b]), F.cosine_similarity(teacher[a], teacher[b])
                relation = ((s - t).square() * pair_w).mean() if weighted else F.mse_loss(s, t)
        if directed_weight:
            extra_losses, extra_counts = directed_loss(output, target, batch, valid, **(directed_options or {}))
        if temporal_weight:
            snapshots = torch.cat((batch.teacher_prefix, teacher[:, None]), dim=1)
            extra_losses['temporal'], extra_counts['temporal'] = temporal_loss(
                output['temporal_states'], snapshots, valid, temporal_mode)
        if logits_weight:
            logits, nlogits = localization_logits_loss(
                output['localization_logits'], target['localization_logits'], batch, valid, temperature
            )
        if context_weight:
            teacher_context = pool_context(teacher, batch.batch, valid, batch.num_graphs)
            # Only the context loss uses the adapter. Rank, relation and both
            # deployment heads always consume the Student's native features.
            student_context = (output['graph_context'] if context_projection is None else
                               pool_context(context_projection(student), batch.batch, valid, batch.num_graphs))
            if student_context.shape != teacher_context.shape:
                raise ValueError('Context distillation requires matching pooled dimensions')
            distance = F.normalize(student_context, dim=-1) - F.normalize(teacher_context, dim=-1)
            context = distance.square().sum(dim=-1).mean()
            ncontext = batch.num_graphs
    total = (supervised + weights['lambda_repr'] * representation + weights['lambda_rel'] * relation
             + logits_weight * logits + context_weight * context
             + directed_weight * extra_losses.get('directed', zero)
             + temporal_weight * extra_losses.get('temporal', zero))
    return total, dict(detection=det, localization=loc, representation=representation, relation=relation,
                       logits=logits, context=context, **extra_losses), dict(
        detection=batch.num_graphs, localization=nloc, representation=nr, relation=npairs,
        logits=nlogits, context=ncontext, **extra_counts)
