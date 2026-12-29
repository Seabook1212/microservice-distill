"""Optional Teacher training schedules and validation-only checkpoint selection."""
import math
from copy import deepcopy

import torch


def relative_epoch(history, tolerance):
    """Maximize gated MRR within an absolute F1 gap of the final validation maximum."""
    if not history or not 0 <= tolerance <= 1:
        raise ValueError('Expected validation history and an F1 tolerance in [0, 1]')
    reports = [entry['validation'] for entry in history]
    floor = max(r['f1'] for r in reports) - tolerance
    candidates = [i for i, r in enumerate(reports) if r['f1'] >= floor and r['gated_mrr'] is not None]
    if not candidates:
        return max(range(len(reports)), key=lambda i: reports[i]['f1'])
    return max(candidates, key=lambda i: (reports[i]['gated_mrr'], reports[i]['f1']))


def lr_factor(step, total, warmup):
    """Linear warmup to the peak, then cosine decay to 10% on the last update."""
    if step < warmup:
        return (step + 1) / warmup
    if total - warmup <= 1:
        return .1 if warmup else 1.
    progress = min(1., (step - warmup) / (total - warmup - 1))
    return .1 + .45 * (1 + math.cos(math.pi * progress))


class ModelEMA:
    """Track post-update parameters. Validation and checkpointing use this exact model."""
    def __init__(self, model, decay):
        if not 0 < decay < 1:
            raise ValueError('EMA decay must be in (0, 1)')
        self.model = deepcopy(model).requires_grad_(False).eval()
        self.decay = decay
        self.steps = 0

    @torch.no_grad()
    def update(self, model):
        self.steps += 1
        # A short startup average avoids giving the initial weights excess mass.
        weight = max(1. / self.steps, 1. - self.decay)
        for avg, current in zip(self.model.parameters(), model.parameters(), strict=True):
            avg.lerp_(current, weight)
        for avg, current in zip(self.model.buffers(), model.buffers(), strict=True):
            avg.copy_(current)
