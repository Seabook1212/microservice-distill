"""Per-call-edge window sequences and masked temporal encoding for GATv2."""
import math
from collections import defaultdict

import numpy as np
import torch
from torch import nn

EDGE_SEQUENCE_FEATURES = ['log1p_count', 'log1p_mean_ms', 'log1p_p95_ms', 'error_rate',
                          'timeout_rate', 'call_observed', 'error_observed', 'timeout_observed',
                          'log1p_gap_seconds']
OBSERVED = EDGE_SEQUENCE_FEATURES.index("call_observed")


def edge_sequences(groups, start, step, steps):
    """One row per observed caller/callee pair, in original_edge_index order."""
    values = np.zeros((len(groups), steps, len(EDGE_SEQUENCE_FEATURES)), dtype=np.float32)
    for row, pair in enumerate(sorted(groups)):
        slices = defaultdict(list)
        for call in groups[pair]:
            slices[min(steps - 1, math.ceil((call[0] - start) / step) - 1)].append(call)
        previous = None
        for j, calls in sorted(slices.items()):
            latency = [c[3] for c in calls]
            errors = [c[4] for c in calls if c[4] is not None]
            timeouts = [c[5] for c in calls if c[5] is not None]
            gap = 0 if previous is None else (j - previous) * step
            values[row, j] = (
                math.log1p(len(calls)), math.log1p(np.mean(latency)),
                math.log1p(np.quantile(latency, .95) if len(calls) > 1 else latency[0]),
                np.mean(errors) if errors else 0, np.mean(timeouts) if timeouts else 0,
                1, bool(errors), bool(timeouts), math.log1p(gap),
            )
            previous = j
    return torch.from_numpy(values)


class EdgeGRU(nn.Module):
    """Encode each observed direction once and reuse it for reverse messages."""

    def __init__(self, hidden):
        super().__init__()
        self.project = nn.Sequential(nn.Linear(len(EDGE_SEQUENCE_FEATURES), hidden), nn.ReLU())
        self.gru = nn.GRU(hidden, hidden, batch_first=True)

    def encode(self, sequence):
        # Compact observed slices in chronological order. Reading at the last
        # observation skips missing steps without a Python loop over the GRU.
        observed = sequence[..., OBSERVED].long()
        order = observed.argsort(dim=1, descending=True, stable=True)
        compact = sequence.gather(1, order.unsqueeze(-1).expand_as(sequence))
        outputs, _ = self.gru(self.project(compact))
        lengths = observed.sum(dim=1)
        rows = torch.arange(len(sequence), device=sequence.device)
        return outputs[rows, lengths - 1]

    def forward(self, batch):
        sequence = getattr(batch, 'edge_sequence', None)
        if sequence is None:
            raise ValueError('Missing edge_sequence. Preprocess with --edge-sequences.')
        if sequence.shape != (batch.original_edge_index.size(1), batch.x.size(1), len(EDGE_SEQUENCE_FEATURES)):
            raise ValueError('Edge sequence shape does not match observed edges and node time slices')
        if not len(sequence):
            return sequence.new_zeros((batch.edge_index.size(1), self.gru.hidden_size))
        states = self.encode(sequence)
        # PyG offsets node indices, but sequence IDs are local to each window.
        counts = batch.edge_sequence_count
        offsets = counts.cumsum(0) - counts
        windows = batch.batch[batch.edge_index[0]]
        local = batch.edge_sequence_id
        rows = (local + offsets[windows]).masked_fill(local < 0, len(states))
        # Static TT links have no observations and use an exact zero vector.
        return torch.cat((states, states.new_zeros((1, states.size(1)))))[rows]
