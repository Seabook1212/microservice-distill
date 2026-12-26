import math

import torch
from torch import nn
from torch_geometric.nn import global_mean_pool, global_max_pool


def validate_steps(steps, length):
    if (not isinstance(steps, (list, tuple)) or len(steps) < 2
            or any(type(t) is not int for t in steps) or steps[-1] != length
            or any(a >= b for a, b in zip((0, *steps), steps))):
        raise ValueError(f'Expected increasing 1-based temporal steps ending at slice {length}')


def pool_context(h, membership, valid, windows):
    nodes, groups = h[valid], membership[valid]
    return torch.cat([global_mean_pool(nodes, groups, size=windows),
                      global_max_pool(nodes, groups, size=windows)], dim=-1)


class Student(nn.Module):
    """Node sequences only. No graph, pair features, or Teacher dependency."""
    def __init__(self, node_dim, hidden=64, output_dim=64, context_localization=False,
                 input_clip=0., kpi_width=0):
        super().__init__()
        if not math.isfinite(input_clip) or input_clip < 0:
            raise ValueError('input_clip must be finite and nonnegative')
        if input_clip and (type(kpi_width) is not int or node_dim % 2 or not 0 < kpi_width <= node_dim // 2):
            raise ValueError('Expected kpi_width and paired feature/mask channels')
        self.input_clip = input_clip
        self.kpi_width = kpi_width
        self.project = nn.Sequential(nn.Linear(node_dim, hidden), nn.ReLU())
        self.gru = nn.GRU(hidden, hidden, batch_first=True)
        self.refine = nn.Sequential(nn.Linear(hidden, output_dim), nn.ReLU(),
                                    nn.Linear(output_dim, output_dim))
        self.detection = nn.Sequential(nn.Linear(2 * output_dim, output_dim), nn.ReLU(),
                                       nn.Linear(output_dim, 1))
        self.context_localization = context_localization
        localization_dim = 3 * output_dim if context_localization else output_dim
        self.localization = nn.Sequential(nn.Linear(localization_dim, max(1, output_dim // 2)),
                                          nn.ReLU(), nn.Linear(max(1, output_dim // 2), 1))

    def gru_input(self, x):
        # Leave the shared input intact for the Teacher's unclipped statistics.
        if not self.input_clip:
            return x
        k = self.kpi_width
        return torch.cat([x[..., :k].clamp(-self.input_clip, self.input_clip), x[..., k:]], dim=-1)

    def step(self, time_slice, hidden=None):
        value, state = self.gru(self.project(self.gru_input(time_slice)).unsqueeze(1), hidden)
        return value[:, 0], state

    def forward(self, x, node_to_window, valid_node=None, *, temporal_steps=()):
        if valid_node is None:
            valid_node = torch.ones(x.shape[0], dtype=torch.bool, device=x.device)
        if x.ndim != 3 or node_to_window.shape != (x.shape[0],) or valid_node.shape != (x.shape[0],):
            raise ValueError('Expected x=[nodes,time,features] and one window ID/mask per node')
        if not x.shape[0] or node_to_window.min() < 0:
            raise ValueError('Empty node input or negative window ID')
        windows = int(node_to_window.max()) + 1
        counts = torch.bincount(node_to_window[valid_node], minlength=windows)
        if (counts == 0).any():
            raise ValueError('Every window must contain at least one valid node')
        sequence, state = self.gru(self.project(self.gru_input(x)))  # Reset state for every fixed window.
        local = state[0]
        h = self.refine(local)  # Feature dimension only; never mixes services.
        pooled = pool_context(h, node_to_window, valid_node, windows)
        local_input = torch.cat([h, pooled[node_to_window]], dim=-1) if self.context_localization else h
        output = dict(h_local_student=local, h_student=h, graph_context=pooled,
                      detection_logits=self.detection(pooled).flatten(),
                      localization_logits=self.localization(local_input).flatten(), node_to_window=node_to_window)
        if temporal_steps:
            validate_steps(temporal_steps, x.size(1))
            early = self.refine(sequence[:, [step - 1 for step in temporal_steps[:-1]]])
            output['temporal_states'] = torch.cat((early, h[:, None]), dim=1)
        return output


class BatchAdapter(nn.Module):
    """Training/evaluation bridge to the existing Teacher metric implementation."""
    def __init__(self, student):
        super().__init__()
        self.student = student

    def forward(self, batch):
        return self.student(batch.x, batch.batch, getattr(batch, 'valid_node', None))
