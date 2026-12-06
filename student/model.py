import torch
from torch import nn
from torch_geometric.nn import global_mean_pool, global_max_pool


class Student(nn.Module):
    """Node sequences only. No graph, pair features, or Teacher dependency."""
    def __init__(self, node_dim, hidden=64, output_dim=64):
        super().__init__()
        self.project = nn.Sequential(nn.Linear(node_dim, hidden), nn.ReLU())
        self.gru = nn.GRU(hidden, hidden, batch_first=True)
        self.refine = nn.Sequential(nn.Linear(hidden, output_dim), nn.ReLU(),
                                    nn.Linear(output_dim, output_dim))
        self.detection = nn.Sequential(nn.Linear(2 * output_dim, output_dim), nn.ReLU(),
                                       nn.Linear(output_dim, 1))
        self.localization = nn.Sequential(nn.Linear(output_dim, max(1, output_dim // 2)),
                                          nn.ReLU(), nn.Linear(max(1, output_dim // 2), 1))

    def step(self, time_slice, hidden=None):
        value, state = self.gru(self.project(time_slice).unsqueeze(1), hidden)
        return value[:, 0], state

    def forward(self, x, node_to_window, valid_node=None):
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
        _, state = self.gru(self.project(x))  # Reset state for every fixed window.
        local = state[0]
        h = self.refine(local)  # Feature dimension only; never mixes services.
        pooled = torch.cat([global_mean_pool(h[valid_node], node_to_window[valid_node], size=windows),
                            global_max_pool(h[valid_node], node_to_window[valid_node], size=windows)], -1)
        return dict(h_local_student=local, h_student=h,
                    detection_logits=self.detection(pooled).flatten(),
                    localization_logits=self.localization(h).flatten(), node_to_window=node_to_window)


class BatchAdapter(nn.Module):
    """Training/evaluation bridge to the existing Teacher metric implementation."""
    def __init__(self, student):
        super().__init__()
        self.student = student

    def forward(self, batch):
        return self.student(batch.x, batch.batch, getattr(batch, 'valid_node', None))
