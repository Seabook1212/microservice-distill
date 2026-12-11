"""Training statistics and feature normalization shared by Teacher and Student."""

import numpy as np
import torch


KPI_NORMALIZATIONS = ('global-log1p', 'service-zscore')


class ServiceKPIStats:
    def __init__(self, services, channels):
        shape = (services, channels)
        self.count = np.zeros(shape, dtype=np.int64)
        self.mean = np.zeros(shape, dtype=np.float64)
        self.m2 = np.zeros(shape, dtype=np.float64)

    def update(self, metrics, intervals):
        """Merge raw samples from the union of this run's training intervals."""
        if not intervals:
            return
        boundaries = np.asarray(intervals)
        for node, rows in metrics.items():
            offsets = np.searchsorted(rows[:, 0], boundaries, side='right')
            values = np.concatenate([rows[a:b, 1:] for a, b in offsets])
            valid = np.isfinite(values)
            count = valid.sum(axis=0)
            mean = np.where(valid, values, 0).sum(axis=0) / np.maximum(count, 1)
            m2 = np.square(np.where(valid, values - mean, 0)).sum(axis=0)

            before = self.count[node]
            total = before + count
            delta = mean - self.mean[node]
            fraction = count / np.maximum(total, 1)
            self.mean[node] += delta * fraction
            self.m2[node] += m2 + np.square(delta) * before * fraction
            self.count[node] = total

    def metadata(self):
        std = np.sqrt(self.m2 / np.maximum(self.count, 1))
        return dict(mean=self.mean.tolist(), std=std.tolist(), count=self.count.tolist())


class NodeNormalizer:
    def __init__(self, metadata, device=None):
        self.mode = metadata.get('config', {}).get('kpi_normalization', 'global-log1p')
        self.mean = torch.as_tensor(metadata['mean'], dtype=torch.float32, device=device)
        self.std = torch.as_tensor(metadata['std'], dtype=torch.float32, device=device)
        self.width = len(self.mean)
        self.kpi_width = 0
        if self.mode == 'service-zscore':
            stats = metadata['kpi_statistics']
            self.kpi_mean = torch.as_tensor(stats['mean'], dtype=torch.float64, device=device)
            self.kpi_std = torch.as_tensor(stats['std'], dtype=torch.float64, device=device)
            # Match Eadro's local fallback for training-constant channels.
            self.kpi_std = torch.where(self.kpi_std > 1e-6, self.kpi_std, 1.)
            self.kpi_count = torch.as_tensor(stats['count'], device=device)
            self.kpi_width = self.kpi_mean.size(1)

    def __call__(self, x, service_id):
        width, k = self.width, self.kpi_width
        values, mask = x[..., :width], x[..., width:]
        values[..., k:] = ((values[..., k:] - self.mean[k:]) / self.std[k:]).float() * mask[..., k:]
        if k:
            mean = self.kpi_mean[service_id, None]
            std = self.kpi_std[service_id, None]
            observed = (self.kpi_count[service_id, None] > 0) & mask[..., :k].bool()
            z = (values[..., :k] - mean) / std
            values[..., :k] = z.masked_fill(~observed, 0).to(x.dtype)
        return x
