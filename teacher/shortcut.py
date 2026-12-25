"""Masked service statistics from a single observed window."""

import torch

from .graph_encoders import dense_nodes


STATS_PER_KPI = 7
SHORTCUT_DIM = 16


def service_ranks(mean, observed, batch):
    """Centered midrank in [-1, 1]. Missing and unopposed services get zero."""
    values, valid, position = dense_nodes(mean.masked_fill(~observed, torch.nan), batch)
    # NaNs compare neither higher nor lower. Exclude padded nodes as well.
    present = valid[..., None] & values.isfinite()
    values = values.masked_fill(~present, torch.nan)
    left, right = values[:, :, None], values[:, None, :]
    difference = (left > right).sum(2) - (left < right).sum(2)
    peers = (present.sum(1, keepdim=True) - 1).clamp_min(1)
    return (difference.to(mean.dtype) / peers)[batch.batch, position]


def window_statistics(batch, width, available=None):
    """Use pre-clip KPI z-scores, ignoring unobserved samples channel by channel."""
    values, masks = batch.x.chunk(2, dim=-1)
    valid = masks[..., :width].bool()
    if available is not None:
        # NodeNormalizer zeros z-scores without training support, even if observed now.
        valid = valid & available[batch.service_id, None, :]
    x = values[..., :width].masked_fill(~valid, 0)
    count = valid.sum(1)
    observed = count > 0
    divisor = count.clamp_min(1)
    mean = x.sum(1) / divisor
    centered = (x - mean[:, None]).masked_fill(~valid, 0)
    std = (centered.square().sum(1) / divisor).sqrt()
    high = x.masked_fill(~valid, -torch.inf).amax(1).masked_fill(~observed, 0)
    low = x.masked_fill(~valid, torch.inf).amin(1).masked_fill(~observed, 0)
    steps = torch.arange(x.size(1), device=x.device)[None, :, None]
    last_index = (valid * steps).amax(1, keepdim=True)
    last = x.gather(1, last_index).squeeze(1)
    rank = service_ranks(mean, observed, batch)
    # Compress extreme magnitudes only on this branch. Ranks use the exact means.
    stats = torch.cat([mean, high, std, last, high - low], dim=-1)
    return torch.cat([stats.asinh(), rank, observed.to(x.dtype)], dim=-1)
