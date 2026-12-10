"""Window encoders for the alternative Teacher backbones."""

import math

import torch
from torch import nn
from torch.nn import functional as F


def positions(x):
    length, width = x.shape[1:]
    time = torch.arange(length, device=x.device, dtype=torch.float32)
    frequencies = torch.exp(
        torch.arange(0, width, 2, device=x.device) * (-math.log(10000.0) / width)
    )
    angles = time[:, None] * frequencies
    return torch.stack((angles.sin(), angles.cos()), dim=-1).flatten(1)[:, :width].to(x)


class TemporalTransformer(nn.Module):
    def __init__(self, hidden, layers=2, heads=4, dropout=0.1):
        super().__init__()
        if layers < 1 or heads < 1 or hidden % heads:
            raise ValueError("Temporal Transformer requires positive layers and heads dividing hidden")
        block = nn.TransformerEncoderLayer(
            hidden, heads, dim_feedforward=2 * hidden, dropout=dropout,
            activation="gelu", batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            block, layers, norm=nn.LayerNorm(hidden), enable_nested_tensor=False
        )

    def forward(self, x, valid=None):
        x = x + positions(x)
        if valid is None:
            return self.encoder(x)[:, -1]
        # Padding is explicit. Missing telemetry within a real slice remains valid.
        x = x.masked_fill(~valid[..., None], 0)
        last = torch.where(valid, torch.arange(x.size(1), device=x.device), -1).amax(1)
        # Supply a dummy token for empty rows so attention always has a finite key.
        keys = valid | ((last < 0)[:, None] & (torch.arange(x.size(1), device=x.device) == 0))
        encoded = self.encoder(x, src_key_padding_mask=~keys)
        return encoded[torch.arange(x.size(0), device=x.device), last.clamp_min(0)].masked_fill(
            (last < 0)[:, None], 0
        )


class MambaSL(nn.Module):
    """Single selective SSM with convolutional embedding and adaptive readout."""

    def __init__(self, node_dim, hidden, dropout=0.1, state_size=16, expand=2,
                 input_kernel=5, conv_kernel=4, pool_heads=4, backend="torch",
                 timevariant_dt=True, timevariant_b=True, timevariant_c=True, use_d=False):
        super().__init__()
        if backend not in ("torch", "cuda"):
            raise ValueError("MambaSL backend must be torch or cuda")
        if min(state_size, expand, input_kernel, conv_kernel, pool_heads) < 1 or input_kernel % 2 == 0:
            raise ValueError("MambaSL dimensions must be positive and input_kernel must be odd")
        self.backend = backend
        inner = hidden * expand
        self.state_size = state_size
        self.dt_rank = math.ceil(hidden / 16)
        self.widths = (self.dt_rank if timevariant_dt else 0,
                       state_size if timevariant_b else 0, state_size if timevariant_c else 0)
        self.embedding = nn.Conv1d(node_dim, hidden, input_kernel, padding=input_kernel // 2,
                                   padding_mode="replicate", bias=False)
        self.dropout = nn.Dropout(dropout)
        self.input_gate = nn.Linear(hidden, 2 * inner, bias=False)
        self.conv = nn.Conv1d(inner, inner, conv_kernel, padding=conv_kernel - 1, groups=inner)
        self.select = nn.Linear(inner, sum(self.widths), bias=False) if any(self.widths) else None
        self.dt = nn.Linear(self.dt_rank, inner) if timevariant_dt else None
        initial_dt = torch.empty(inner).uniform_(math.log(0.001), math.log(0.1)).exp()
        dt_bias = initial_dt + torch.log(-torch.expm1(-initial_dt))
        if self.dt is None:
            self.dt_bias = nn.Parameter(dt_bias)
        else:
            with torch.no_grad():
                self.dt.bias.copy_(dt_bias)
        self.a_log = nn.Parameter(torch.arange(1, state_size + 1, dtype=torch.float32).log().repeat(inner, 1))
        self.b = None if timevariant_b else nn.Parameter(torch.randn(inner, state_size) * 0.1)
        self.c = None if timevariant_c else nn.Parameter(torch.randn(inner, state_size) * 0.1)
        self.skip = nn.Parameter(torch.ones(inner)) if use_d else None
        self.output = nn.Linear(inner, hidden, bias=False)
        self.norm = nn.LayerNorm(hidden)
        self.pool = nn.Linear(hidden, pool_heads)
        nn.init.zeros_(self.pool.weight)
        nn.init.ones_(self.pool.bias)

    def scan(self, u, z, a, delta, b, c, valid):
        if self.backend == "cuda":
            if u.device.type != "cuda":
                raise RuntimeError("MambaSL backend=cuda requires NVIDIA CUDA. Set backend=torch for the reference scan.")
            if valid is not None:
                raise ValueError("MambaSL backend=cuda expects fixed, unpadded windows. Use backend=torch with time_valid.")
            try:
                from mamba_ssm.ops.selective_scan_interface import selective_scan_fn
                b = b.transpose(1, 2).contiguous() if b.ndim == 3 else b.contiguous()
                c = c.transpose(1, 2).contiguous() if c.ndim == 3 else c.contiguous()
                return selective_scan_fn(
                    u.transpose(1, 2).contiguous(), delta.transpose(1, 2).contiguous(),
                    a, b, c, self.skip, z=z.transpose(1, 2).contiguous(),
                ).transpose(1, 2)
            except (ImportError, OSError, RuntimeError) as exc:
                raise RuntimeError(
                    "MambaSL CUDA selective_scan failed. Check mamba-ssm against the installed "
                    "PyTorch/CUDA build, or set backend=torch for the reference scan."
                ) from exc

        state = u.new_zeros(u.size(0), u.size(2), self.state_size)
        outputs = []
        for step in range(u.size(1)):
            dt = delta[:, step, :, None]
            bt = b[:, step, None, :] if b.ndim == 3 else b
            ct = c[:, step, None, :] if c.ndim == 3 else c
            updated = torch.exp(dt * a) * state + dt * bt * u[:, step, :, None]
            state = updated if valid is None else torch.where(valid[:, step, None, None], updated, state)
            y = (state * ct).sum(-1)
            if self.skip is not None:
                y = y + self.skip * u[:, step]
            outputs.append(y)
        return torch.stack(outputs, dim=1) * F.silu(z)

    def forward(self, x, valid=None):
        if valid is not None:
            x = x.masked_fill(~valid[..., None], 0)
            # Match replicate padding at each sequence's actual boundary.
            times = torch.arange(x.size(1), device=x.device).expand_as(valid)
            first = torch.where(valid, times, x.size(1) - 1).amin(1, keepdim=True)
            last = torch.where(valid, times, 0).amax(1, keepdim=True)
            indices = times.clamp(min=first.minimum(last), max=last)
            x = x.gather(1, indices[..., None].expand_as(x))
        x = self.embedding(x.transpose(1, 2)).transpose(1, 2)
        u, z = self.input_gate(self.dropout(x + positions(x))).chunk(2, dim=-1)
        if valid is not None:
            u = u.masked_fill(~valid[..., None], 0)
        u = F.silu(self.conv(u.transpose(1, 2))[..., :x.size(1)].transpose(1, 2))
        dt, b, c = self.select(u).split(self.widths, dim=-1) if self.select else (None, None, None)
        dt = self.dt(dt) if self.dt is not None else self.dt_bias.expand_as(u)
        y = self.scan(u, z, -self.a_log.exp(), F.softplus(dt),
                      b if self.b is None else self.b, c if self.c is None else self.c, valid)
        y = F.silu(self.norm(self.output(y)))
        scores = self.pool(y).amax(dim=-1)
        if valid is not None:
            scores = scores.masked_fill(~valid, torch.finfo(scores.dtype).min)
            y = y.masked_fill(~valid[..., None], 0)
        return (scores.softmax(dim=1)[..., None] * y).sum(dim=1)
