"""Feature coupling by a velocity field.

The trusted feature f_h conditions a rectified-flow velocity field v that learns to
reconstruct the missed feature f_l from Gaussian noise. One velocity field (feature
width C) is shared by all decoder stages.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class SinusoidalTimeEmbedding(nn.Module):
    """Sinusoidal embedding of the flow time t in [0, 1]."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freqs = torch.exp(
            -math.log(10000) * torch.arange(half, device=t.device, dtype=torch.float32) / max(half - 1, 1)
        )
        args = t.float().reshape(-1, 1) * freqs.unsqueeze(0)
        return torch.cat([args.sin(), args.cos()], dim=-1)


class VelocityField(nn.Module):
    """Conditional velocity field v_theta_v(z_t, t, f_h).

    The embedded time t is projected to a per-channel bias that is added to z_t. The
    result is concatenated with the condition f_h and passed through two 3x3x3
    conv-IN-GELU layers and a 1x1x1 output convolution. The convolutional receptive
    field lets trusted features inform spatially neighbouring ambiguous voxels.
    """

    def __init__(self, dim: int = 16, time_dim: int = 16, hidden_mult: int = 2) -> None:
        super().__init__()
        hidden = dim * hidden_mult
        self.time_emb = SinusoidalTimeEmbedding(time_dim)
        self.time_proj = nn.Linear(time_dim, dim)
        self.net = nn.Sequential(
            nn.Conv3d(2 * dim, hidden, kernel_size=3, padding=1, bias=False),
            nn.InstanceNorm3d(hidden),
            nn.GELU(),
            nn.Conv3d(hidden, hidden, kernel_size=3, padding=1, bias=False),
            nn.InstanceNorm3d(hidden),
            nn.GELU(),
            nn.Conv3d(hidden, dim, kernel_size=1),
        )

    def forward(self, z_t: torch.Tensor, t: torch.Tensor, f_h: torch.Tensor) -> torch.Tensor:
        t_bias = self.time_proj(self.time_emb(t)).view(-1, z_t.shape[1], 1, 1, 1)
        return self.net(torch.cat([z_t + t_bias, f_h], dim=1))


def flow_matching_loss(velocity_field: VelocityField, f_l: torch.Tensor, f_h: torch.Tensor) -> torch.Tensor:
    """Flow-matching loss L^fm_i for one decoder stage.

    With z_0 ~ N(0, I), t ~ U(0, 1) and z_t = (1 - t) z_0 + t f_l:
        L^fm_i = || v(z_t, t, f_h) - (f_l - z_0) ||^2   (mean over elements).
    The loss contains no direct term ||f_h - f_l||, so f_h and f_l are coupled
    through the conditional prediction rather than pulled together.
    """
    b = f_l.shape[0]
    t = torch.rand(b, device=f_l.device)
    tv = t.view(b, 1, 1, 1, 1)
    z0 = torch.randn_like(f_l)
    z_t = (1.0 - tv) * z0 + tv * f_l
    return F.mse_loss(velocity_field(z_t, t, f_h), f_l - z0)


@torch.no_grad()
def euler_generate(velocity_field: VelocityField, f_h: torch.Tensor, like: torch.Tensor,
                   steps: int) -> torch.Tensor:
    """Generate f_l' from noise with K Euler steps conditioned on f_h (no gradient).

        z^(0) ~ N(0, I),   z^(k+1) = z^(k) + (1/K) v(z^(k), k/K, f_h),   f_l' = z^(K).

    The same procedure is used in training and at inference.
    """
    z = torch.randn_like(like)
    b = z.shape[0]
    dt = 1.0 / steps
    for k in range(steps):
        t = torch.full((b,), k / steps, device=z.device)
        z = z + dt * velocity_field(z, t, f_h)
    return z
