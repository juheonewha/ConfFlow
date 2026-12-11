"""Confidence-complementary gating.

At decoder stage i, a tumor head reads the lesion feature D_i and an organ head reads
the clean (organ-reference) feature D^c_i:
    D^t_i = TH_i(D_i),          t_p = sigmoid(D^t_i)
    o_p   = sigmoid(OH_i(D^c_i))
Two complementary gates are built from these posteriors (both detached):
    g^tp = t_p * C_i            (trusted: confident lesion evidence)
    g^fn = (1 - t_p) * o_p      (missed: plausible but undetected lesion evidence)
and the same decoder feature is projected to a common width C and gated:
    f_h = Proj^h_i(D_i) * g^tp,     f_l = Proj^l_i(D_i) * g^fn
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


def trusted_clusters(t_p: torch.Tensor, k: int, s: float, nms_kernel: int = 5,
                     eps: float = 1e-4) -> torch.Tensor:
    """Trusted clusters C_i of the tumor posterior t_p.

    P is the set of local maxima of t_p above eps, found with stride-one max pooling
    (nms_kernel^3). T is the Top-k of P ranked by t_p. With a single organ and a single
    lesion type, as in PANORAMA, this is a global Top-k over the volume. Then
        C_i(u) = max_{c in T} exp(-||u - c||^2 / (2 s^2)).
    If t_p has no local maximum above eps, its global argmax is used as the only peak.

    Args:
        t_p: (B, 1, D, H, W) detached tumor posterior.
        k: number of trusted peaks.
        s: cluster width in voxels.
    Returns:
        (B, 1, D, H, W) cluster map C_i in [0, 1].
    """
    b, _, d, h, w = t_p.shape
    s2 = max(s * s, 1e-6)
    pooled = F.max_pool3d(t_p, kernel_size=nms_kernel, stride=1, padding=nms_kernel // 2)
    is_peak = (t_p >= pooled) & (t_p > eps)
    zz = torch.arange(d, device=t_p.device, dtype=t_p.dtype).view(d, 1, 1)
    yy = torch.arange(h, device=t_p.device, dtype=t_p.dtype).view(1, h, 1)
    xx = torch.arange(w, device=t_p.device, dtype=t_p.dtype).view(1, 1, w)
    maps = []
    for bi in range(b):
        p = t_p[bi, 0]
        peak = is_peak[bi, 0]
        coords = peak.nonzero(as_tuple=False)
        if coords.shape[0] == 0:
            idx = p.reshape(-1).argmax()
            coords = torch.stack([idx // (h * w), idx % (h * w) // w, idx % w]).view(1, 3)
            values = p.reshape(-1)[idx].view(1)
        else:
            values = p[peak]
        num = min(int(k), coords.shape[0])
        centers = coords[torch.topk(values, num).indices].to(t_p.dtype)
        c_map = torch.zeros(d, h, w, device=t_p.device, dtype=t_p.dtype)
        for c in range(num):
            dist2 = (zz - centers[c, 0]) ** 2 + (yy - centers[c, 1]) ** 2 + (xx - centers[c, 2]) ** 2
            c_map = torch.maximum(c_map, torch.exp(-dist2 / (2.0 * s2)))
        maps.append(c_map.unsqueeze(0))
    return torch.stack(maps, dim=0)


class FeatureProjection(nn.Sequential):
    """Proj^h_i / Proj^l_i: 1x1x1 conv + IN + GELU from the stage width C_i to the common width C."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__(
            nn.Conv3d(in_channels, out_channels, kernel_size=1, bias=False),
            nn.InstanceNorm3d(out_channels),
            nn.GELU(),
        )


def sinkhorn_balance(f: torch.Tensor, organ_prob: torch.Tensor, score_conv: nn.Module,
                     n_iters: int) -> torch.Tensor:
    b, c, d, h, w = f.shape
    score = score_conv(f).flatten(2)
    support = organ_prob.flatten(2).squeeze(1) > 0.5
    log_t = score.masked_fill(~support.unsqueeze(1), -10000.0)
    for _ in range(int(n_iters)):
        log_t = log_t - torch.logsumexp(log_t, dim=2, keepdim=True)
        log_t = log_t - torch.logsumexp(log_t, dim=1, keepdim=True)
    vw = log_t.exp().sum(dim=1, keepdim=True)
    cnt = support.float().sum(dim=1).clamp(min=1.0)
    vw_sum = vw.sum(dim=2).squeeze(1).clamp(min=1e-6)
    vw = vw * (cnt / vw_sum).view(b, 1, 1)
    vw = vw * support.unsqueeze(1).float()
    return f * vw.view(b, 1, d, h, w)
