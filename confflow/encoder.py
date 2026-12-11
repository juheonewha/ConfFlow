"""Frequency-aware encoder.

The encoder supplies the decoder with fine lesion texture, which the trusted feature
f_h needs in order to condition the flow. The input CT x is augmented with subbands
of a fixed separable 3D db2 wavelet transform. Each of {x, x_b1, x_b2} goes through
its own encoder branch. At every encoder stage i the three branch features are fused
by a depthwise-separable block phi_i. At the coarsest stage a linear-attention operator
(LinAttn) then mixes long-range context across the branches.
"""

from typing import List, Sequence

import pywt
import torch
import torch.nn as nn
import torch.nn.functional as F

from .blocks import EncoderStage, ResidualConvBlock, match_spatial_shape


class WaveletSubbands3d(nn.Module):
    """Fixed separable 3D wavelet analysis/synthesis (no trainable parameters).

    For b = (b_z, b_y, b_x) in {a, d}^3, the analysis kernel is
    K_b = g^{b_z} (x) g^{b_y} (x) g^{b_x}, where g^a / g^d are the 1D low-/high-pass
    filters of the wavelet. A subband is reconstructed as
        x_b = R((x * K_b) downsampled by 2),
    where R is a stride-2 transpose-convolution synthesis with the reconstruction
    filters. The output has the same spatial size as x.

    Args:
        wavelet: wavelet name understood by PyWavelets (db2 in the paper).
        subbands: subband keys (z, y, x order, "a" = low-pass, "d" = high-pass) that are
            returned and fed to the extra encoder branches. The released checkpoint was
            trained with ("aaa", "aad").
    """

    SUBBAND_KEYS = ("aaa", "aad", "ada", "add", "daa", "dad", "dda", "ddd")

    def __init__(self, wavelet: str = "db2", subbands: Sequence[str] = ("aaa", "aad")) -> None:
        super().__init__()
        w = pywt.Wavelet(wavelet)
        dec_lo = torch.tensor(list(reversed(w.dec_lo)), dtype=torch.float32)
        dec_hi = torch.tensor(list(reversed(w.dec_hi)), dtype=torch.float32)
        rec_lo = torch.tensor(w.rec_lo, dtype=torch.float32)
        rec_hi = torch.tensor(w.rec_hi, dtype=torch.float32)
        for key in subbands:
            if key not in self.SUBBAND_KEYS:
                raise ValueError(f"unknown subband {key!r}")
        self.subbands = tuple(subbands)
        self.padding = max(len(dec_lo), len(dec_hi)) // 2 - 1
        self.register_buffer("analysis_kernels", self._separable_kernels(dec_lo, dec_hi), persistent=False)
        self.register_buffer("synthesis_kernels", self._separable_kernels(rec_lo, rec_hi), persistent=False)

    def _separable_kernels(self, low: torch.Tensor, high: torch.Tensor) -> torch.Tensor:
        kernels = []
        for key in self.SUBBAND_KEYS:
            gz = low if key[0] == "a" else high
            gy = low if key[1] == "a" else high
            gx = low if key[2] == "a" else high
            kernels.append(torch.einsum("i,j,k->ijk", gz, gy, gx)[None, None])
        return torch.cat(kernels, dim=0)

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        # Stride-2 analysis with all eight kernels K_b.
        coeffs = F.conv3d(x, self.analysis_kernels, stride=2, padding=self.padding)
        outputs = []
        for key in self.subbands:
            idx = self.SUBBAND_KEYS.index(key)
            # Synthesis R of a single subband back to the input resolution.
            recon = F.conv_transpose3d(coeffs[:, idx:idx + 1], self.synthesis_kernels[idx:idx + 1],
                                       stride=2, padding=self.padding)
            outputs.append(match_spatial_shape(recon, x))
        return outputs


def _sobel_kernels():
    sx = torch.tensor(
        [[[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]],
         [[-2, 0, 2], [-4, 0, 4], [-2, 0, 2]],
         [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]]],
        dtype=torch.float32,
    )
    return sx, sx.transpose(0, 2), sx.transpose(1, 2)


_LAPLACIAN = torch.tensor(
    [[[0, 0, 0], [0, 1, 0], [0, 0, 0]],
     [[0, 1, 0], [1, -6, 1], [0, 1, 0]],
     [[0, 0, 0], [0, 1, 0], [0, 0, 0]]],
    dtype=torch.float32,
)


class GeometryFeatures(nn.Module):
    def __init__(self, scales: Sequence[int] = (1, 3, 5)) -> None:
        super().__init__()
        self.scales = tuple(int(s) for s in scales)
        sx, sy, sz = _sobel_kernels()
        self.register_buffer("sobel_x", sx[None, None], persistent=False)
        self.register_buffer("sobel_y", sy[None, None], persistent=False)
        self.register_buffer("sobel_z", sz[None, None], persistent=False)
        self.register_buffer("laplacian", _LAPLACIAN[None, None], persistent=False)
        self.out_channels = 2 * len(self.scales)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[1] != 1:
            x = x.mean(dim=1, keepdim=True)
        feats = []
        for d in self.scales:
            gx = F.conv3d(x, self.sobel_x, padding=d, dilation=d)
            gy = F.conv3d(x, self.sobel_y, padding=d, dilation=d)
            gz = F.conv3d(x, self.sobel_z, padding=d, dilation=d)
            mag = torch.sqrt(gx.pow(2) + gy.pow(2) + gz.pow(2) + 1e-6)
            lap = F.conv3d(x, self.laplacian, padding=d, dilation=d)
            feats.append(torch.cat([mag, lap], dim=1))
        return torch.cat(feats, dim=1)


class GeometryPyramid(nn.Module):
    def __init__(self, channels: Sequence[int], scales: Sequence[int] = (1, 3, 5)) -> None:
        super().__init__()
        self.geom = GeometryFeatures(scales)
        self.to_stage0 = nn.Sequential(
            nn.Conv3d(self.geom.out_channels, channels[0], kernel_size=1, bias=False),
            nn.InstanceNorm3d(channels[0]),
            nn.GELU(),
        )
        self.downs = nn.ModuleList(
            nn.Sequential(
                nn.Conv3d(channels[i], channels[i + 1], kernel_size=2, stride=2, bias=False),
                nn.InstanceNorm3d(channels[i + 1]),
                nn.GELU(),
            )
            for i in range(len(channels) - 1)
        )

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        feats = [self.to_stage0(self.geom(x))]
        for down in self.downs:
            feats.append(down(feats[-1]))
        return feats


class ScaledAdd(nn.Module):
    def __init__(self, channels: int, init: float = 1.0) -> None:
        super().__init__()
        self.alpha = nn.Parameter(torch.full((1, channels, 1, 1, 1), init))

    def forward(self, x: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
        return x + self.alpha * match_spatial_shape(g, x)


class EncoderBranch(nn.Module):
    """One encoder branch of the frequency-aware encoder.

    The branch is a residual U-Net encoder (stem plus strided stages). It returns the
    feature of every encoder stage, from the finest resolution to the coarsest.
    """

    def __init__(self, channels: Sequence[int], strides: Sequence[int], num_res_units: int = 2) -> None:
        super().__init__()
        self.stem = ResidualConvBlock(1, channels[0], num_res_units)
        self.stages = nn.ModuleList(
            EncoderStage(channels[i], channels[i + 1], strides[i], num_res_units)
            for i in range(len(channels) - 1)
        )
        self.geom_pyramid = GeometryPyramid(channels)
        self.geom_fusions = nn.ModuleList(ScaledAdd(c) for c in channels)

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        geom = self.geom_pyramid(x)
        h = self.geom_fusions[0](self.stem(x), geom[0])
        feats = [h]
        for i, stage in enumerate(self.stages, start=1):
            h = self.geom_fusions[i](stage(h), geom[i])
            feats.append(h)
        return feats


class DepthwiseSeparableFusion(nn.Module):
    """phi_i: fuses the concatenated branch features of encoder stage i.

    A depthwise 3x3x3 convolution over the concatenated branches is followed by a
    pointwise 1x1x1 convolution back to the stage width. Each convolution is followed
    by instance normalization and LeakyReLU.
    """

    def __init__(self, channels: int, num_branches: int = 3) -> None:
        super().__init__()
        cin = channels * num_branches
        self.block = nn.Sequential(
            nn.Conv3d(cin, cin, kernel_size=3, padding=1, groups=cin, bias=False),
            nn.InstanceNorm3d(cin),
            nn.LeakyReLU(inplace=True),
            nn.Conv3d(cin, channels, kernel_size=1, bias=False),
            nn.InstanceNorm3d(channels),
            nn.LeakyReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class LinearAttention3d(nn.Module):
    """LinAttn: linear attention over all voxels of the coarsest fused feature.

    Queries and keys are softmax-normalized over the voxel axis. The global context
    V K^T (C x C) is then read out by every query, at a cost linear in the voxel count.
    """

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.to_q = nn.Conv3d(channels, channels, kernel_size=1, bias=False)
        self.to_k = nn.Conv3d(channels, channels, kernel_size=1, bias=False)
        self.to_v = nn.Conv3d(channels, channels, kernel_size=1, bias=False)
        self.proj = nn.Conv3d(channels, channels, kernel_size=1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, d, h, w = x.shape
        n = d * h * w
        q = torch.softmax(self.to_q(x).reshape(b, c, n), dim=-1)
        k = torch.softmax(self.to_k(x).reshape(b, c, n), dim=-1)
        v = self.to_v(x).reshape(b, c, n)
        context = torch.bmm(v, k.transpose(1, 2))
        out = torch.bmm(context, q).reshape(b, c, d, h, w)
        return self.proj(out)


class FrequencyAwareEncoder(nn.Module):
    """Frequency-aware encoder: {x, x_b1, x_b2} -> three branches -> phi_i -> LinAttn.

    Returns one fused feature per encoder stage (finest first). These features are the
    skip connections and the bottleneck input of the U-Net decoder.
    """

    def __init__(self, channels: Sequence[int], strides: Sequence[int], num_res_units: int = 2,
                 wavelet: str = "db2", subbands: Sequence[str] = ("aaa", "aad")) -> None:
        super().__init__()
        self.wavelet = WaveletSubbands3d(wavelet, subbands)
        num_branches = 1 + len(self.wavelet.subbands)
        self.branches = nn.ModuleList(
            EncoderBranch(channels, strides, num_res_units) for _ in range(num_branches)
        )
        self.fusion = nn.ModuleList(DepthwiseSeparableFusion(c, num_branches) for c in channels)
        self.lin_attn = LinearAttention3d(channels[-1])

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        inputs = [x] + self.wavelet(x)
        branch_feats = [branch(inp) for branch, inp in zip(self.branches, inputs)]
        fused = []
        for i, phi in enumerate(self.fusion):
            f = phi(torch.cat([feats[i] for feats in branch_feats], dim=1))
            if i == len(self.fusion) - 1:
                f = self.lin_attn(f)
            fused.append(f)
        return fused
