"""ConfFlow on a U-Net host."""

from typing import Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from .blocks import DecoderStage
from .encoder import FrequencyAwareEncoder
from .flow import VelocityField, euler_generate, flow_matching_loss
from .gating import FeatureProjection, sinkhorn_balance, trusted_clusters
from .refiner import FalseNegativeRefiner


class ConfFlowStage(nn.Module):
    """ConfFlow components of one decoder stage i: TH_i, OH_i, Proj^h_i, Proj^l_i and FNR_i.

    The velocity field is shared by all stages and is passed in by the caller.
    """

    def __init__(self, channels: int, feat_dim: int = 16, dilation: int = 1, top_k: int = 3,
                 cluster_width: float = 8.0, nms_kernel: int = 5, peak_eps: float = 1e-4,
                 sinkhorn_iters: int = 3) -> None:
        super().__init__()
        self.top_k = int(top_k)
        self.cluster_width = float(cluster_width)
        self.nms_kernel = int(nms_kernel)
        self.peak_eps = float(peak_eps)
        # TH_i: tumor head on the lesion feature D_i.
        self.tumor_head = nn.Conv3d(channels, 1, kernel_size=1)
        # OH_i: organ head on the clean feature D^c_i.
        self.organ_head = nn.Conv3d(channels, 1, kernel_size=1)
        # Proj^h_i / Proj^l_i: projections of D_i to the common width C.
        self.proj_h = FeatureProjection(channels, feat_dim)
        self.proj_l = FeatureProjection(channels, feat_dim)
        # FNR_i: false-negative refiner.
        self.refiner = FalseNegativeRefiner(channels, feat_dim, dilation)

        self.sinkhorn_iters = int(sinkhorn_iters)
        self.sink_score = nn.Conv3d(feat_dim, feat_dim, kernel_size=1)

    def forward(self, d: torch.Tensor, d_clean: torch.Tensor, velocity_field: VelocityField, fm_steps: int,
                organ_target: Optional[torch.Tensor] = None):
        """
        Args:
            d: lesion feature D_i.
            d_clean: clean (organ-reference) feature D^c_i.
            velocity_field: shared velocity field v.
            fm_steps: number of Euler steps K.
            organ_target: full-resolution organ mask, given only in training.
        Returns:
            r_i (residual added to D_i), a_i (auxiliary tumor logit), L^fm_i (training only,
            otherwise None) and L^org_i (only if organ_target is given, otherwise None).
        """
        # Confidence-complementary gating.
        d_t = self.tumor_head(d)
        t_p = torch.sigmoid(d_t).detach()
        clusters = trusted_clusters(t_p, self.top_k, self.cluster_width, self.nms_kernel, self.peak_eps)
        organ_logit = self.organ_head(d_clean)
        o_p = torch.sigmoid(organ_logit).detach()
        g_fn = (1.0 - t_p) * o_p
        g_tp = t_p * clusters
        f_l = self.proj_l(d) * g_fn
        f_h = self.proj_h(d) * g_tp

        f_l = sinkhorn_balance(f_l, o_p, self.sink_score, self.sinkhorn_iters)

        # Feature coupling: train v with L^fm, then generate f_l' from noise in K Euler steps.
        fm_loss = flow_matching_loss(velocity_field, f_l, f_h) if self.training else None
        f_l_gen = euler_generate(velocity_field, f_h, f_l, fm_steps)

        # L^org_i: BCE between OH_i(D^c_i) and the organ mask, nearest-downsampled to stage i.
        organ_loss = None
        if organ_target is not None:
            target = F.interpolate(organ_target, size=organ_logit.shape[2:], mode="nearest")
            organ_loss = F.binary_cross_entropy_with_logits(organ_logit, target)

        # Injection: (r_i, a_i) = FNR_i(D^t_i, f_l').
        r, a = self.refiner(d_t, f_l_gen)
        return r, a, fm_loss, organ_loss


class ConfFlowUNet(nn.Module):
    """U-Net host with a frequency-aware encoder and ConfFlow on every decoder stage.

    The host decoder is run twice with shared weights. The lesion trunk D_i receives the
    FNR residuals (D_i <- D_i + r_i). The clean trunk D^c_i does not, so the organ
    support o_p cannot be altered by the lesion feedback within the same forward pass.

    Labels: 0 = background, 1 = organ, 2 = tumor.

    forward(x) in eval mode returns the logits (B, 3, D, H, W).
    forward(x, labels) in train mode returns (logits, outputs), where outputs holds:
        deep_logits  auxiliary FNR logits a_i, coarsest to finest
        fm           mean_i L^fm_i
        organ        mean_i L^org_i (None without labels)
    """

    def __init__(self, out_channels: int = 3, channels: Sequence[int] = (16, 32, 64, 128, 256),
                 strides: Sequence[int] = (2, 2, 2, 2), num_res_units: int = 2, wavelet: str = "db2",
                 subbands: Sequence[str] = ("aaa", "aad"), feat_dim: int = 16, fm_steps: int = 2,
                 top_k: int = 3, cluster_width: float = 8.0, nms_kernel: int = 5, peak_eps: float = 1e-4,
                 refiner_dilations: Sequence[int] = (4, 2, 2, 1), sinkhorn_iters: int = 3,
                 organ_label: int = 1, tumor_label: int = 2) -> None:
        super().__init__()
        channels = tuple(int(c) for c in channels)
        strides = tuple(int(s) for s in strides)
        num_stages = len(channels) - 1
        dilations = list(refiner_dilations) + [1] * max(0, num_stages - len(refiner_dilations))
        self.fm_steps = int(fm_steps)
        self.organ_label = int(organ_label)
        self.tumor_label = int(tumor_label)

        self.encoder = FrequencyAwareEncoder(channels, strides, num_res_units, wavelet, subbands)
        # Host decoder, shared by the lesion trunk D_i and the clean trunk D^c_i.
        self.decoder_stages = nn.ModuleList(
            DecoderStage(channels[i + 1], channels[i], channels[i], strides[i], num_res_units)
            for i in reversed(range(num_stages))
        )
        # ConfFlow on every decoder stage (S = 4), coarsest to finest.
        self.stages = nn.ModuleList(
            ConfFlowStage(channels[i], feat_dim, dilations[num_stages - 1 - i], top_k, cluster_width,
                          nms_kernel, peak_eps, sinkhorn_iters)
            for i in reversed(range(num_stages))
        )
        # Velocity field v, shared across stages.
        self.velocity_field = VelocityField(feat_dim)
        # Final 1x1x1 segmentation head; its input is psi.
        self.seg_head = nn.Conv3d(channels[0], out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor, labels: Optional[torch.Tensor] = None):
        feats = self.encoder(x)
        skips = feats[-2::-1]
        d = feats[-1]
        d_clean = feats[-1]
        with_labels = self.training and labels is not None
        organ_target = (labels == self.organ_label).float() if with_labels else None

        deep_logits, fm_terms, organ_terms = [], [], []
        for skip, decoder, stage in zip(skips, self.decoder_stages, self.stages):
            d = decoder(d, skip)
            d_clean = decoder(d_clean, skip)
            r, a, fm_loss, organ_loss = stage(d, d_clean, self.velocity_field, self.fm_steps, organ_target)
            deep_logits.append(a)
            if fm_loss is not None:
                fm_terms.append(fm_loss)
            if organ_loss is not None:
                organ_terms.append(organ_loss)
            # D_i <- D_i + r_i
            d = d + r

        # psi: the feature before the final 1x1x1 segmentation head. SGHM differentiates
        # L_base with respect to it (train.py reads it with a forward pre-hook on seg_head).
        psi = d
        logits = self.seg_head(psi)

        tc = self.tumor_label
        logits = logits.clone()
        logits[:, tc:tc + 1] = logits[:, tc:tc + 1] + deep_logits[-1]
        if not self.training:
            return logits

        outputs = {
            "deep_logits": deep_logits,
            "fm": torch.stack(fm_terms).mean() if fm_terms else None,
            "organ": torch.stack(organ_terms).mean() if organ_terms else None,
        }
        return logits, outputs
