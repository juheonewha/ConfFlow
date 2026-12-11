"""False-Negative Refiner (FNR)."""

import torch
import torch.nn as nn


class FalseNegativeRefiner(nn.Module):
    """FNR_i: injects the generated missed feature f_l' into decoder stage i.

        z     = [D^t_i || f_l']                                (1 + C channels)
        h     = GELU(IN(Conv3x3x3, dilation d_i (z)))          (-> C_i)
        h     = GELU(IN(Conv3x3x3 (h)))                        (-> C_i)
        gamma = sigmoid(Conv1x1x1 (f_l'))                      (FN gate, -> C_i)
        h     = h * (1 + gamma)                                (gated modulation)
        a_i   = W^a_i (h)                                      (auxiliary tumor logit)

    The residual r_i = h updates the decoder feature, D_i <- D_i + r_i. The auxiliary
    logit a_i is trained by deep supervision. Because the gate multiplier is bounded
    below by 1, the modulation can only amplify channels supported by f_l'.
    """

    def __init__(self, channels: int, feat_dim: int, dilation: int) -> None:
        super().__init__()
        self.context = nn.Sequential(
            nn.Conv3d(1 + feat_dim, channels, kernel_size=3, padding=dilation, dilation=dilation, bias=False),
            nn.InstanceNorm3d(channels),
            nn.GELU(),
            nn.Conv3d(channels, channels, kernel_size=3, padding=1, bias=False),
            nn.InstanceNorm3d(channels),
            nn.GELU(),
        )
        self.gate = nn.Sequential(
            nn.Conv3d(feat_dim, channels, kernel_size=1, bias=False),
            nn.Sigmoid(),
        )
        self.aux_head = nn.Conv3d(channels, 1, kernel_size=1)

    def forward(self, d_t: torch.Tensor, f_l_gen: torch.Tensor):
        h = self.context(torch.cat([d_t, f_l_gen], dim=1))
        h = h * (1.0 + self.gate(f_l_gen))
        return h, self.aux_head(h)
