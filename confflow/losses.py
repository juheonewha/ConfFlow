"""Training objective.

    L = L_seg + sum_j w_j (L^Dice_j + L^BCE_j) + (lambda_org / S) sum_i L^org_i
              + (lambda_fm / S) sum_i L^fm_i

L_seg is the segmentation loss with sensitivity-guided hard mining (SGHM). The second
term is deep supervision of the auxiliary FNR logits a_j. L^org_i and L^fm_i are
returned by the network (see network.py).
"""

from typing import Sequence, Tuple

import torch
import torch.nn.functional as F
from monai.losses import DiceCELoss


class SGHMSegmentationLoss:
    """L_seg with sensitivity-guided hard mining (SGHM).

    Let psi(u) be the feature before the final 1x1x1 segmentation head and L_base the
    base segmentation loss (Dice + cross-entropy). The per-voxel sensitivity is
        rho(u) = || dL_base / dpsi(u) ||_2,
    which is detached and used only as a fixed importance score (no second-order
    gradients). On lesion voxels it is normalized by its mean over all lesion voxels of
    the mini-batch and clipped at tau:
        w(u) = 1 + alpha * min( rho(u) 1[y(u) = lesion] / mean_{lesion} rho, tau ).
    The weight is applied to cross-entropy only, because voxel-wise weighting would
    change the normalization of the Dice overlap:
        L_seg = lambda_dice * L_dice + lambda_ce / |Omega| * sum_u w(u) CE(y(u), y_hat(u)).
    """

    def __init__(self, alpha: float = 1.0, tau: float = 5.0, lesion_label: int = 2) -> None:
        self.alpha = float(alpha)
        self.tau = float(tau)
        self.lesion_label = int(lesion_label)
        self.dice_ce = DiceCELoss(to_onehot_y=True, softmax=True, squared_pred=True, smooth_nr=0, smooth_dr=1e-6)

    def base_loss(self, logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """L_base: unweighted Dice + cross-entropy, used to measure the sensitivity rho."""
        return self.dice_ce(logits, labels)

    @torch.no_grad()
    def voxel_weights(self, grad_psi: torch.Tensor, labels: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        """w(u) from dL_base/dpsi (B, C, D, H, W); returns (B, 1, D, H, W)."""
        rho = grad_psi.float().nan_to_num(nan=0.0, posinf=0.0, neginf=0.0).norm(dim=1, keepdim=True)
        lesion = (labels == self.lesion_label).float()
        if rho.shape[2:] != lesion.shape[2:]:
            lesion = F.interpolate(lesion, size=rho.shape[2:], mode="nearest")
        rho_lesion = rho * lesion
        rho_mean = rho_lesion.sum() / lesion.sum().clamp(min=1.0)
        rho_norm = (rho_lesion / (rho_mean + 1e-8)).clamp(max=self.tau)
        return (1.0 + self.alpha * rho_norm).to(dtype)

    def __call__(self, logits: torch.Tensor, labels: torch.Tensor,
                 weights: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Returns (L_seg, weighted cross-entropy term)."""
        dice = self.dice_ce.dice(logits, labels)
        ce = F.cross_entropy(logits.float(), labels.squeeze(1).long(), reduction="none")
        wce = (ce * weights.squeeze(1).to(ce.dtype)).mean()
        return self.dice_ce.lambda_dice * dice + self.dice_ce.lambda_ce * wce, wce


def _soft_dice_loss(logit: torch.Tensor, target: torch.Tensor, smooth: float = 1e-6) -> torch.Tensor:
    prob = torch.sigmoid(logit)
    dims = tuple(range(1, logit.ndim))
    inter = (prob * target).sum(dim=dims)
    denom = prob.sum(dim=dims) + target.sum(dim=dims)
    return 1.0 - ((2.0 * inter + smooth) / (denom + smooth)).mean()


def deep_supervision_loss(deep_logits: Sequence[torch.Tensor], labels: torch.Tensor,
                          weights: Sequence[float] = (0.1, 0.2, 0.3, 0.4),
                          lesion_label: int = 2) -> torch.Tensor:
    """sum_j w_j (L^Dice_j + L^BCE_j) on the auxiliary FNR logits a_j.

    Each a_j is supervised against the any-lesion target, nearest-downsampled to stage j.
    The weights w = (0.1, 0.2, 0.3, 0.4) go from the coarsest to the finest stage.
    """
    target = (labels == lesion_label).float()
    total = labels.new_zeros(1, dtype=torch.float32).squeeze()
    for w, logit in zip(weights, deep_logits):
        if w <= 0.0:
            continue
        tgt = target if logit.shape[2:] == target.shape[2:] else F.interpolate(target, size=logit.shape[2:], mode="nearest")
        total = total + w * (F.binary_cross_entropy_with_logits(logit, tgt) + _soft_dice_loss(logit, tgt))
    return total
