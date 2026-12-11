"""Convolutional building blocks of the U-Net host."""

import torch
import torch.nn as nn
import torch.nn.functional as F


def match_spatial_shape(x: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
    if x.shape[2:] == ref.shape[2:]:
        return x
    return F.interpolate(x, size=ref.shape[2:], mode="trilinear", align_corners=False)


class ResidualConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, num_res_units: int = 2) -> None:
        super().__init__()
        layers = []
        current = in_channels
        for _ in range(max(1, int(num_res_units))):
            layers += [
                nn.Conv3d(current, out_channels, kernel_size=3, padding=1, bias=False),
                nn.InstanceNorm3d(out_channels),
                nn.LeakyReLU(inplace=True),
            ]
            current = out_channels
        self.body = nn.Sequential(*layers)
        if in_channels == out_channels:
            self.skip = nn.Identity()
        else:
            self.skip = nn.Sequential(
                nn.Conv3d(in_channels, out_channels, kernel_size=1, bias=False),
                nn.InstanceNorm3d(out_channels),
            )
        self.out_act = nn.LeakyReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.out_act(self.body(x) + self.skip(x))


class EncoderStage(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, stride: int, num_res_units: int = 2) -> None:
        super().__init__()
        self.down = nn.Sequential(
            nn.Conv3d(in_channels, out_channels, kernel_size=stride, stride=stride, bias=False),
            nn.InstanceNorm3d(out_channels),
            nn.LeakyReLU(inplace=True),
        )
        self.block = ResidualConvBlock(out_channels, out_channels, num_res_units)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(self.down(x))


class DecoderStage(nn.Module):
    def __init__(self, in_channels: int, skip_channels: int, out_channels: int, stride: int,
                 num_res_units: int = 2) -> None:
        super().__init__()
        self.up = nn.ConvTranspose3d(in_channels, out_channels, kernel_size=stride, stride=stride, bias=False)
        self.up_norm = nn.InstanceNorm3d(out_channels)
        self.up_act = nn.LeakyReLU(inplace=True)
        self.block = ResidualConvBlock(out_channels + skip_channels, out_channels, num_res_units)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = self.up_act(self.up_norm(self.up(x)))
        x = match_spatial_shape(x, skip)
        return self.block(torch.cat([x, skip], dim=1))
