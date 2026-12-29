"""Outer-ring Context Convolution (OCC) — Section 3.2 of HDP-DETR."""

import torch
from torch import Tensor, nn
from torch.nn import functional as F


class OuterRingDepthwiseConv(nn.Module):
    """Masked 5x5 depthwise convolution sampling only the outer perimeter Omega_out."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.channels = channels
        self.weight = nn.Parameter(torch.empty(channels, 1, 5, 5))
        nn.init.kaiming_normal_(self.weight, mode="fan_out", nonlinearity="relu")

        mask = torch.ones((1, 1, 5, 5), dtype=torch.float32)
        mask[:, :, 1:4, 1:4] = 0.0
        self.register_buffer("ring_mask", mask)

    def forward(self, x: Tensor) -> Tensor:
        masked_weight = self.weight * self.ring_mask
        return F.conv2d(x, masked_weight, bias=None, padding=2, groups=self.channels)


class OuterRingContextConv(nn.Module):
    """Three-branch decoupled depthwise context module for the P3 residual block.

    Computes independently normalized center (1x1), local (3x3), and masked
    outer-ring (5x5) depthwise responses before pointwise channel mixing.
    """

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.center_branch = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=1, groups=channels, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU6(inplace=True),
        )
        self.local_branch = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, groups=channels, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU6(inplace=True),
        )
        self.outer_ring_branch = nn.Sequential(
            OuterRingDepthwiseConv(channels),
            nn.BatchNorm2d(channels),
            nn.ReLU6(inplace=True),
        )
        self.channel_mix = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
        )
        self.out_act = nn.ReLU(inplace=True)

    def forward(self, x_in: Tensor, x_mid: Tensor) -> Tensor:
        """Apply OCC to intermediate feature X and add to residual shortcut X_in."""
        d_ctr = self.center_branch(x_mid)
        d_loc = self.local_branch(x_mid)
        d_out = self.outer_ring_branch(x_mid)
        occ_out = self.channel_mix(d_ctr + d_loc + d_out)
        return self.out_act(x_in + occ_out)
