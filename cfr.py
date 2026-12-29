"""Content-Aware Fusion and Reassembly (CFR) — Section 3.3 of HDP-DETR."""

from typing import Optional, Tuple

import torch
from torch import Tensor, nn
from torch.nn import functional as F


class ContentAwareUpsampler(nn.Module):
    """2x content-aware feature reassembly over a 5x5 coarse neighborhood."""

    def __init__(self, channels: int, reduction: int = 4, kernel_size: int = 5) -> None:
        super().__init__()
        self.scale_factor = 2
        self.kernel_size = kernel_size
        compressed = max(channels // reduction, 16)
        self.compress = nn.Conv2d(channels, compressed, kernel_size=1)
        self.kernel_predictor = nn.Conv2d(
            compressed,
            (kernel_size * kernel_size) * (self.scale_factor ** 2),
            kernel_size=3,
            padding=1,
        )
        self.pixel_shuffle = nn.PixelShuffle(self.scale_factor)

    def forward(self, x: Tensor) -> Tensor:
        b, c, h, w = x.shape
        k2 = self.kernel_size * self.kernel_size
        pad = self.kernel_size // 2

        # Location-specific normalized reassembly kernels K in R^{B x 25 x 2H x 2W}
        kernels = self.pixel_shuffle(self.kernel_predictor(self.compress(x)))
        kernels = F.softmax(kernels, dim=1)
        kernels = kernels.view(b, k2, h, self.scale_factor, w, self.scale_factor)

        # Unfold coarse 5x5 neighborhoods and reassemble onto the 2x finer grid
        patches = F.unfold(x, kernel_size=self.kernel_size, padding=pad)
        patches = patches.view(b, c, k2, h, w)
        reassembled = torch.einsum("bckhw,bkhrws->bchrws", patches, kernels)
        return reassembled.reshape(b, c, h * self.scale_factor, w * self.scale_factor)


class LocalGlobalGatedFusion(nn.Module):
    """Local-global complementary gated fusion between U_3 and E_3."""

    def __init__(
        self,
        channels: int,
        reduction: int = 4,
        fusion_block: Optional[nn.Module] = None,
    ) -> None:
        super().__init__()
        hidden = max(channels // reduction, 16)
        self.local_branch = nn.Sequential(
            nn.Conv2d(channels, hidden, kernel_size=1),
            nn.BatchNorm2d(hidden),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, channels, kernel_size=1),
            nn.BatchNorm2d(channels),
        )
        self.global_branch = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, hidden, kernel_size=1),
            nn.BatchNorm2d(hidden),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, channels, kernel_size=1),
            nn.BatchNorm2d(channels),
        )
        # Neutral initial gating: A = 0.5 -> 2A = 2(1 - A) = 1
        nn.init.zeros_(self.local_branch[-1].weight)
        nn.init.zeros_(self.local_branch[-1].bias)
        nn.init.zeros_(self.global_branch[-1].weight)
        nn.init.zeros_(self.global_branch[-1].bias)

        self.fusion_block = fusion_block or nn.Sequential(
            nn.Conv2d(channels * 2, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.SiLU(inplace=True),
        )

    def forward(self, u3: Tensor, e3: Tensor) -> Tensor:
        summary = u3 + e3
        gate = torch.sigmoid(self.local_branch(summary) + self.global_branch(summary))
        gated_cat = torch.cat((2.0 * gate * u3, 2.0 * (1.0 - gate) * e3), dim=1)
        return self.fusion_block(gated_cat)


class CFRTopDown(nn.Module):
    """Top-down P5 -> P4 -> P3 fusion pathway with content-aware upsampling and P3 gating."""

    def __init__(
        self,
        channels: int,
        p4_fusion_block: Optional[nn.Module] = None,
        p4_lateral_proj: Optional[nn.Module] = None,
        p3_fusion_block: Optional[nn.Module] = None,
    ) -> None:
        super().__init__()
        self.upsample_p5_to_p4 = ContentAwareUpsampler(channels)
        self.p4_fusion_block = p4_fusion_block or nn.Sequential(
            nn.Conv2d(channels * 2, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.SiLU(inplace=True),
        )
        self.p4_lateral_proj = p4_lateral_proj or nn.Conv2d(channels, channels, kernel_size=1)
        self.upsample_p4_to_p3 = ContentAwareUpsampler(channels)
        self.p3_gated_fusion = LocalGlobalGatedFusion(channels, fusion_block=p3_fusion_block)

    def forward(self, l5: Tensor, e4: Tensor, e3: Tensor) -> Tuple[Tensor, Tensor]:
        """Compute gated P3 output F_3 and intermediate P4 lateral feature L_4."""
        u4 = self.upsample_p5_to_p4(l5)
        l4 = self.p4_lateral_proj(self.p4_fusion_block(torch.cat((u4, e4), dim=1)))

        u3 = self.upsample_p4_to_p3(l4)
        f3 = self.p3_gated_fusion(u3, e3)
        return f3, l4
