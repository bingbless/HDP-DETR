"""Tiny-Object Detail Preservation (TDP) — Section 3.4 of HDP-DETR."""

from typing import Optional, Tuple

import torch
from torch import Tensor, nn
from torch.nn import functional as F


class ShallowDetailResidual(nn.Module):
    """Space-to-depth shallow-detail residual branch mapping B_2 to P3 residual R_3."""

    def __init__(self, p2_channels: int, p3_channels: int, hidden_channels: Optional[int] = None) -> None:
        super().__init__()
        hidden = hidden_channels or p2_channels
        self.conv = nn.Conv2d(p2_channels * 4, hidden, kernel_size=3, padding=1, bias=False)
        self.act = nn.GELU()
        self.proj_out = nn.Conv2d(hidden, p3_channels, kernel_size=1)
        nn.init.zeros_(self.proj_out.weight)
        nn.init.zeros_(self.proj_out.bias)

    def forward(self, b2: Tensor) -> Tensor:
        rearranged = F.pixel_unshuffle(b2, downscale_factor=2)
        return self.proj_out(self.act(self.conv(rearranged)))


class MultiReceptiveFieldRefinement(nn.Module):
    """Spatial refinement block Phi arbitrating between local and wider-context cues."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        half = channels // 2
        self.proj_in = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=1),
            nn.GELU(),
        )
        self.dw_local = nn.Conv2d(channels, channels, kernel_size=5, padding=2, groups=channels)
        self.dw_wide = nn.Conv2d(
            channels, channels, kernel_size=7, padding=9, dilation=3, groups=channels
        )
        self.proj_local = nn.Conv2d(channels, half, kernel_size=1)
        self.proj_wide = nn.Conv2d(channels, half, kernel_size=1)
        self.spatial_attn = nn.Conv2d(2, 2, kernel_size=7, padding=3)
        self.mix = nn.Conv2d(half, channels, kernel_size=1)
        self.proj_out = nn.Conv2d(channels, channels, kernel_size=1)
        nn.init.zeros_(self.proj_out.weight)
        nn.init.zeros_(self.proj_out.bias)

    def forward(self, f_tilde: Tensor) -> Tensor:
        base = self.proj_in(f_tilde)
        local_feat = self.dw_local(base)
        wide_feat = self.dw_wide(local_feat)

        v_loc = self.proj_local(local_feat)
        v_wide = self.proj_wide(wide_feat)

        stacked = torch.cat((v_loc, v_wide), dim=1)
        desc = torch.cat(
            (stacked.mean(dim=1, keepdim=True), stacked.max(dim=1, keepdim=True).values),
            dim=1,
        )
        weights = torch.sigmoid(self.spatial_attn(desc))
        a_loc, a_wide = weights[:, :1], weights[:, 1:]

        mod = self.mix(a_loc * v_loc + a_wide * v_wide)
        return f_tilde + self.proj_out(base * mod)


class TinyObjectDetailPreservation(nn.Module):
    """High-resolution P2 branch, P3 return path, shallow residual, and spatial refinement."""

    def __init__(
        self,
        p2_in_channels: int,
        p3_channels: int,
        p2_out_channels: Optional[int] = None,
        p2_fusion_block: Optional[nn.Module] = None,
        p3_return_fusion_block: Optional[nn.Module] = None,
    ) -> None:
        super().__init__()
        p2_out = p2_out_channels or (p3_channels // 2)

        self.p2_lateral = nn.Sequential(
            nn.Conv2d(p2_in_channels, p3_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(p3_channels),
            nn.SiLU(inplace=True),
        )
        self.p2_fusion = p2_fusion_block or nn.Sequential(
            nn.Conv2d(p3_channels * 2, p2_out, kernel_size=1, bias=False),
            nn.BatchNorm2d(p2_out),
            nn.SiLU(inplace=True),
        )
        self.p2_downsample = nn.Sequential(
            nn.Conv2d(p2_out, p3_channels, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(p3_channels),
            nn.SiLU(inplace=True),
        )
        self.p3_return_fusion = p3_return_fusion_block or nn.Sequential(
            nn.Conv2d(p3_channels * 2, p3_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(p3_channels),
            nn.SiLU(inplace=True),
        )
        self.shallow_residual = ShallowDetailResidual(p2_in_channels, p3_channels)
        self.spatial_refinement = MultiReceptiveFieldRefinement(p3_channels)

    def forward(self, b2: Tensor, f3: Tensor) -> Tuple[Tensor, Tensor]:
        """Produce high-resolution level T_2 and detail-refined P3 output T_3."""
        f3_up = F.interpolate(f3, scale_factor=2.0, mode="nearest")
        t2 = self.p2_fusion(torch.cat((f3_up, self.p2_lateral(b2)), dim=1))

        f3_ret = self.p3_return_fusion(torch.cat((self.p2_downsample(t2), f3), dim=1))
        f_tilde_3 = f3_ret + self.shallow_residual(b2)
        t3 = self.spatial_refinement(f_tilde_3)
        return t2, t3
