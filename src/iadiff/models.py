# src/iadiff/models.py
from __future__ import annotations
from typing import Sequence, Callable, Optional, Tuple
import math

import torch
from torch import nn
import torch.nn.functional as F


def default_init(scale: float = 1e-2):
    def init_fn(m):
        if isinstance(m, (nn.Conv3d, nn.Linear)):
            nn.init.normal_(m.weight, mean=0.0, std=scale)
            if m.bias is not None:
                nn.init.zeros_(m.bias)

    return init_fn


class SinusoidalPosEmb(nn.Module):
    """Sinusoidal positional embedding for timesteps."""

    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, timesteps: torch.Tensor) -> torch.Tensor:
        """
        timesteps: (B,) int or float tensor
        returns: (B, dim)
        """
        half = self.dim // 2
        emb = math.log(10000) / (half - 1)
        emb = torch.exp(torch.arange(half, device=timesteps.device) * -emb)
        emb = timesteps[:, None].float() * emb[None, :]
        emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=-1)
        if self.dim % 2 == 1:  # pad if odd
            emb = F.pad(emb, (0, 1))
        return emb


class ResidualBlock3D(nn.Module):
    """
    Residual block with GroupNorm and SiLU, plus optional timestep conditioning.
    """

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        time_emb_dim: Optional[int] = None,
        groups: int = 8,
    ):
        super().__init__()
        self.time_emb_dim = time_emb_dim
        self.norm1 = nn.GroupNorm(num_groups=groups, num_channels=in_ch, eps=1e-6)
        self.act1 = nn.SiLU()
        self.conv1 = nn.Conv3d(in_ch, out_ch, kernel_size=3, padding=1)

        self.norm2 = nn.GroupNorm(num_groups=groups, num_channels=out_ch, eps=1e-6)
        self.act2 = nn.SiLU()
        self.conv2 = nn.Conv3d(out_ch, out_ch, kernel_size=3, padding=1)

        # optional 1x1 to match channels
        if in_ch != out_ch:
            self.nin_shortcut = nn.Conv3d(in_ch, out_ch, kernel_size=1)
        else:
            self.nin_shortcut = nn.Identity()

        if time_emb_dim is not None:
            self.time_mlp = nn.Sequential(
                nn.SiLU(),
                nn.Linear(time_emb_dim, out_ch),
            )
        else:
            self.time_mlp = None

        # initialize
        self.apply(default_init())

    def forward(self, x: torch.Tensor, t_emb: Optional[torch.Tensor] = None) -> torch.Tensor:
        h = self.norm1(x)
        h = self.act1(h)
        h = self.conv1(h)

        if self.time_mlp is not None and t_emb is not None:
            # t_emb: (B, time_emb_dim)
            t_out = self.time_mlp(t_emb)
            # expand to (B, C, 1, 1, 1)
            h = h + t_out[..., None, None, None]

        h = self.norm2(h)
        h = self.act2(h)
        h = self.conv2(h)

        return h + self.nin_shortcut(x)


class Downsample3D(nn.Module):
    """Downsample by factor 2 using strided conv."""

    def __init__(self, channels: int):
        super().__init__()
        self.op = nn.Conv3d(channels, channels, kernel_size=3, stride=2, padding=1)
        self.apply(default_init())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.op(x)


class Upsample3D(nn.Module):
    """Upsample by factor 2 using nearest + conv."""

    def __init__(self, channels: int):
        super().__init__()
        self.op = nn.Conv3d(channels, channels, kernel_size=3, padding=1)
        self.apply(default_init())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, scale_factor=2.0, mode="nearest")
        return self.op(x)


class UNet3D(nn.Module):
    """
    3D U-Net with timestep conditioning. Designed to predict noise for DDPM.
    Args:
        in_channels: number of input channels (e.g. 1)
        base_channels: base channel count (e.g. 64)
        channel_mults: sequence of multipliers per resolution level (e.g. [1,2,4,8])
        num_res_blocks: number of residual blocks per stage
        time_emb_dim: dimension of time embedding (if None computed as base_channels*4)
    """

    def __init__(
        self,
        in_channels: int = 1,
        base_channels: int = 64,
        channel_mults: Sequence[int] = (1, 2, 4, 8),
        num_res_blocks: int = 2,
        time_emb_dim: Optional[int] = None,
    ):
        super().__init__()

        if time_emb_dim is None:
            time_emb_dim = base_channels * 4

        self.time_mlp = nn.Sequential(
            SinusoidalPosEmb(base_channels),
            nn.Linear(base_channels, time_emb_dim),
            nn.SiLU(),
            nn.Linear(time_emb_dim, time_emb_dim),
        )

        # input conv
        self.init_conv = nn.Conv3d(in_channels, base_channels, kernel_size=3, padding=1)

        # down blocks
        self.downs = nn.ModuleList()
        in_ch = base_channels
        self.skip_channels: list[int] = []
        for mult in channel_mults:
            out_ch = base_channels * mult
            blocks = nn.ModuleList(
                [ResidualBlock3D(in_ch if i == 0 else out_ch, out_ch, time_emb_dim) for i in range(num_res_blocks)]
            )
            self.downs.append(nn.ModuleDict({"blocks": blocks}))
            self.skip_channels.append(out_ch)
            in_ch = out_ch
            # add downsample except for last level
            if mult != channel_mults[-1]:
                self.downs[-1]["downsample"] = Downsample3D(out_ch)

        # middle (bottleneck)
        self.mid_blocks = nn.ModuleList(
            [ResidualBlock3D(in_ch, in_ch, time_emb_dim), ResidualBlock3D(in_ch, in_ch, time_emb_dim)]
        )

        # up blocks
        self.ups = nn.ModuleList()
        for mult in reversed(channel_mults):
            out_ch = base_channels * mult
            blocks = nn.ModuleList([ResidualBlock3D(in_ch + out_ch, out_ch, time_emb_dim) for _ in range(num_res_blocks)])
            up = nn.ModuleDict({"upsample": Upsample3D(in_ch), "blocks": blocks})
            self.ups.append(up)
            in_ch = out_ch

        # final convs
        self.final_norm = nn.GroupNorm(num_groups=8, num_channels=in_ch, eps=1e-6)
        self.final_act = nn.SiLU()
        self.final_conv = nn.Conv3d(in_ch, in_channels, kernel_size=3, padding=1)

        # initialize
        self.apply(default_init())

    def forward(self, x: torch.Tensor, timesteps: torch.Tensor) -> torch.Tensor:
        """
        x: (B, C, D, H, W), values typically in [-1, 1] or [0,1] depending on training
        timesteps: (B,) int tensor of timesteps
        returns: (B, C, D, H, W) predicted noise
        """
        # time embedding
        t_emb = self.time_mlp(timesteps)

        # input
        h = self.init_conv(x)
        skips: list[torch.Tensor] = []

        # down path
        for level in self.downs:
            for block in level["blocks"]:
                h = block(h, t_emb)
            skips.append(h)
            if "downsample" in level:
                h = level["downsample"](h)

        # middle
        for block in self.mid_blocks:
            h = block(h, t_emb)

        # up path
        for i, level in enumerate(self.ups):
            # upsample
            h = level["upsample"](h)
            # concatenate with corresponding skip
            skip = skips[-(i + 1)]
            # if shapes mismatch due to odd sizes, center-crop the skip to h's shape
            if skip.shape[2:] != h.shape[2:]:
                skip = self._center_crop(skip, h.shape[2:])
            h = torch.cat([h, skip], dim=1)
            for block in level["blocks"]:
                h = block(h, t_emb)

        # final
        h = self.final_norm(h)
        h = self.final_act(h)
        out = self.final_conv(h)  # predict noise
        return out

    @staticmethod
    def _center_crop(feat: torch.Tensor, new_spatial: Tuple[int, int, int]) -> torch.Tensor:
        """
        Center-crop 3D feature map to new_spatial (D,H,W)
        """
        _, _, d, h, w = feat.shape
        nd, nh, nw = new_spatial
        sd = (d - nd) // 2
        sh = (h - nh) // 2
        sw = (w - nw) // 2
        return feat[..., sd : sd + nd, sh : sh + nh, sw : sw + nw]
