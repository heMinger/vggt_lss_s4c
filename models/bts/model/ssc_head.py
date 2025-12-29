import torch
from torch import nn
import torch.nn.functional as F


class _ConvBlock3d(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv3d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm3d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv3d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm3d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class _DownBlock3d(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.pool = nn.MaxPool3d(kernel_size=2, stride=2)
        self.block = _ConvBlock3d(in_channels, out_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pool(x)
        return self.block(x)


class _UpBlock3d(nn.Module):
    def __init__(self, in_channels: int, skip_channels: int, out_channels: int):
        super().__init__()
        self.block = _ConvBlock3d(in_channels + skip_channels, out_channels)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, size=skip.shape[-3:], mode="trilinear", align_corners=False)
        x = torch.cat([x, skip], dim=1)
        return self.block(x)


class SSCHead(nn.Module):
    """Simple 3D U-Net head for explicit SSC.

    Input/Output voxel layout matches this repo's LSS volume:
      - input:  (B, C, X, Y, Z)
      - output: (B, *, X, Y, Z)

    Internally, we permute to Conv3d layout (B, C, D, H, W) = (B, C, Z, Y, X).
    """

    def __init__(
        self,
        in_channels: int,
        num_classes: int,
        base_channels: int = 32,
        out_density_channels: int = 1,
    ):
        super().__init__()
        self.in_channels = int(in_channels)
        self.num_classes = int(num_classes)
        self.base_channels = int(base_channels)

        c1 = base_channels
        c2 = base_channels * 2
        c3 = base_channels * 4

        self.in_block = _ConvBlock3d(self.in_channels, c1)
        self.down1 = _DownBlock3d(c1, c2)
        self.down2 = _DownBlock3d(c2, c3)

        self.up1 = _UpBlock3d(c3, c2, c2)
        self.up2 = _UpBlock3d(c2, c1, c1)

        self.out_density = nn.Conv3d(c1, out_density_channels, kernel_size=1)
        self.out_sem = nn.Conv3d(c1, self.num_classes, kernel_size=1)

    @staticmethod
    def _to_conv3d_layout(x: torch.Tensor) -> torch.Tensor:
        # (B, C, X, Y, Z) -> (B, C, Z, Y, X)
        return x.permute(0, 1, 4, 3, 2).contiguous()

    @staticmethod
    def _from_conv3d_layout(x: torch.Tensor) -> torch.Tensor:
        # (B, C, Z, Y, X) -> (B, C, X, Y, Z)
        return x.permute(0, 1, 4, 3, 2).contiguous()

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = self._to_conv3d_layout(x)

        x1 = self.in_block(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)

        x = self.up1(x3, x2)
        x = self.up2(x, x1)

        density_logits = self.out_density(x)
        sem_logits = self.out_sem(x)

        return self._from_conv3d_layout(density_logits), self._from_conv3d_layout(sem_logits)
