# ============================================================
# SECTION 8: CONDITIONAL U-NET FOR DDPM
# ============================================================

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class SinusoidalTimeEmbedding(nn.Module):

    def __init__(self, dimension):
        super().__init__()
        self.dimension = dimension

    def forward(self, timesteps):

        half_dim = self.dimension // 2

        frequencies = torch.exp(
            -math.log(10000)
            * torch.arange(
                half_dim,
                device=timesteps.device,
                dtype=torch.float32
            )
            / max(half_dim - 1, 1)
        )

        angles = timesteps.float().unsqueeze(1) * frequencies.unsqueeze(0)

        embedding = torch.cat(
            [torch.sin(angles), torch.cos(angles)],
            dim=1
        )

        return embedding


class ResBlock(nn.Module):

    def __init__(self, in_channels, out_channels, time_dim):
        super().__init__()

        self.norm1 = nn.GroupNorm(8, in_channels)
        self.conv1 = nn.Conv2d(
            in_channels, out_channels, kernel_size=3, padding=1
        )

        self.time_projection = nn.Linear(time_dim, out_channels)

        self.norm2 = nn.GroupNorm(8, out_channels)
        self.conv2 = nn.Conv2d(
            out_channels, out_channels, kernel_size=3, padding=1
        )

        self.skip = (
            nn.Conv2d(in_channels, out_channels, kernel_size=1)
            if in_channels != out_channels
            else nn.Identity()
        )

    def forward(self, x, time_embedding):

        residual = self.skip(x)

        x = self.norm1(x)
        x = F.silu(x)
        x = self.conv1(x)

        time_features = self.time_projection(
            F.silu(time_embedding)
        )

        x = x + time_features[:, :, None, None]

        x = self.norm2(x)
        x = F.silu(x)
        x = self.conv2(x)

        return x + residual


class ConditionalUNet(nn.Module):

    def __init__(
        self,
        condition_channels=7,
        target_channels=1,
        base_channels=32
    ):
        super().__init__()

        self.time_dim = base_channels * 4

        self.time_embedding = nn.Sequential(
            SinusoidalTimeEmbedding(base_channels),
            nn.Linear(base_channels, self.time_dim),
            nn.SiLU(),
            nn.Linear(self.time_dim, self.time_dim)
        )

        # Noisy target (1) + condition (7) = 8 input channels.
        self.input_conv = nn.Conv2d(
            condition_channels + target_channels,
            base_channels,
            kernel_size=3,
            padding=1
        )

        # Encoder
        self.enc1 = ResBlock(
            base_channels, base_channels, self.time_dim
        )
        self.down1 = nn.Conv2d(
            base_channels, base_channels * 2, 4, 2, 1
        )

        self.enc2 = ResBlock(
            base_channels * 2, base_channels * 2, self.time_dim
        )
        self.down2 = nn.Conv2d(
            base_channels * 2, base_channels * 4, 4, 2, 1
        )

        self.enc3 = ResBlock(
            base_channels * 4, base_channels * 4, self.time_dim
        )
        self.down3 = nn.Conv2d(
            base_channels * 4, base_channels * 8, 4, 2, 1
        )

        # Bottleneck
        self.mid1 = ResBlock(
            base_channels * 8, base_channels * 8, self.time_dim
        )
        self.mid2 = ResBlock(
            base_channels * 8, base_channels * 8, self.time_dim
        )

        # Decoder
        self.up3 = nn.ConvTranspose2d(
            base_channels * 8, base_channels * 4, 4, 2, 1
        )
        self.dec3 = ResBlock(
            base_channels * 8, base_channels * 4, self.time_dim
        )

        self.up2 = nn.ConvTranspose2d(
            base_channels * 4, base_channels * 2, 4, 2, 1
        )
        self.dec2 = ResBlock(
            base_channels * 4, base_channels * 2, self.time_dim
        )

        self.up1 = nn.ConvTranspose2d(
            base_channels * 2, base_channels, 4, 2, 1
        )
        self.dec1 = ResBlock(
            base_channels * 2, base_channels, self.time_dim
        )

        self.output_norm = nn.GroupNorm(8, base_channels)
        self.output_conv = nn.Conv2d(
            base_channels, target_channels, kernel_size=3, padding=1
        )

    def forward(self, noisy_target, condition, timesteps):

        time_embedding = self.time_embedding(timesteps)

        x = torch.cat(
            [noisy_target, condition],
            dim=1
        )

        x = self.input_conv(x)

        # Encoder
        e1 = self.enc1(x, time_embedding)

        e2 = self.down1(e1)
        e2 = self.enc2(e2, time_embedding)

        e3 = self.down2(e2)
        e3 = self.enc3(e3, time_embedding)

        x = self.down3(e3)

        # Bottleneck
        x = self.mid1(x, time_embedding)
        x = self.mid2(x, time_embedding)

        # Decoder with skip connections
        x = self.up3(x)
        x = torch.cat([x, e3], dim=1)
        x = self.dec3(x, time_embedding)

        x = self.up2(x)
        x = torch.cat([x, e2], dim=1)
        x = self.dec2(x, time_embedding)

        x = self.up1(x)
        x = torch.cat([x, e1], dim=1)
        x = self.dec1(x, time_embedding)

        x = self.output_norm(x)
        x = F.silu(x)

        return self.output_conv(x)


