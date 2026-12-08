import math

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils import weight_norm


class ResidualBlock(nn.Module):
    """Three residual units with paired dilated and ordinary convolutions."""

    def __init__(self, channels, kernel_size, dilations, negative_slope):
        super().__init__()
        self.negative_slope = negative_slope
        self.units = nn.ModuleList()
        for dilation in dilations:
            self.units.append(
                nn.ModuleList(
                    [
                        weight_norm(
                            nn.Conv1d(
                                channels, channels, kernel_size, dilation=dilation,
                                padding=(kernel_size - 1) * dilation // 2,
                            )
                        ),
                        weight_norm(
                            nn.Conv1d(
                                channels, channels, kernel_size,
                                padding=(kernel_size - 1) // 2,
                            )
                        ),
                    ]
                )
            )

    def forward(self, x):
        for dilated, ordinary in self.units:
            residual = dilated(F.leaky_relu(x, self.negative_slope))
            residual = ordinary(F.leaky_relu(residual, self.negative_slope))
            x = x + residual
        return x


class HiFiGANGenerator(nn.Module):
    """HiFi-GAN V1 generator: [batch, mel channels, frames] -> waveform."""

    def __init__(
        self,
        n_mels=80,
        initial_channels=512,
        upsample_rates=(8, 8, 2, 2),
        upsample_kernels=(16, 16, 4, 4),
        resblock_kernels=(3, 7, 11),
        resblock_dilations=(1, 3, 5),
        hop_length=256,
        negative_slope=0.1,
    ):
        super().__init__()
        if not upsample_rates or len(upsample_rates) != len(upsample_kernels):
            raise ValueError("upsample rates and kernels must have equal nonzero lengths")
        if any(rate < 1 for rate in upsample_rates) or math.prod(upsample_rates) != hop_length:
            raise ValueError("product of positive upsample rates must equal hop_length")
        if any(k < r or (k - r) % 2 for k, r in zip(upsample_kernels, upsample_rates)):
            raise ValueError("upsample kernels must be at least the stride with even difference")
        if not resblock_kernels or any(k < 1 or k % 2 == 0 for k in resblock_kernels):
            raise ValueError("residual kernels must be positive odd integers")
        if not resblock_dilations or any(d < 1 for d in resblock_dilations):
            raise ValueError("residual dilations must be positive")
        if initial_channels < 2 ** len(upsample_rates) or initial_channels % 2 ** len(upsample_rates):
            raise ValueError("initial_channels must be divisible by 2 per upsample stage")

        self.n_mels = n_mels
        self.negative_slope = negative_slope
        self.input_conv = weight_norm(nn.Conv1d(n_mels, initial_channels, 7, padding=3))
        self.upsamples = nn.ModuleList()
        self.mrf = nn.ModuleList()
        channels = initial_channels
        for rate, kernel in zip(upsample_rates, upsample_kernels):
            self.upsamples.append(
                weight_norm(
                    nn.ConvTranspose1d(
                        channels, channels // 2, kernel, stride=rate, padding=(kernel - rate) // 2
                    )
                )
            )
            channels //= 2
            self.mrf.append(
                nn.ModuleList(
                    ResidualBlock(channels, k, resblock_dilations, negative_slope)
                    for k in resblock_kernels
                )
            )
        self.output_conv = weight_norm(nn.Conv1d(channels, 1, 7, padding=3))

    def forward(self, mel):
        if mel.ndim != 3 or mel.shape[1] != self.n_mels or mel.shape[-1] == 0:
            raise ValueError("mel must have shape [batch, n_mels, positive frames]")
        x = self.input_conv(mel)
        for upsample, blocks in zip(self.upsamples, self.mrf):
            x = upsample(F.leaky_relu(x, self.negative_slope))
            x = torch.stack([block(x) for block in blocks], dim=0).sum(dim=0)
        return torch.tanh(self.output_conv(F.leaky_relu(x, self.negative_slope)))
