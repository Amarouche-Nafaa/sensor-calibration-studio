from __future__ import annotations

import torch
from torch import nn


class CausalConv1d(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, dilation: int = 1) -> None:
        super().__init__()
        self.left_padding = (kernel_size - 1) * dilation
        self.conv = nn.Conv1d(
            in_channels, out_channels, kernel_size, padding=self.left_padding, dilation=dilation
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.conv(x)
        return y[..., : x.shape[-1]]


class TCNResidualBlock(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        dilation: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.conv1 = CausalConv1d(in_channels, out_channels, kernel_size, dilation)
        self.conv2 = CausalConv1d(out_channels, out_channels, kernel_size, dilation)
        self.norm1 = nn.GroupNorm(1, out_channels)
        self.norm2 = nn.GroupNorm(1, out_channels)
        self.act = nn.GELU()
        self.dropout = nn.Dropout(dropout)
        self.skip = nn.Conv1d(in_channels, out_channels, 1) if in_channels != out_channels else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.skip(x)
        y = self.conv1(x)
        y = self.dropout(self.act(self.norm1(y)))
        y = self.conv2(y)
        y = self.dropout(self.act(self.norm2(y)))
        return y + residual


class ProbabilisticTCN(nn.Module):
    """Causal TCN mapping [batch,time,features] to mean and scale at final time."""

    def __init__(
        self,
        input_channels: int,
        hidden_channels: int = 32,
        blocks: int = 4,
        kernel_size: int = 3,
        dilations: list[int] | None = None,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        dilations = dilations or [2**i for i in range(blocks)]
        if len(dilations) != blocks:
            raise ValueError("dilations must have one entry per block")
        layers: list[nn.Module] = []
        in_channels = input_channels
        for dilation in dilations:
            layers.append(TCNResidualBlock(in_channels, hidden_channels, kernel_size, dilation, dropout))
            in_channels = hidden_channels
        self.network = nn.Sequential(*layers)
        self.head = nn.Sequential(
            nn.Linear(hidden_channels, hidden_channels),
            nn.GELU(),
            nn.Linear(hidden_channels, 2),
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if x.ndim != 3:
            raise ValueError("Expected x with shape [batch, time, features]")
        y = self.network(x.transpose(1, 2)).transpose(1, 2)
        raw = self.head(y[:, -1])
        mean = raw[:, 0]
        scale = torch.nn.functional.softplus(raw[:, 1]) + 1e-4
        return mean, scale
