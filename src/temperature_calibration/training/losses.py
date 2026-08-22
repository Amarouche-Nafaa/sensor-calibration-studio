from __future__ import annotations

import torch
from torch import nn


class StudentTLoss(nn.Module):
    def __init__(self, degrees_of_freedom: float = 5.0) -> None:
        super().__init__()
        if degrees_of_freedom <= 2:
            raise ValueError("degrees_of_freedom must be > 2")
        self.df = float(degrees_of_freedom)

    def forward(self, mean: torch.Tensor, scale: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        scale = torch.clamp(scale, min=1e-5)
        z2 = ((target - mean) / scale) ** 2
        constant = (
            torch.lgamma(torch.tensor((self.df + 1.0) / 2.0, device=mean.device))
            - torch.lgamma(torch.tensor(self.df / 2.0, device=mean.device))
            - 0.5 * torch.log(torch.tensor(self.df, device=mean.device) * torch.pi)
        )
        nll = -constant + torch.log(scale) + 0.5 * (self.df + 1.0) * torch.log1p(z2 / self.df)
        return nll.mean()


def robust_calibration_loss(
    mean: torch.Tensor,
    scale: torch.Tensor,
    target: torch.Tensor,
    previous_mean: torch.Tensor | None = None,
    previous_target: torch.Tensor | None = None,
    dynamic_weight: float = 0.1,
    huber_delta: float = 1.0,
) -> torch.Tensor:
    nll = StudentTLoss()(mean, scale, target)
    huber = nn.functional.huber_loss(mean, target, delta=huber_delta)
    total = nll + huber
    if previous_mean is not None and previous_target is not None and dynamic_weight > 0:
        dynamic = nn.functional.smooth_l1_loss(mean - previous_mean, target - previous_target)
        total = total + dynamic_weight * dynamic
    return total
