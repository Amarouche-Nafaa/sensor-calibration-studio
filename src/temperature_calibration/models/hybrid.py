from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from temperature_calibration.models.tcn import ProbabilisticTCN


class HybridResidualTCN(nn.Module):
    """Physical baseline plus causal TCN residual with uncertainty output.

    The two branch switches are used for controlled ablation experiments:

    * ``use_state_space_observer=True`` uses the standardized physical-baseline
      feature as the model baseline.
    * ``use_state_space_observer=False`` uses the raw cheap-sensor feature as
      the baseline and masks the physical-baseline feature before the TCN, so
      the no-physics ablation cannot use that feature indirectly.
    * ``use_residual_tcn=False`` disables the residual branch and returns only
      the selected baseline with a learned positive uncertainty scale.

    The forward method always returns ``(mean, scale)`` so training,
    monitoring, evaluation, and prediction remain compatible.
    """

    def __init__(
        self,
        input_channels: int,
        hidden_channels: int = 32,
        blocks: int = 4,
        kernel_size: int = 3,
        dilations: list[int] | None = None,
        dropout: float = 0.1,
        residual_limit_c: float = 10.0,
        physical_channel: int | None = None,
        physical_mean_c: float = 0.0,
        physical_std_c: float = 1.0,
        use_state_space_observer: bool = True,
        use_residual_tcn: bool = True,
        cheap_channel: int = 0,
        cheap_mean_c: float = 0.0,
        cheap_std_c: float = 1.0,
    ) -> None:
        super().__init__()
        self.physical_channel = physical_channel
        self.cheap_channel = int(cheap_channel)
        self.residual_limit_c = float(residual_limit_c)
        self.physical_mean_c = float(physical_mean_c)
        self.physical_std_c = float(max(abs(physical_std_c), 1e-8))
        self.cheap_mean_c = float(cheap_mean_c)
        self.cheap_std_c = float(max(abs(cheap_std_c), 1e-8))
        self.use_state_space_observer = bool(use_state_space_observer)
        self.use_residual_tcn = bool(use_residual_tcn)

        if self.use_residual_tcn:
            self.tcn: ProbabilisticTCN | None = ProbabilisticTCN(
                input_channels=input_channels,
                hidden_channels=hidden_channels,
                blocks=blocks,
                kernel_size=kernel_size,
                dilations=dilations,
                dropout=dropout,
            )
            self.fixed_scale_raw: nn.Parameter | None = None
        else:
            self.tcn = None
            # This parameter lets physical-only mode learn an uncertainty
            # scale even though its mean has no neural residual branch.
            self.fixed_scale_raw = nn.Parameter(torch.tensor(0.0))

    def _baseline(self, x: torch.Tensor) -> torch.Tensor:
        if self.use_state_space_observer and self.physical_channel is not None:
            baseline = x[:, -1, self.physical_channel]
            return baseline * self.physical_std_c + self.physical_mean_c

        # Backward-compatible fallback for generic callers that construct the
        # model without a physical-baseline feature. The training CLI rejects
        # this configuration because a real physical-only run needs the
        # state-space feature created by build_dataset.py.
        if self.use_state_space_observer and self.physical_channel is None:
            baseline = x[:, -1, self.cheap_channel]
            return baseline * self.cheap_std_c + self.cheap_mean_c

        if not 0 <= self.cheap_channel < x.shape[-1]:
            raise ValueError(
                f"cheap_channel={self.cheap_channel} is outside input feature range"
            )
        baseline = x[:, -1, self.cheap_channel]
        return baseline * self.cheap_std_c + self.cheap_mean_c

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if x.ndim != 3:
            raise ValueError("Expected x with shape [batch, time, features]")

        baseline = self._baseline(x)

        if not self.use_residual_tcn:
            if self.fixed_scale_raw is None:  # pragma: no cover - defensive guard
                raise RuntimeError("Missing fixed uncertainty parameter")
            scale = F.softplus(self.fixed_scale_raw).expand_as(baseline) + 1e-4
            return baseline, scale

        if self.tcn is None:  # pragma: no cover - defensive guard
            raise RuntimeError("Residual TCN is enabled but was not constructed")

        tcn_input = x
        # In the no-physics ablation, hide the state-space feature from the
        # residual network. Zero is the training-standardized mean.
        if not self.use_state_space_observer and self.physical_channel is not None:
            tcn_input = x.clone()
            tcn_input[:, :, self.physical_channel] = 0.0

        raw_mean, scale = self.tcn(tcn_input)
        correction = self.residual_limit_c * torch.tanh(
            raw_mean / max(self.residual_limit_c, 1e-6)
        )
        return baseline + correction, scale


@dataclass
class EnsemblePrediction:
    mean: np.ndarray
    aleatoric_scale: np.ndarray
    epistemic_scale: np.ndarray


def enable_dropout(model: nn.Module) -> None:
    """Enable dropout while retaining evaluation behavior for all other layers."""
    for module in model.modules():
        if isinstance(module, nn.Dropout):
            module.train()


def mc_dropout_predict(
    model: HybridResidualTCN,
    x: np.ndarray,
    samples: int = 20,
    device: str = "cpu",
) -> EnsemblePrediction:
    if samples < 2:
        raise ValueError("samples must be >= 2")
    model = model.to(device)
    model.eval()
    enable_dropout(model)
    tensor = torch.as_tensor(x, dtype=torch.float32, device=device)
    means: list[np.ndarray] = []
    scales: list[np.ndarray] = []
    with torch.no_grad():
        for _ in range(samples):
            mean, scale = model(tensor)
            means.append(mean.cpu().numpy())
            scales.append(scale.cpu().numpy())
    mean_stack = np.stack(means)
    scale_stack = np.stack(scales)
    return EnsemblePrediction(
        mean=mean_stack.mean(axis=0),
        aleatoric_scale=scale_stack.mean(axis=0),
        epistemic_scale=mean_stack.std(axis=0),
    )
