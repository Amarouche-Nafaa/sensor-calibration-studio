import torch

from temperature_calibration.models.hybrid import HybridResidualTCN


def test_ablation_modes_are_distinct_and_keep_forward_contract() -> None:
    torch.manual_seed(7)
    x = torch.zeros(4, 12, 3)
    x[:, :, 0] = 0.0  # standardized cheap channel: 20 degrees Celsius
    x[:, :, 2] = 1.0  # standardized physical baseline: 21 degrees Celsius

    physical_only = HybridResidualTCN(
        input_channels=3,
        hidden_channels=4,
        blocks=2,
        dilations=[1, 2],
        physical_channel=2,
        physical_mean_c=20.0,
        physical_std_c=1.0,
        use_state_space_observer=True,
        use_residual_tcn=False,
        cheap_channel=0,
        cheap_mean_c=20.0,
        cheap_std_c=1.0,
    )
    no_physics = HybridResidualTCN(
        input_channels=3,
        hidden_channels=4,
        blocks=2,
        dilations=[1, 2],
        physical_channel=2,
        physical_mean_c=20.0,
        physical_std_c=1.0,
        use_state_space_observer=False,
        use_residual_tcn=True,
        cheap_channel=0,
        cheap_mean_c=20.0,
        cheap_std_c=1.0,
    )
    hybrid = HybridResidualTCN(
        input_channels=3,
        hidden_channels=4,
        blocks=2,
        dilations=[1, 2],
        physical_channel=2,
        physical_mean_c=20.0,
        physical_std_c=1.0,
        use_state_space_observer=True,
        use_residual_tcn=True,
        cheap_channel=0,
        cheap_mean_c=20.0,
        cheap_std_c=1.0,
    )

    with torch.no_grad():
        physical_mean, physical_scale = physical_only(x)
        no_physics_mean, no_physics_scale = no_physics(x)
        hybrid_mean, hybrid_scale = hybrid(x)

    assert physical_mean.shape == no_physics_mean.shape == hybrid_mean.shape == (4,)
    assert physical_scale.shape == no_physics_scale.shape == hybrid_scale.shape == (4,)
    assert torch.allclose(physical_mean, torch.full((4,), 21.0))
    assert not torch.allclose(physical_mean, no_physics_mean)
    assert not torch.allclose(physical_mean, hybrid_mean)
    assert torch.all(physical_scale > 0)
    assert torch.all(no_physics_scale > 0)
    assert torch.all(hybrid_scale > 0)
