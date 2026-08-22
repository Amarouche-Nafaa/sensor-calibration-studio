from __future__ import annotations

import argparse

from temperature_calibration.simulation import SimulationConfig, generate_mock_sensor_data


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate development-only paired temperature-sensor data.")
    parser.add_argument("--output", default="data/raw/paired_sensor.csv")
    parser.add_argument("--runs", type=int, default=12)
    parser.add_argument("--duration-seconds", type=float, default=900.0)
    parser.add_argument("--reference-frequency-hz", type=float, default=2.0)
    parser.add_argument("--cheap-frequency-hz", type=float, default=1.0)
    parser.add_argument("--cheap-time-constant-seconds", type=float, default=8.0)
    parser.add_argument("--cheap-transport-delay-seconds", type=float, default=0.5)
    parser.add_argument("--cheap-noise-std-c", type=float, default=0.16)
    parser.add_argument("--cheap-resolution-c", type=float, default=0.1)
    parser.add_argument("--cheap-bias-c", type=float, default=1.5)
    parser.add_argument("--cheap-gain-error", type=float, default=0.012)
    parser.add_argument("--cheap-drift-c-per-hour", type=float, default=0.08)
    parser.add_argument("--profile", choices=["steps", "ramps", "mixed", "random_walk"], default="mixed")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--enable-faults", action="store_true")
    args = parser.parse_args()
    config = SimulationConfig(
        seed=args.seed,
        number_of_runs=args.runs,
        duration_seconds=args.duration_seconds,
        reference_frequency_hz=args.reference_frequency_hz,
        cheap_frequency_hz=args.cheap_frequency_hz,
        cheap_time_constant_seconds=args.cheap_time_constant_seconds,
        cheap_transport_delay_seconds=args.cheap_transport_delay_seconds,
        cheap_noise_std_c=args.cheap_noise_std_c,
        cheap_resolution_c=args.cheap_resolution_c,
        cheap_bias_c=args.cheap_bias_c,
        cheap_gain_error=args.cheap_gain_error,
        cheap_drift_c_per_hour=args.cheap_drift_c_per_hour,
        profile=args.profile,
        enable_faults=args.enable_faults,
        output_path=args.output,
    )
    frame = generate_mock_sensor_data(config)
    print(f"Generated {len(frame):,} rows across {frame['run_id'].nunique()} runs at {args.output}")
    print(frame.head(3).to_string(index=False))


if __name__ == "__main__":
    main()
