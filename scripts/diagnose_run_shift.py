from __future__ import annotations

import argparse
from pathlib import Path
import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', type=Path, required=True)
    args = parser.parse_args()
    df = pd.read_csv(args.input, parse_dates=['timestamp'])
    summary = df.groupby('run_id', sort=True).agg(
        n=('run_id','size'),
        cheap_mean=('cheap_temperature_c','mean'),
        cheap_min=('cheap_temperature_c','min'),
        cheap_max=('cheap_temperature_c','max'),
        reference_mean=('reference_temperature_c','mean'),
        reference_min=('reference_temperature_c','min'),
        reference_max=('reference_temperature_c','max'),
        start=('timestamp','min'),
        end=('timestamp','max'),
    )
    summary['cheap_bias_mean_c'] = summary['cheap_mean'] - summary['reference_mean']
    print(summary.to_string())
    print('\nGLOBAL')
    print(df[['cheap_temperature_c','reference_temperature_c']].describe().to_string())


if __name__ == '__main__':
    main()

