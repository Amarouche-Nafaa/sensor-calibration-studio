from __future__ import annotations

import argparse
from pathlib import Path
import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()

    frame = pd.read_csv(args.input)
    frame['timestamp'] = pd.to_datetime(frame['timestamp'], utc=True)
    hour = frame['timestamp'].dt.hour + frame['timestamp'].dt.minute / 60.0
    phase = 2.0 * 3.141592653589793 * hour / 24.0
    frame['time_of_day_sin'] = phase.map(__import__('math').sin)
    frame['time_of_day_cos'] = phase.map(__import__('math').cos)
    frame['is_night'] = ((hour < 6.0) | (hour >= 22.0)).astype(float)
    frame['is_day'] = ((hour >= 8.0) & (hour < 18.0)).astype(float)
    frame['is_evening'] = ((hour >= 18.0) & (hour < 22.0)).astype(float)
    frame = frame.sort_values(['run_id', 'timestamp']).reset_index(drop=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    frame['timestamp'] = frame['timestamp'].dt.strftime('%Y-%m-%dT%H:%M:%S%z')
    frame.to_csv(args.output, index=False)
    print({'rows': len(frame), 'columns': list(frame.columns), 'runs': frame['run_id'].nunique()})


if __name__ == '__main__':
    main()
