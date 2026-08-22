from __future__ import annotations

import argparse
import copy
import json
import subprocess
import sys
import time
from pathlib import Path

import yaml


CANDIDATES = [
    dict(name='np_optimized_holdout45', mode='no_physics', input_kind='time', lookback=1200.0, channels=32, blocks=4, dropout=0.10, lr=0.0005, split_seed=45, seed=42),
    dict(name='hybrid_optimized_holdout45', mode='hybrid', input_kind='time', lookback=1200.0, channels=32, blocks=4, dropout=0.10, lr=0.0005, split_seed=45, seed=42),
]


def run(cmd: list[str], cwd: Path, log: Path) -> int:
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open('w', encoding='utf-8') as fh:
        proc = subprocess.run(cmd, cwd=cwd, stdout=fh, stderr=subprocess.STDOUT, text=True)
    return proc.returncode


def metric(path: Path, split: str) -> dict:
    data = json.loads((path / 'metrics.json').read_text(encoding='utf-8'))
    reg = data.get('regression', {})
    interval = data.get('interval', {})
    return {
        'split': split,
        'n': data.get('n_predictions', reg.get('n')),
        'mae_c': reg.get('mae_c'),
        'rmse_c': reg.get('rmse_c'),
        'bias_c': reg.get('bias_c'),
        'p95_abs_error_c': reg.get('p95_abs_error_c'),
        'interval_coverage': interval.get('coverage'),
        'interval_width_c': interval.get('mean_width_c'),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--project', type=Path, required=True)
    parser.add_argument('--base-config', type=Path, required=True)
    parser.add_argument('--base-input', type=Path, required=True)
    parser.add_argument('--time-input', type=Path, required=True)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--epochs', type=int, default=80)
    parser.add_argument('--patience', type=int, default=12)
    args = parser.parse_args()

    project = args.project.resolve()
    base_cfg = yaml.safe_load(args.base_config.read_text(encoding='utf-8'))
    results_path = args.root / 'results.jsonl'
    args.root.mkdir(parents=True, exist_ok=True)
    py = sys.executable

    for candidate in CANDIDATES:
        name = candidate['name']
        work = args.root / name
        cfg_path = work / 'config.yaml'
        input_base = (args.base_input if candidate['input_kind'] == 'base' else args.time_input).resolve()
        dataset_base = work / f'{name}.npz'
        dataset_dir = work / f'{name}_files'
        model_dir = work / 'model'
        monitor_dir = work / 'monitor'
        val_dir = work / 'eval_validation'
        test_dir = work / 'eval_test'
        work.mkdir(parents=True, exist_ok=True)

        cfg = copy.deepcopy(base_cfg)
        cfg.setdefault('data', {})['lookback_seconds'] = float(candidate['lookback'])
        cfg['data']['extra_numeric_columns'] = ([] if candidate['input_kind'] == 'base' else [
            'time_of_day_sin', 'time_of_day_cos', 'is_night', 'is_day', 'is_evening'
        ])
        cfg.setdefault('model', {}).update({
            'tcn_channels': int(candidate['channels']),
            'tcn_blocks': int(candidate['blocks']),
            'tcn_dropout': float(candidate['dropout']),
        })
        cfg.setdefault('project', {})['seed'] = int(candidate.get('split_seed', 42))
        cfg.setdefault('training', {}).update({
            'epochs': int(args.epochs),
            'patience': int(args.patience),
            'learning_rate': float(candidate['lr']),
            'seed': int(candidate.get('seed', 42)),
        })
        cfg['ex_real005'] = {
            'mode': candidate['mode'],
            'allowed_modes': ['hybrid', 'no_physics'],
            'use_state_space_observer': candidate['mode'] == 'hybrid',
            'use_residual_tcn': True,
            'use_physics_loss': False,
            'keep_same_split': True,
            'keep_same_random_seed': True,
        }
        cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding='utf-8')

        record = {'candidate': candidate, 'config': str(cfg_path), 'started_at': time.time()}
        stages = [
            ('build', [py, 'scripts/build_dataset.py', '--input', str(input_base), '--config', str(cfg_path), '--output', str(dataset_base)]),
            ('train', [py, 'scripts/train_hybrid.py', '--input', str(dataset_base), '--config', str(cfg_path), '--output', str(model_dir)]),
            ('monitor', [py, 'scripts/calibrate_monitor.py', '--input', str(dataset_base), '--model', str(model_dir), '--config', str(cfg_path), '--output', str(monitor_dir)]),
            ('validation', [py, 'scripts/evaluate.py', '--input', str(dataset_base), '--model', str(model_dir), '--config', str(cfg_path), '--output', str(val_dir), '--split', 'validation']),
            ('test', [py, 'scripts/evaluate.py', '--input', str(dataset_base), '--model', str(model_dir), '--config', str(cfg_path), '--output', str(test_dir), '--split', 'test']),
        ]
        failed = None
        for stage, cmd in stages:
            code = run(cmd, project, work / f'{stage}.log')
            record[f'{stage}_exit'] = code
            if code != 0:
                failed = stage
                break
        if failed is None:
            try:
                record['validation_metrics'] = metric(val_dir, 'validation')
                record['test_metrics'] = metric(test_dir, 'test')
            except Exception as exc:
                record['metric_error'] = repr(exc)
        record['failed_stage'] = failed
        record['finished_at'] = time.time()
        with results_path.open('a', encoding='utf-8') as fh:
            fh.write(json.dumps(record) + '\n')
        print(json.dumps(record, indent=2), flush=True)


if __name__ == '__main__':
    main()

