from __future__ import annotations
import json
from pathlib import Path

root = Path('experiment_real_data/optimization')
rows = []
for p in sorted(root.glob('sweep*/results.jsonl')):
    for line in p.read_text(encoding='utf-8', errors='ignore').splitlines():
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        if r.get('failed_stage') is not None or 'test_metrics' not in r:
            continue
        c = r.get('candidate', {})
        v = r.get('validation_metrics', {})
        t = r.get('test_metrics', {})
        rows.append({
            'sweep': p.parent.name,
            'name': c.get('name'),
            'mode': c.get('mode'),
            'seed': c.get('seed'),
            'split_seed': c.get('split_seed'),
            'validation_mae': v.get('mae_c'),
            'test_mae': t.get('mae_c'),
            'test_rmse': t.get('rmse_c'),
            'test_bias': t.get('bias_c'),
            'test_coverage': t.get('interval_coverage'),
        })
rows.sort(key=lambda x: (x['sweep'], x['mode'] or '', x['test_mae'] or 999))
out = root / 'optimization_scoreboard.json'
out.write_text(json.dumps(rows, indent=2), encoding='utf-8')
for r in rows:
    print(f"{r['sweep']}|{r['name']}|{r['mode']}|split={r['split_seed']}|val={r['validation_mae']:.4f}|test={r['test_mae']:.4f}|rmse={r['test_rmse']:.4f}|bias={r['test_bias']:.4f}|cov={r['test_coverage']:.4f}")
print(f'rows={len(rows)}')
