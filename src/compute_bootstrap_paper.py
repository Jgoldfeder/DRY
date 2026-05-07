"""Reproducible bootstrap analysis for paper tables.

Computes macro-averaged means and cluster-bootstrap 95% CIs for the main
metric table, matching the protocol:
  1. Mean over all generations within each (model, method, seed) cell (natural
     prompt-family weighting).
  2. Macro-average across cells to get per-method mean.
  3. Cluster bootstrap across the 9 cells (3 models x 3 seeds) for CIs.
  4. Paired cluster bootstrap for reductions vs. the uncontrolled baseline.

Outputs:
  - artifacts/metrics/bootstrap_ci_paper_macro.csv: per-method means + CIs.
  - artifacts/metrics/bootstrap_reduction_vs_none.csv: paired reductions + CIs.
"""
import pandas as pd
import numpy as np
from pathlib import Path

ROOT = Path('/Users/lain/DRY')
OUT = ROOT / 'artifacts' / 'metrics'
OUT.mkdir(parents=True, exist_ok=True)

a = pd.read_csv(ROOT / 'results_mia_full_metrics.csv')
b = pd.read_csv(ROOT / 'results_seed7_regime_a_metrics.csv')  # seed 7, regime A (previously mislabeled as regime_b)
a = a[a['regime_id'] == 'regime_a'].copy()
common = [c for c in a.columns if c in b.columns]
full = pd.concat([a[common], b[common]], ignore_index=True)

# Restrict DRY to the tuned default configuration (matching Table tab:hyperparams).
# Ablation-grid DRY configurations (other lambda, breakers-off) live in appendix ablations.
TUNED_DRY_CFG = '{"dry_multiplier": 0.8, "dry_base": 1.75, "dry_allowed_length": 2, "dry_sequence_breakers": "default"}'
keep = (full['method_id'] != 'dry') | (full.get('method_params_str', '') == TUNED_DRY_CFG)
full = full[keep].copy()

cell = full.groupby(['model_id', 'method_id', 'seed']).agg(
    ser4=('ser_at_4', 'mean'),
    distinct4=('distinct_4', 'mean'),
    ser8=('ser_at_8', 'mean'),
    lfl=('loop_free_length', 'mean'),
).reset_index()

rng = np.random.default_rng(42)
B = 5000

rows = []
for method in sorted(full['method_id'].unique()):
    sub = cell[cell['method_id'] == method]
    n = len(sub)
    idxs = rng.integers(0, n, size=(B, n))
    metrics = {}
    for col in ['ser4', 'ser8', 'distinct4', 'lfl']:
        v = sub[col].values
        boot = v[idxs].mean(axis=1)
        metrics[col] = v.mean()
        metrics[f'{col}_lo'] = float(np.quantile(boot, 0.025))
        metrics[f'{col}_hi'] = float(np.quantile(boot, 0.975))
    rows.append({'method': method, 'ncells': n, **metrics})

out = pd.DataFrame(rows).sort_values('ser4')
out.to_csv(OUT / 'bootstrap_ci_paper_macro.csv', index=False)
print('Per-method bootstrap CIs:')
print(out.to_string(index=False, float_format=lambda x: f'{x:.4f}'))

pivot = cell.pivot(index=['model_id', 'seed'], columns='method_id', values='ser4')
base = pivot['none'].values

red_rows = []
for method in pivot.columns:
    if method == 'none':
        continue
    diffs = base - pivot[method].values
    idxs = rng.integers(0, len(diffs), size=(B, len(diffs)))
    boot = diffs[idxs].mean(axis=1)
    lo, hi = float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))
    rel = diffs.mean() / base.mean()
    red_rows.append({
        'method': method,
        'abs_reduction': float(diffs.mean()),
        'rel_reduction': float(rel),
        'abs_red_lo': lo, 'abs_red_hi': hi,
        'significant_p05': lo > 0,
    })
red = pd.DataFrame(red_rows).sort_values('abs_reduction', ascending=False)
red.to_csv(OUT / 'bootstrap_reduction_vs_none.csv', index=False)
print('\nPaired reductions vs. uncontrolled baseline (95% cluster CI):')
print(red.to_string(index=False, float_format=lambda x: f'{x:.4f}'))
