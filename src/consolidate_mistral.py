"""Consolidate all Mistral-7B metrics into one canonical CSV.

Reads every metrics CSV in artifacts/metrics/ with 'mistral' in the filename,
deduplicates on (prompt_id, method_id, seed, regime_id), and writes a single
harmonized file with a 'prompt_set' column marking which original file each
row came from. Designed to be re-run as new data lands so the downstream
table/bootstrap scripts can read one canonical file.
"""
import pandas as pd
from pathlib import Path
from datetime import datetime

root = Path('/Users/lain/DRY/artifacts/metrics')
files = sorted(p for p in root.glob('*mistral*') if 'consolidated' not in p.name)

all_rows = []
for p in files:
    try:
        df = pd.read_csv(p)
    except Exception as e:
        print(f'SKIP {p.name}: {e}')
        continue
    if 'method_id' not in df.columns:
        print(f'SKIP {p.name}: no method_id col')
        continue
    df = df.copy()
    df['source_file'] = p.name
    all_rows.append(df)

combined = pd.concat(all_rows, ignore_index=True, sort=False)
print(f'Total rows across {len(files)} files: {len(combined)}')

# Deduplicate on canonical key, prefer most recent file by name sort.
key_cols = ['prompt_id', 'method_id', 'seed', 'regime_id']
missing = [c for c in key_cols if c not in combined.columns]
if missing:
    raise SystemExit(f'Missing key cols: {missing}')

combined = combined.drop_duplicates(subset=key_cols, keep='last').copy()
print(f'After dedup: {len(combined)}')

summary = combined.groupby(['regime_id', 'method_id', 'seed']).size().unstack(fill_value=0)
print()
print('Prompt coverage per (regime, method, seed):')
print(summary.to_string())

# Save canonical file
out = root / 'mistral_consolidated.csv'
combined.to_csv(out, index=False)
print(f'\nSaved {out}')

# Print method-level regime summaries
for regime in sorted(combined['regime_id'].unique()):
    sub = combined[combined['regime_id'] == regime]
    print(f'\n=== {regime} ===')
    print(sub.groupby('method_id').agg(
        n=('ser_at_4','count'),
        ser4=('ser_at_4','mean'),
        d4=('distinct_4','mean'),
        lfl=('loop_free_length','mean'),
    ).round(4).to_string())
