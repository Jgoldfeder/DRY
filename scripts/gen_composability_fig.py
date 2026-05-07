"""Generate composability figure for the paper."""
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')
import numpy as np

df = pd.read_csv('/Users/lain/DRY/composability_mia.csv')

# Macro-average across models
macro = df.groupby('config_name')[['ser_at_4', 'distinct_4']].mean()

# Order: non-DRY baselines, then DRY stacks
configs_order = [
    'none_regime_a',
    'none_temp0.7+topp0.9',
    'rep1.05+temp0.7+topp0.9',
    'dry_alone',
    'dry+temp0.7',
    'dry+topp0.9',
    'dry+temp0.7+topp0.9',
    'dry+rep1.05',
    'dry+full_stack',
]

labels = [
    'No intervention',
    'Temp 0.7 + top-p 0.9',
    'Rep 1.05 + temp + top-p',
    'DRY alone',
    'DRY + temp 0.7',
    'DRY + top-p 0.9',
    'DRY + temp + top-p',
    'DRY + rep 1.05',
    'DRY + full stack',
]

colors = ['#d4d4d4', '#b0b0b0', '#909090',
          '#2563eb', '#3b82f6', '#60a5fa', '#93c5fd', '#1d4ed8', '#1e40af']

fig, ax = plt.subplots(1, 1, figsize=(7, 3.5))

ser4_vals = [macro.loc[c, 'ser_at_4'] for c in configs_order]
x = np.arange(len(configs_order))

bars = ax.bar(x, ser4_vals, color=colors, edgecolor='white', linewidth=0.5, width=0.75)

ax.set_ylabel('SER@4 (lower is better)', fontsize=10)
ax.set_xticks(x)
ax.set_xticklabels(labels, rotation=40, ha='right', fontsize=8)
ax.set_ylim(0, max(ser4_vals) * 1.15)

# Add value labels
for bar, val in zip(bars, ser4_vals):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.002,
            f'{val:.3f}', ha='center', va='bottom', fontsize=7)

# Divider between non-DRY and DRY
ax.axvline(x=2.5, color='gray', linestyle='--', linewidth=0.8, alpha=0.5)
ax.text(1.0, max(ser4_vals) * 1.08, 'Without DRY', ha='center', fontsize=8, color='gray')
ax.text(6.0, max(ser4_vals) * 1.08, 'With DRY', ha='center', fontsize=8, color='#2563eb')

ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)

plt.tight_layout()
plt.savefig('/Users/lain/DRY/paper/figures/fig_composability.pdf', bbox_inches='tight', dpi=300)
plt.savefig('/Users/lain/DRY/paper/figures/fig_composability.png', bbox_inches='tight', dpi=300)
print('Saved fig_composability.pdf/png')
