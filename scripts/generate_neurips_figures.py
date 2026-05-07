"""Generate publication-quality figures for the DRY NeurIPS 2026 paper.

Outputs PDF figures directly into paper/figures/ for LaTeX compilation.
Uses data from results_mia_full_summary.csv (regime A) and
results_mia_full_metrics.csv (per-generation detail).
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
from pathlib import Path

# ── Paths ──────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parent.parent
FIGDIR = ROOT / "paper" / "figures"
FIGDIR.mkdir(parents=True, exist_ok=True)

# ── Load data ──────────────────────────────────────────────
summary = pd.read_csv(ROOT / "results_mia_full_summary.csv",
                       header=[0, 1], index_col=[0, 1])
full = pd.read_csv(ROOT / "results_mia_full_metrics.csv")

# Also load seed-7 regime-A data (this file was previously mislabeled as
# "regime_b" in its filename; its actual regime_id column is "regime_a").
allen_b = pd.read_csv(ROOT / "results_seed7_regime_a_summary.csv",
                       header=[0, 1], index_col=[0, 1])

# Clean column multi-index whitespace
for df in [summary, allen_b]:
    df.columns = pd.MultiIndex.from_tuples(
        [(c[0].strip(), c[1].strip()) for c in df.columns])

# ── Constants ──────────────────────────────────────────────
METHOD_NAMES = {
    'dry':                          'DRY',
    'none':                         'No Intervention',
    'repetition_penalty':           'Rep. Penalty',
    'presence_penalty':             'Pres. Penalty',
    'frequency_penalty':            'Freq. Penalty',
    'no_repeat_ngram':              'No-Repeat N-gram',
    'placebo_intervention_matched': 'Placebo',
}

METHOD_ORDER = [
    'none', 'repetition_penalty',
    'presence_penalty', 'frequency_penalty', 'no_repeat_ngram',
    'placebo_intervention_matched', 'dry',
]

MODEL_NAMES = {
    'qwen2.5-1.5b': 'Qwen 2.5\n1.5B',
    'llama3.2-3b':  'Llama 3.2\n3B',
    'qwen2.5-7b':   'Qwen 2.5\n7B',
}
MODEL_ORDER = ['qwen2.5-1.5b', 'llama3.2-3b', 'qwen2.5-7b']

COLORS = {
    'dry':                          '#1a5276',
    'none':                         '#7f8c8d',
    'repetition_penalty':           '#c0392b',
    'presence_penalty':             '#d35400',
    'frequency_penalty':            '#e67e22',
    'no_repeat_ngram':              '#6c3483',
    'placebo_intervention_matched': '#bdc3c7',
}

# ── Matplotlib global style ────────────────────────────────
plt.rcParams.update({
    'font.family':        'serif',
    'font.serif':         ['Times New Roman', 'Times', 'DejaVu Serif'],
    'font.size':          9,
    'axes.labelsize':     10,
    'axes.titlesize':     10,
    'legend.fontsize':    7,
    'xtick.labelsize':    8,
    'ytick.labelsize':    8,
    'figure.dpi':         300,
    'savefig.dpi':        300,
    'savefig.bbox':       'tight',
    'savefig.pad_inches': 0.03,
    'axes.linewidth':     0.6,
    'lines.linewidth':    1.0,
    'patch.linewidth':    0.4,
    'axes.spines.top':    False,
    'axes.spines.right':  False,
})


def _val(df, method, model, metric, stat='mean'):
    try:
        return df.loc[(method, model), (metric, stat)]
    except KeyError:
        return np.nan


def _avg(df, method, metric, stat='mean'):
    return np.nanmean([_val(df, method, m, metric, stat) for m in MODEL_ORDER])


def _save(fig, name):
    for ext in ('pdf', 'png'):
        fig.savefig(FIGDIR / f"{name}.{ext}")
    plt.close(fig)
    print(f"  Saved {name}.pdf / .png")


# ============================================================
# Figure 1: Main results bar chart  (SER@4 per model, all methods)
# ============================================================
def fig_main_results():
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.6), sharey=True)

    for ax, model in zip(axes, MODEL_ORDER):
        vals = [_val(summary, m, model, 'ser_at_4') for m in METHOD_ORDER]
        colors = [COLORS[m] for m in METHOD_ORDER]
        labels = [METHOD_NAMES[m] for m in METHOD_ORDER]

        bars = ax.bar(range(len(vals)), vals, color=colors, edgecolor='white',
                      linewidth=0.4, width=0.78)

        # Highlight DRY bar
        dry_idx = METHOD_ORDER.index('dry')
        bars[dry_idx].set_edgecolor('#0d3b5e')
        bars[dry_idx].set_linewidth(1.5)

        # Value label on DRY bar
        dry_val = vals[dry_idx]
        ax.text(dry_idx, dry_val + 0.003, f'{dry_val:.3f}',
                ha='center', va='bottom', fontsize=7, fontweight='bold',
                color='#1a5276')

        ax.set_xticks(range(len(vals)))
        ax.set_xticklabels([METHOD_NAMES[m].replace('. ', '.\n')
                            for m in METHOD_ORDER],
                           rotation=55, ha='right', fontsize=5.5)
        ax.set_title(MODEL_NAMES[model].replace('\n', ' '),
                     fontweight='bold', fontsize=9)

    axes[0].set_ylabel('SER@4 (lower is better)')
    fig.suptitle('Exact Continuation Loop Rate by Method and Model',
                 fontsize=10, fontweight='bold', y=1.02)
    plt.tight_layout()
    _save(fig, 'fig_main_results')


# ============================================================
# Figure 2: Pareto frontier  (SER@4 vs distinct-4)
# ============================================================
def fig_pareto():
    fig, ax = plt.subplots(figsize=(4.2, 3.4))

    for method in METHOD_ORDER:
        # Per-model points (small)
        for model in MODEL_ORDER:
            s = _val(summary, method, model, 'ser_at_4')
            d = _val(summary, method, model, 'distinct_4')
            marker = 'D' if method == 'dry' else 'o'
            ax.scatter(s, d, c=COLORS[method], s=18, marker=marker,
                       alpha=0.35, zorder=3, edgecolors='none')

        # Aggregate point (large)
        ms = _avg(summary, method, 'ser_at_4')
        md = _avg(summary, method, 'distinct_4')
        marker = 'D' if method == 'dry' else 'o'
        size = 120 if method == 'dry' else 55
        zorder = 10 if method == 'dry' else 5
        ec = 'black' if method == 'dry' else 'white'
        lw = 1.2 if method == 'dry' else 0.6
        ax.scatter(ms, md, c=COLORS[method], s=size, marker=marker,
                   label=METHOD_NAMES[method], zorder=zorder,
                   edgecolors=ec, linewidth=lw)

    # Ideal corner label
    ax.annotate('Ideal\n(low SER, high diversity)',
                xy=(0.01, 0.997), fontsize=6.5, fontstyle='italic',
                color='#27ae60', ha='left', va='top')

    ax.set_xlabel('SER@4 (lower is better)')
    ax.set_ylabel('Distinct-4 (higher is better)')
    ax.set_title('Loop Suppression vs. Output Diversity', fontweight='bold')
    ax.legend(fontsize=6, frameon=True, fancybox=True, framealpha=0.92,
              loc='lower left', borderpad=0.6)
    plt.tight_layout()
    _save(fig, 'fig_pareto')


# ============================================================
# Figure 3: Per-family breakdown
# ============================================================
def fig_families():
    methods_show = ['none', 'repetition_penalty', 'no_repeat_ngram', 'dry']
    method_labels = ['No Intervention', 'Rep. Penalty', 'No-Repeat N-gram', 'DRY']
    method_colors = [COLORS[m] for m in methods_show]

    # Compute per-family SER@4 averages from the full data
    families = full['prompt_family'].unique()
    family_data = {}
    for fam in sorted(families):
        fam_rows = full[full['prompt_family'] == fam]
        family_data[fam] = {}
        for method in methods_show:
            vals = fam_rows[fam_rows['method_id'] == method]['ser_at_4']
            family_data[fam][method] = vals.mean() if len(vals) > 0 else np.nan

    # Sort families by baseline SER@4 (descending)
    fam_sorted = sorted(family_data.keys(),
                        key=lambda f: family_data[f].get('none', 0),
                        reverse=True)

    # Clean family names for display
    fam_display = {f: f.replace('_', ' ').title() for f in fam_sorted}

    n_fam = len(fam_sorted)
    n_meth = len(methods_show)
    x = np.arange(n_fam)
    width = 0.19

    fig, ax = plt.subplots(figsize=(7.0, 2.8))

    for j, (method, label, color) in enumerate(zip(methods_show, method_labels,
                                                    method_colors)):
        offset = (j - (n_meth - 1) / 2) * width
        vals = [family_data[f].get(method, 0) for f in fam_sorted]
        bars = ax.bar(x + offset, vals, width, label=label, color=color,
                      edgecolor='white', linewidth=0.3)

        # Highlight DRY bars
        if method == 'dry':
            for bar in bars:
                bar.set_edgecolor('#0d3b5e')
                bar.set_linewidth(1.0)

    ax.set_xticks(x)
    ax.set_xticklabels([fam_display[f] for f in fam_sorted],
                       rotation=40, ha='right', fontsize=6.5)
    ax.set_ylabel('SER@4 (lower is better)')
    ax.set_title('Loop Rate by Prompt Family', fontweight='bold')
    ax.legend(fontsize=6.5, ncol=4, loc='upper right', frameon=True,
              framealpha=0.92)

    plt.tight_layout()
    _save(fig, 'fig_families')


# ============================================================
# Appendix: Method-by-metric heatmaps
# ============================================================
def fig_heatmap():
    metrics = ['ser_at_4', 'ser_at_8', 'mmsl', 'rep_4', 'rep_8',
               'loop_free_length', 'distinct_4', 'compression_ratio']
    metric_labels = ['SER@4', 'SER@8', 'MMSL', 'Rep-4', 'Rep-8',
                     'Loop-Free\nLength', 'Distinct-4', 'Comp.\nRatio']
    lower_better = {0, 1, 2, 3, 4}  # indices where lower = better

    fig, axes = plt.subplots(1, 3, figsize=(7.0, 3.2))

    for ax, model in zip(axes, MODEL_ORDER):
        data = np.zeros((len(METHOD_ORDER), len(metrics)))
        for i, method in enumerate(METHOD_ORDER):
            for j, metric in enumerate(metrics):
                data[i, j] = _val(summary, method, model, metric)

        # Normalize for color mapping
        data_norm = data.copy()
        for j in range(data.shape[1]):
            col = data[:, j]
            mn, mx = col.min(), col.max()
            data_norm[:, j] = (col - mn) / (mx - mn) if mx > mn else 0.5
        for j in lower_better:
            data_norm[:, j] = 1 - data_norm[:, j]

        sns.heatmap(data_norm, ax=ax, cmap='RdYlBu', vmin=0, vmax=1,
                    annot=data, fmt='.3f', annot_kws={'size': 5},
                    xticklabels=metric_labels,
                    yticklabels=[METHOD_NAMES[m] for m in METHOD_ORDER],
                    cbar=False, linewidths=0.5, linecolor='white')
        ax.set_title(MODEL_NAMES[model].replace('\n', ' '),
                     fontweight='bold', fontsize=9)
        ax.tick_params(axis='x', rotation=45)
        if ax != axes[0]:
            ax.set_yticklabels([])

    plt.tight_layout()
    _save(fig, 'fig_heatmap')


# ============================================================
# Appendix: Violin plots of loop-free length
# ============================================================
def fig_violin():
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.8), sharey=True)

    for ax, model in zip(axes, MODEL_ORDER):
        model_data = full[full['model_id'] == model]
        datasets = []
        for method in METHOD_ORDER:
            vals = model_data[model_data['method_id'] == method]['loop_free_length'].values
            if len(vals) == 0:
                vals = np.array([0])
            datasets.append(vals)

        parts = ax.violinplot(datasets, positions=range(len(METHOD_ORDER)),
                              showmeans=True, showmedians=True,
                              showextrema=False)

        for i, (pc, method) in enumerate(zip(parts['bodies'], METHOD_ORDER)):
            pc.set_facecolor(COLORS[method])
            pc.set_alpha(0.7)
            pc.set_edgecolor('black')
            pc.set_linewidth(0.4)

        parts['cmeans'].set_color('black')
        parts['cmeans'].set_linewidth(0.8)
        parts['cmedians'].set_color('red')
        parts['cmedians'].set_linewidth(0.8)

        ax.set_xticks(range(len(METHOD_ORDER)))
        ax.set_xticklabels([METHOD_NAMES[m].replace(' ', '\n').replace('.\n', '. ')
                            for m in METHOD_ORDER], fontsize=5, rotation=0)
        ax.set_title(MODEL_NAMES[model].replace('\n', ' '),
                     fontweight='bold', fontsize=9)

    axes[0].set_ylabel('Loop-Free Length (tokens)')
    fig.suptitle('Loop-Free Generation Length Distribution',
                 fontsize=10, fontweight='bold', y=1.02)
    plt.tight_layout()
    _save(fig, 'fig_violin')


# ============================================================
# Appendix: Scale analysis (1.5B, 3B, 7B)
# ============================================================
def fig_scale():
    model_sizes = {'qwen2.5-1.5b': 1.5, 'llama3.2-3b': 3.0, 'qwen2.5-7b': 7.0}
    metrics_plot = [
        ('ser_at_4', 'SER@4 (lower is better)', True),
        ('distinct_4', 'Distinct-4 (higher is better)', False),
        ('loop_free_length', 'Loop-Free Length', False),
    ]

    selected = ['dry', 'none', 'repetition_penalty', 'frequency_penalty',
                'no_repeat_ngram', 'placebo_intervention_matched']

    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.5))

    for ax, (metric, label, _) in zip(axes, metrics_plot):
        for method in selected:
            sizes = [model_sizes[m] for m in MODEL_ORDER]
            vals = [_val(summary, method, m, metric) for m in MODEL_ORDER]
            lw = 2.5 if method == 'dry' else 1.0
            marker = 'D' if method == 'dry' else 'o'
            ms = 7 if method == 'dry' else 4
            ax.plot(sizes, vals, marker=marker, markersize=ms,
                    linewidth=lw, color=COLORS[method],
                    label=METHOD_NAMES[method])
        ax.set_xlabel('Model Size (B params)')
        ax.set_ylabel(label)
        ax.set_title(label.split('(')[0].strip(), fontweight='bold', fontsize=9)
        ax.set_xticks([1.5, 3, 7])

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=3, frameon=False,
               bbox_to_anchor=(0.5, -0.18), fontsize=6.5)
    plt.tight_layout()
    _save(fig, 'fig_scale')


# ============================================================
# Main
# ============================================================
if __name__ == '__main__':
    print("Generating NeurIPS figures...")
    fig_main_results()
    fig_pareto()
    fig_families()
    fig_heatmap()
    fig_violin()
    fig_scale()
    print("All figures generated!")
