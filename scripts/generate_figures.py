"""Generate all figures for the DRY NeurIPS 2026 paper."""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import FancyBboxPatch
import seaborn as sns
from pathlib import Path

# Output directory
FIGDIR = Path("/Users/lain/Desktop/NeurIPS_2026_Papers/DRY/figures")
FIGDIR.mkdir(parents=True, exist_ok=True)

# Load data
summary = pd.read_csv("/Users/lain/DRY/results_mia_full_summary.csv", header=[0, 1], index_col=[0, 1])
full = pd.read_csv("/Users/lain/DRY/results_mia_full_metrics.csv")

# Clean up summary columns
summary.columns = pd.MultiIndex.from_tuples(
    [(c[0].strip(), c[1].strip()) for c in summary.columns]
)

# Method display names and colors
METHOD_NAMES = {
    'dry': 'DRY',
    'none': 'No Intervention',
    'repetition_penalty': 'Repetition Pen.',
    'presence_penalty': 'Presence Pen.',
    'frequency_penalty': 'Frequency Pen.',
    'no_repeat_ngram': 'No-Repeat N-gram',
    'practical_tuned_stack': 'Practical Stack',
    'placebo_intervention_matched': 'Placebo Control',
}

METHOD_ORDER = ['none', 'repetition_penalty', 'presence_penalty', 'frequency_penalty',
                'no_repeat_ngram', 'practical_tuned_stack', 'placebo_intervention_matched', 'dry']

MODEL_NAMES = {
    'llama3.2-3b': 'Llama 3.2 3B',
    'qwen2.5-1.5b': 'Qwen 2.5 1.5B',
    'qwen2.5-7b': 'Qwen 2.5 7B',
}

MODEL_ORDER = ['qwen2.5-1.5b', 'llama3.2-3b', 'qwen2.5-7b']

COLORS = {
    'dry': '#2166ac',
    'none': '#969696',
    'repetition_penalty': '#b2182b',
    'presence_penalty': '#d6604d',
    'frequency_penalty': '#f4a582',
    'no_repeat_ngram': '#762a83',
    'practical_tuned_stack': '#1b7837',
    'placebo_intervention_matched': '#bdbdbd',
}

plt.rcParams.update({
    'font.family': 'serif',
    'font.size': 9,
    'axes.labelsize': 10,
    'axes.titlesize': 11,
    'legend.fontsize': 7.5,
    'xtick.labelsize': 8,
    'ytick.labelsize': 8,
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
    'savefig.pad_inches': 0.05,
})


def get_summary_val(method, model, metric, stat='mean'):
    try:
        return summary.loc[(method, model), (metric, stat)]
    except KeyError:
        return np.nan


# ============================================================
# Figure 1: Main results bar chart (SER@4, Loop-Free Length, Distinct-4)
# ============================================================
def fig_main_results():
    metrics = [
        ('ser_at_4', 'SER@4 (lower is better)', True),
        ('loop_free_length', 'Loop-Free Length (higher is better)', False),
        ('distinct_4', 'Distinct-4 (higher is better)', False),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.8))

    for ax, (metric, title, lower_better) in zip(axes, metrics):
        x = np.arange(len(MODEL_ORDER))
        width = 0.09
        n_methods = len(METHOD_ORDER)
        offsets = np.linspace(-(n_methods-1)*width/2, (n_methods-1)*width/2, n_methods)

        for j, method in enumerate(METHOD_ORDER):
            vals = [get_summary_val(method, m, metric) for m in MODEL_ORDER]
            stds = [get_summary_val(method, m, metric, 'std') for m in MODEL_ORDER]
            bars = ax.bar(x + offsets[j], vals, width, label=METHOD_NAMES[method],
                         color=COLORS[method], edgecolor='white', linewidth=0.3)
            # Highlight DRY bars
            if method == 'dry':
                for bar in bars:
                    bar.set_edgecolor('#2166ac')
                    bar.set_linewidth(1.2)

        ax.set_xticks(x)
        ax.set_xticklabels([MODEL_NAMES[m] for m in MODEL_ORDER], rotation=15, ha='right')
        ax.set_title(title, fontsize=8.5, fontweight='bold')
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

        if lower_better:
            # Add downward arrow annotation
            ax.annotate('', xy=(0.02, 0.15), xycoords='axes fraction',
                        xytext=(0.02, 0.35), textcoords='axes fraction',
                        arrowprops=dict(arrowstyle='->', color='green', lw=1.5))

    # Single legend at bottom
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=4, frameon=False,
              bbox_to_anchor=(0.5, -0.12), fontsize=7)

    plt.tight_layout()
    fig.savefig(FIGDIR / "main_results.pdf", bbox_inches='tight')
    plt.close()
    print("Saved main_results.pdf")


# ============================================================
# Figure 2: Pareto frontier (SER@4 vs Distinct-4)
# ============================================================
def fig_pareto():
    fig, ax = plt.subplots(figsize=(4.0, 3.2))

    for method in METHOD_ORDER:
        ser_vals = []
        dist_vals = []
        for model in MODEL_ORDER:
            s = get_summary_val(method, model, 'ser_at_4')
            d = get_summary_val(method, model, 'distinct_4')
            if not np.isnan(s) and not np.isnan(d):
                ser_vals.append(s)
                dist_vals.append(d)

        mean_ser = np.mean(ser_vals)
        mean_dist = np.mean(dist_vals)

        marker = 'D' if method == 'dry' else 'o'
        size = 100 if method == 'dry' else 50
        zorder = 10 if method == 'dry' else 5

        ax.scatter(mean_ser, mean_dist, c=COLORS[method], s=size,
                  marker=marker, label=METHOD_NAMES[method], zorder=zorder,
                  edgecolors='black' if method == 'dry' else 'white', linewidth=1)

        # Also plot per-model points (smaller, same color)
        for s, d in zip(ser_vals, dist_vals):
            ax.scatter(s, d, c=COLORS[method], s=15, marker=marker,
                      alpha=0.4, zorder=3, edgecolors='none')

    # Draw arrow toward ideal corner
    ax.annotate('Ideal\n(low SER, high diversity)', xy=(0.01, 0.995),
                fontsize=7, fontstyle='italic', color='green',
                ha='left', va='top')

    ax.set_xlabel('SER@4 (lower is better)')
    ax.set_ylabel('Distinct-4 (higher is better)')
    ax.set_title('Loop Suppression vs. Output Diversity', fontweight='bold')
    ax.legend(fontsize=6.5, frameon=True, fancybox=True, framealpha=0.9, loc='lower left')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    fig.savefig(FIGDIR / "pareto_frontier.pdf", bbox_inches='tight')
    plt.close()
    print("Saved pareto_frontier.pdf")


# ============================================================
# Figure 3: Per-model heatmaps (methods x metrics)
# ============================================================
def fig_heatmaps():
    metrics_to_show = ['ser_at_4', 'ser_at_8', 'mmsl', 'rep_4', 'rep_8',
                       'loop_free_length', 'distinct_4', 'compression_ratio', 'tokens_per_second']
    metric_labels = ['SER@4', 'SER@8', 'MMSL', 'Rep-4', 'Rep-8',
                     'Loop-Free\nLength', 'Distinct-4', 'Compression\nRatio', 'Tokens/s']

    fig, axes = plt.subplots(1, 3, figsize=(7.0, 3.5))

    for ax, model in zip(axes, MODEL_ORDER):
        data = np.zeros((len(METHOD_ORDER), len(metrics_to_show)))
        for i, method in enumerate(METHOD_ORDER):
            for j, metric in enumerate(metrics_to_show):
                data[i, j] = get_summary_val(method, model, metric)

        # Normalize columns to [0, 1] for visualization
        data_norm = data.copy()
        for j in range(data.shape[1]):
            col = data[:, j]
            mn, mx = col.min(), col.max()
            if mx > mn:
                data_norm[:, j] = (col - mn) / (mx - mn)
            else:
                data_norm[:, j] = 0.5

        # For metrics where lower is better, invert so that blue=good
        lower_better = [0, 1, 2, 3, 4]  # ser_at_4, ser_at_8, mmsl, rep_4, rep_8
        for j in lower_better:
            data_norm[:, j] = 1 - data_norm[:, j]

        sns.heatmap(data_norm, ax=ax, cmap='RdYlBu', vmin=0, vmax=1,
                   annot=data, fmt='.3f', annot_kws={'size': 5.5},
                   xticklabels=metric_labels,
                   yticklabels=[METHOD_NAMES[m] for m in METHOD_ORDER],
                   cbar=False, linewidths=0.5, linecolor='white')

        ax.set_title(MODEL_NAMES[model], fontweight='bold', fontsize=9)
        ax.tick_params(axis='x', rotation=45)

        if ax != axes[0]:
            ax.set_yticklabels([])

    plt.tight_layout()
    fig.savefig(FIGDIR / "heatmaps.pdf", bbox_inches='tight')
    plt.close()
    print("Saved heatmaps.pdf")


# ============================================================
# Figure 4: Radar/Spider chart comparing method profiles
# ============================================================
def fig_radar():
    # Metrics for radar (all oriented so higher = better)
    radar_metrics = {
        'Loop Suppression\n(1-SER@4)': lambda m, mod: 1 - get_summary_val(m, mod, 'ser_at_4'),
        'Long-Loop\nSuppression\n(1-SER@8)': lambda m, mod: 1 - get_summary_val(m, mod, 'ser_at_8'),
        'Diversity\n(Distinct-4)': lambda m, mod: get_summary_val(m, mod, 'distinct_4'),
        'Loop-Free\nLength (norm)': lambda m, mod: get_summary_val(m, mod, 'loop_free_length'),
        'Speed\n(tok/s norm)': lambda m, mod: get_summary_val(m, mod, 'tokens_per_second'),
    }

    labels = list(radar_metrics.keys())
    n_metrics = len(labels)
    angles = np.linspace(0, 2 * np.pi, n_metrics, endpoint=False).tolist()
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(4.5, 4.0), subplot_kw=dict(polar=True))

    selected_methods = ['dry', 'none', 'repetition_penalty', 'frequency_penalty',
                        'no_repeat_ngram', 'placebo_intervention_matched']

    for method in selected_methods:
        values = []
        for metric_fn in radar_metrics.values():
            avg = np.mean([metric_fn(method, m) for m in MODEL_ORDER])
            values.append(avg)

        # Normalize each metric to [0, 1] across methods
        values_raw = values.copy()
        values += values[:1]

        lw = 2.5 if method == 'dry' else 1.2
        alpha = 0.15 if method == 'dry' else 0.05
        ax.plot(angles, values, 'o-', linewidth=lw, label=METHOD_NAMES[method],
               color=COLORS[method], markersize=3)
        ax.fill(angles, values, alpha=alpha, color=COLORS[method])

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(labels, fontsize=7)
    ax.legend(loc='upper right', bbox_to_anchor=(1.35, 1.1), fontsize=7, frameon=True)
    ax.set_title('Method Profile Comparison\n(averaged across models)', fontweight='bold',
                fontsize=9, pad=20)

    fig.savefig(FIGDIR / "radar_chart.pdf", bbox_inches='tight')
    plt.close()
    print("Saved radar_chart.pdf")


# ============================================================
# Figure 5: Loop-free length distributions (violin plots)
# ============================================================
def fig_violin():
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.8), sharey=True)

    for ax, model in zip(axes, MODEL_ORDER):
        model_data = full[full['model_id'] == model]

        plot_data = []
        for method in METHOD_ORDER:
            method_data = model_data[model_data['method_id'] == method]['loop_free_length']
            for val in method_data:
                plot_data.append({'Method': METHOD_NAMES[method], 'Loop-Free Length': val,
                                 'method_id': method})

        df = pd.DataFrame(plot_data)

        palette = {METHOD_NAMES[m]: COLORS[m] for m in METHOD_ORDER}
        order = [METHOD_NAMES[m] for m in METHOD_ORDER]

        parts = ax.violinplot(
            [df[df['method_id'] == m]['Loop-Free Length'].values for m in METHOD_ORDER],
            positions=range(len(METHOD_ORDER)), showmeans=True, showmedians=True,
            showextrema=False
        )

        for i, (pc, method) in enumerate(zip(parts['bodies'], METHOD_ORDER)):
            pc.set_facecolor(COLORS[method])
            pc.set_alpha(0.7)
            pc.set_edgecolor('black')
            pc.set_linewidth(0.5)

        parts['cmeans'].set_color('black')
        parts['cmedians'].set_color('red')

        ax.set_xticks(range(len(METHOD_ORDER)))
        ax.set_xticklabels([METHOD_NAMES[m].replace(' ', '\n') for m in METHOD_ORDER],
                          fontsize=5.5, rotation=0)
        ax.set_title(MODEL_NAMES[model], fontweight='bold', fontsize=9)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

    axes[0].set_ylabel('Loop-Free Length (tokens)')
    plt.tight_layout()
    fig.savefig(FIGDIR / "violin_loop_free.pdf", bbox_inches='tight')
    plt.close()
    print("Saved violin_loop_free.pdf")


# ============================================================
# Figure 6: Speed comparison (tokens per second)
# ============================================================
def fig_speed():
    fig, ax = plt.subplots(figsize=(5.0, 2.5))

    x = np.arange(len(MODEL_ORDER))
    width = 0.09
    n_methods = len(METHOD_ORDER)
    offsets = np.linspace(-(n_methods-1)*width/2, (n_methods-1)*width/2, n_methods)

    for j, method in enumerate(METHOD_ORDER):
        vals = [get_summary_val(method, m, 'tokens_per_second') for m in MODEL_ORDER]
        stds = [get_summary_val(method, m, 'tokens_per_second', 'std') for m in MODEL_ORDER]
        ax.bar(x + offsets[j], vals, width, label=METHOD_NAMES[method],
              color=COLORS[method], edgecolor='white', linewidth=0.3,
              yerr=stds, capsize=1.5, error_kw={'linewidth': 0.5})

    ax.set_xticks(x)
    ax.set_xticklabels([MODEL_NAMES[m] for m in MODEL_ORDER])
    ax.set_ylabel('Tokens per Second')
    ax.set_title('Generation Speed by Method and Model', fontweight='bold')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.legend(fontsize=6, ncol=4, loc='upper center', bbox_to_anchor=(0.5, -0.12), frameon=False)

    plt.tight_layout()
    fig.savefig(FIGDIR / "speed_comparison.pdf", bbox_inches='tight')
    plt.close()
    print("Saved speed_comparison.pdf")


# ============================================================
# Figure 7: Scale analysis (1.5B, 3B, 7B)
# ============================================================
def fig_scale():
    model_sizes = {'qwen2.5-1.5b': 1.5, 'llama3.2-3b': 3.0, 'qwen2.5-7b': 7.0}
    metrics_plot = [
        ('ser_at_4', 'SER@4', True),
        ('distinct_4', 'Distinct-4', False),
        ('loop_free_length', 'Loop-Free Length', False),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.5))

    selected = ['dry', 'none', 'repetition_penalty', 'frequency_penalty',
                'no_repeat_ngram', 'placebo_intervention_matched']

    for ax, (metric, label, lower_better) in zip(axes, metrics_plot):
        for method in selected:
            sizes = []
            vals = []
            for model in MODEL_ORDER:
                v = get_summary_val(method, model, metric)
                if not np.isnan(v):
                    sizes.append(model_sizes[model])
                    vals.append(v)

            lw = 2.5 if method == 'dry' else 1.0
            marker = 'D' if method == 'dry' else 'o'
            ms = 7 if method == 'dry' else 4
            ax.plot(sizes, vals, marker=marker, markersize=ms,
                   linewidth=lw, color=COLORS[method],
                   label=METHOD_NAMES[method])

        ax.set_xlabel('Model Size (B)')
        ax.set_ylabel(label)
        ax.set_title(label, fontweight='bold', fontsize=9)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.set_xticks([1.5, 3, 7])

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=3, frameon=False,
              bbox_to_anchor=(0.5, -0.15), fontsize=6.5)

    plt.tight_layout()
    fig.savefig(FIGDIR / "scale_analysis.pdf", bbox_inches='tight')
    plt.close()
    print("Saved scale_analysis.pdf")


# ============================================================
# Figure 8: Relative improvement over no-intervention baseline
# ============================================================
def fig_relative_improvement():
    fig, ax = plt.subplots(figsize=(5.5, 3.0))

    metrics = ['ser_at_4', 'ser_at_8', 'mmsl', 'rep_4', 'loop_free_length', 'distinct_4']
    metric_labels = ['SER@4', 'SER@8', 'MMSL', 'Rep-4', 'Loop-Free\nLength', 'Distinct-4']
    # For these metrics, negative change = improvement (lower is better)
    lower_better = {'ser_at_4', 'ser_at_8', 'mmsl', 'rep_4'}

    methods_to_compare = ['dry', 'repetition_penalty', 'frequency_penalty',
                          'no_repeat_ngram', 'practical_tuned_stack']

    x = np.arange(len(metrics))
    width = 0.15
    n = len(methods_to_compare)
    offsets = np.linspace(-(n-1)*width/2, (n-1)*width/2, n)

    for j, method in enumerate(methods_to_compare):
        improvements = []
        for metric in metrics:
            pct_changes = []
            for model in MODEL_ORDER:
                base = get_summary_val('none', model, metric)
                val = get_summary_val(method, model, metric)
                if base != 0:
                    pct = (val - base) / abs(base) * 100
                    # Flip sign for lower-is-better so positive = improvement
                    if metric in lower_better:
                        pct = -pct
                    pct_changes.append(pct)
            improvements.append(np.mean(pct_changes))

        ax.bar(x + offsets[j], improvements, width, label=METHOD_NAMES[method],
              color=COLORS[method], edgecolor='white', linewidth=0.3)

    ax.axhline(y=0, color='black', linewidth=0.5, linestyle='-')
    ax.set_xticks(x)
    ax.set_xticklabels(metric_labels, fontsize=7)
    ax.set_ylabel('% Improvement over No Intervention')
    ax.set_title('Relative Improvement by Method (averaged across models)', fontweight='bold', fontsize=9)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.legend(fontsize=6.5, loc='best', frameon=True, framealpha=0.9)

    plt.tight_layout()
    fig.savefig(FIGDIR / "relative_improvement.pdf", bbox_inches='tight')
    plt.close()
    print("Saved relative_improvement.pdf")


# ============================================================
# Run all figure generation
# ============================================================
if __name__ == '__main__':
    print("Generating figures...")
    fig_main_results()
    fig_pareto()
    fig_heatmaps()
    fig_radar()
    fig_violin()
    fig_speed()
    fig_scale()
    fig_relative_improvement()
    print("All figures generated!")
