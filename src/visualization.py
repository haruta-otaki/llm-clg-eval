"""
reward_margin_figures.py
 
Four figures for scene-conditioned generated caption-pair reward analysis,
plus the headline summary metrics.
 
Replace the SYNTHETIC EXAMPLE DATA block with your real results. Expected
long-form columns (one row per scenario x paraphrase run):
 
    scenario      : str   - scenario name, e.g. "rainy_driving"
    run           : int   - paraphrase run index (1..5)
    sim_pos       : float - cos(image, positive_caption)
    sim_neg       : float - cos(image, negative_caption)
    caption_sim   : float - cos(positive_caption, negative_caption)
    R_baseline    : float - generic (non-scene-conditioned) baseline margin
                            for that scenario (usually one value repeated
                            across its 5 runs)
 
Everything else (R_generated, delta_R, per-scenario stats, headline
metrics) is derived below.
"""
 
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
 
rng = np.random.default_rng(7)
 
# ---------------------------------------------------------------
# 0. SYNTHETIC EXAMPLE DATA  (swap this block for your real data)
# ---------------------------------------------------------------
scenarios = ["rainy_driving", "night_highway", "foggy_intersection",
             "sunny_parking", "snow_offroad"]
n_runs = 5
 
rows = []
for s_i, scenario in enumerate(scenarios):
    base_pos = 0.55 + 0.05 * s_i
    base_neg = 0.35 - 0.02 * s_i
    baseline_margin = 0.10 + 0.01 * s_i          # generic baseline, fixed per scenario
    for run in range(1, n_runs + 1):
        sim_pos = np.clip(rng.normal(base_pos, 0.04), 0, 1)
        sim_neg = np.clip(rng.normal(base_neg, 0.06), 0, 1)
        caption_sim = np.clip(rng.normal(0.5 - 0.05 * s_i, 0.08), 0, 1)
        rows.append(dict(scenario=scenario, run=run,
                          sim_pos=sim_pos, sim_neg=sim_neg,
                          caption_sim=caption_sim,
                          R_baseline=baseline_margin))
 
df = pd.DataFrame(rows)
df["R_generated"] = df["sim_pos"] - df["sim_neg"]
df["delta_R"] = df["R_generated"] - df["R_baseline"]
 
# Consistent scenario order + color map reused across every figure
order = (df.groupby("scenario")["R_generated"].mean()
           .sort_values(ascending=False).index.tolist())
palette = plt.cm.tab10(np.linspace(0, 1, len(order)))
color_of = dict(zip(order, palette))
 
 
# ---------------------------------------------------------------
# 1. GENERATED vs BASELINE REWARD  (dot plot, error bars, baseline marker)
# ---------------------------------------------------------------
def fig_generated_vs_baseline(df, order, color_of, savepath=None):
    fig, ax = plt.subplots(figsize=(8, 5))
    x = np.arange(len(order))
 
    for xi, scenario in zip(x, order):
        sub = df[df.scenario == scenario]
        vals = sub["R_generated"].values
        mean, std = vals.mean(), vals.std(ddof=1)
        baseline = sub["R_baseline"].iloc[0]
 
        # every individual run, jittered so points don't overlap
        jitter = rng.uniform(-0.08, 0.08, size=len(vals))
        ax.scatter(np.full(len(vals), xi) + jitter, vals,
                   color=color_of[scenario], alpha=0.35, s=35, zorder=2)
 
        # large mean point + std error bar
        ax.errorbar(xi, mean, yerr=std, fmt='o', markersize=11,
                    color=color_of[scenario], ecolor='black',
                    elinewidth=1.4, capsize=4, zorder=3)
 
        # baseline as a distinct marker shape
        ax.scatter(xi, baseline, marker='D', s=70, facecolor='white',
                   edgecolor='black', linewidth=1.3, zorder=4)
 
    ax.axhline(0, color='gray', linewidth=0.8, linestyle='--')
    ax.set_xticks(x)
    ax.set_xticklabels(order, rotation=20, ha='right')
    ax.set_ylabel("Reward margin  R = cos(I,p) − cos(I,n)")
    ax.set_title("Generated vs. baseline reward margin by scenario")
 
    handles = [
        Line2D([0], [0], marker='o', color='w', markerfacecolor='gray',
               markersize=10, label='Generated (mean ± SD; small dots = 5 runs)'),
        Line2D([0], [0], marker='D', color='w', markerfacecolor='white',
               markeredgecolor='black', markersize=8, label='Generic baseline'),
    ]
    ax.legend(handles=handles, loc='best', frameon=False)
    fig.tight_layout()
    if savepath:
        fig.savefig(savepath, dpi=150)
    return fig, ax
 
 
# ---------------------------------------------------------------
# 2. IMAGE-POSITIVE vs IMAGE-NEGATIVE SIMILARITY  (dumbbell chart)
# ---------------------------------------------------------------
def fig_similarity_dumbbell(df, order, savepath=None):
    agg = df.groupby("scenario")[["sim_pos", "sim_neg"]].mean().loc[order]
    fig, ax = plt.subplots(figsize=(7, 0.6 * len(order) + 1.5))
    y = np.arange(len(order))
 
    for yi, scenario in zip(y, order):
        neg_v = agg.loc[scenario, "sim_neg"]
        pos_v = agg.loc[scenario, "sim_pos"]
        ax.plot([neg_v, pos_v], [yi, yi], color='gray', linewidth=2, zorder=1)
        ax.scatter(neg_v, yi, color='#d62728', s=90, zorder=2,
                  label='Negative similarity' if yi == 0 else "")
        ax.scatter(pos_v, yi, color='#2ca02c', s=90, zorder=2,
                  label='Positive similarity' if yi == 0 else "")
 
    ax.set_yticks(y)
    ax.set_yticklabels(order)
    ax.set_xlabel("Cosine similarity to image")
    ax.set_title("Image-caption similarity: negative vs. positive (mean of 5 runs)")
    ax.legend(loc='lower right', frameon=False)
    fig.tight_layout()
    if savepath:
        fig.savefig(savepath, dpi=150)
    return fig, ax
 
 
# ---------------------------------------------------------------
# 3. CAPTION COLLAPSE vs REWARD MARGIN  (scatter, colored by scenario)
# ---------------------------------------------------------------
def fig_caption_collapse(df, order, color_of, savepath=None):
    fig, ax = plt.subplots(figsize=(7, 6))
    for scenario in order:
        sub = df[df.scenario == scenario]
        ax.scatter(sub.caption_sim, sub.R_generated, label=scenario,
                  color=color_of[scenario], s=60, edgecolor='white', linewidth=0.5)
 
    ax.axhline(0, color='gray', linewidth=0.8, linestyle='--')
    ax.set_xlabel("Caption cosine similarity  cos(p, n)")
    ax.set_ylabel("Generated reward margin")
    ax.set_title("Caption collapse vs. reward margin")
 
    ax.text(0.97, 0.03, "high sim / low margin\n→ probable caption collapse",
           transform=ax.transAxes, ha='right', va='bottom', fontsize=8, color='gray')
    ax.text(0.03, 0.95, "low sim / high margin\n→ potentially useful contrast",
           transform=ax.transAxes, ha='left', va='top', fontsize=8, color='gray')
    ax.text(0.03, 0.05, "very low sim / high margin\n→ inspect for fabricated negatives",
           transform=ax.transAxes, ha='left', va='bottom', fontsize=8, color='gray')
 
    ax.legend(loc='center right', fontsize=8, frameon=False)
    fig.tight_layout()
    if savepath:
        fig.savefig(savepath, dpi=150)
    return fig, ax
 
 
# ---------------------------------------------------------------
# 4. STABILITY ACROSS PARAPHRASES  (box + jittered dots per scenario)
# ---------------------------------------------------------------
def fig_stability(df, order, color_of, savepath=None):
    fig, ax = plt.subplots(figsize=(8, 5))
    data = [df[df.scenario == s]["R_generated"].values for s in order]
 
    bp = ax.boxplot(data, positions=np.arange(len(order)), widths=0.5,
                    showfliers=False, patch_artist=True)
    for patch in bp['boxes']:
        patch.set_facecolor('#dddddd')
        patch.set_alpha(0.6)
 
    for xi, scenario in enumerate(order):
        vals = df[df.scenario == scenario]["R_generated"].values
        jitter = rng.uniform(-0.08, 0.08, size=len(vals))
        ax.scatter(np.full(len(vals), xi) + jitter, vals,
                  color=color_of[scenario], s=40, zorder=3)
 
    ax.axhline(0, color='gray', linestyle='--', linewidth=0.8)
    ax.set_xticks(np.arange(len(order)))
    ax.set_xticklabels(order, rotation=20, ha='right')
    ax.set_ylabel("Generated reward margin")
    ax.set_title("Stability of generated reward margin across paraphrase runs")
    fig.tight_layout()
    if savepath:
        fig.savefig(savepath, dpi=150)
    return fig, ax
 
 
# ---------------------------------------------------------------
# SUMMARY TABLE + HEADLINE METRICS
# ---------------------------------------------------------------
def summarize_per_scenario(df, order):
    rows = []
    for scenario in order:
        vals = df[df.scenario == scenario]["R_generated"].values
        rows.append(dict(
            scenario=scenario,
            mean_reward=vals.mean(),
            standard_deviation=vals.std(ddof=1),
            minimum_reward=vals.min(),
            maximum_reward=vals.max(),
            fraction_positive=(vals > 0).mean(),
        ))
    return pd.DataFrame(rows).set_index("scenario")
 
 
def headline_metrics(df):
    return dict(
        mean_reward_margin=df["R_generated"].mean(),           # R̄
        improvement_over_baseline=df["delta_R"].mean(),        # ΔR
        sign_accuracy=(df["R_generated"] > 0).mean(),          # correct-sign fraction
        caption_distance=(1 - df["caption_sim"]).mean(),       # D_text
    )
 
 
if __name__ == "__main__":
    fig_generated_vs_baseline(df, order, color_of, "fig1_generated_vs_baseline.png")
    fig_similarity_dumbbell(df, order, "fig2_similarity_dumbbell.png")
    fig_caption_collapse(df, order, color_of, "fig3_caption_collapse.png")
    fig_stability(df, order, color_of, "fig4_stability.png")
 
    print("\nPer-scenario summary:\n", summarize_per_scenario(df, order))
    print("\nHeadline metrics:\n", headline_metrics(df))
 
