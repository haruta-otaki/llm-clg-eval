"""
reward_margin_figures.py

Figures for scene-conditioned generated caption-pair reward analysis,
matched to the real per-row schema your pipeline emits:

    image_name              : str   - which image/scenario this row belongs to
    version                 : int   - paraphrase run index (1..5)
    positive                : str   - generated positive caption text
    negative                : str   - generated negative caption text
    generated_reward_margin : float - cos(I,p) - cos(I,n) for the generated pair
    positive_similarity     : float - cos(I, positive)
    negative_similarity     : float - cos(I, negative)
    baseline_reward_margin  : float - reward margin of the generic baseline pair
    caption_distance        : float - 1 - cos(p, n) for the generated pair
    baseline_distance       : float - 1 - cos(p, n) for the baseline pair
    label                   : ...   - ground-truth label used to grade the row
    correctness             : 0/1   - whether generated_reward_margin's sign
                                       matched what `label` implies it should be

Only the SYNTHETIC EXAMPLE DATA block needs to be replaced with a real
DataFrame carrying these columns - everything downstream reads from them
directly rather than recomputing them, since your pipeline already did that
work.

Five figures:
  1. Generated vs. baseline reward margin, by image
  2. Positive vs. negative similarity dumbbell, by image
  3. Caption distance vs. reward margin (collapse check), generated + baseline
  4. Stability of generated margin across paraphrase runs, colored by correctness
  5. Correctness grid (image x version) + per-image accuracy - answers
     "did the sign actually come out right", not just "was it positive"
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.colors import ListedColormap

rng = np.random.default_rng(7)

# ---------------------------------------------------------------
# Global look-and-feel
# ---------------------------------------------------------------
plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "axes.edgecolor": "#444444",
    "axes.labelsize": 11,
    "axes.titlesize": 13,
    "axes.titleweight": "bold",
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 9,
    "font.family": "sans-serif",
})

# Colorblind-safe qualitative palette (Okabe-Ito), cycled if >8 images
OKABE_ITO = ["#E69F00", "#0072B2", "#009E73", "#D55E00",
             "#CC79A7", "#56B4E9", "#F0E442", "#000000"]
CORRECT_COLOR = "#2a9d8f"    # teal
INCORRECT_COLOR = "#e76f51"  # coral


def _style_axes(ax, grid_axis="y"):
    """Shared cosmetic pass: light grid behind the data, no top/right spines."""
    ax.set_axisbelow(True)
    ax.grid(axis=grid_axis, color="#e6e6e6", linewidth=0.8, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def _short_label(name, max_len=18):
    """Trim long image filenames/paths for tick labels."""
    name = name.rsplit("/", 1)[-1].rsplit(".", 1)[0]
    return name if len(name) <= max_len else name[: max_len - 1] + "…"


# ---------------------------------------------------------------
# 0. SYNTHETIC EXAMPLE DATA  (swap this block for your real DataFrame)
# ---------------------------------------------------------------
image_names = ["rainy_driving_01", "night_highway_02", "foggy_intersection_03",
               "sunny_parking_04", "snow_offroad_05"]
n_versions = 5

rows = []
for i_idx, image_name in enumerate(image_names):
    base_pos = 0.55 + 0.05 * i_idx
    base_neg = 0.35 - 0.02 * i_idx
    baseline_pos = 0.42
    baseline_neg = 0.32 + 0.01 * i_idx

    for version in range(1, n_versions + 1):
        pos_sim = float(np.clip(rng.normal(base_pos, 0.04), 0, 1))
        neg_sim = float(np.clip(rng.normal(base_neg, 0.06), 0, 1))
        generated_reward_margin = pos_sim - neg_sim

        baseline_reward_margin = baseline_pos - baseline_neg

        caption_distance = float(np.clip(rng.normal(0.5 - 0.05 * i_idx, 0.10), 0, 1))
        baseline_distance = float(np.clip(rng.normal(0.30, 0.05), 0, 1))

        label = 1  # ground truth: positive caption should be favored
        # occasionally force a wrong-sign example so fig 4/5 have something to show
        if rng.random() < 0.12:
            generated_reward_margin = -abs(generated_reward_margin)
        correctness = int((generated_reward_margin > 0) == bool(label))

        rows.append(dict(
            image_name=image_name, version=version,
            positive=f"[caption v{version} describing {image_name}, positively]",
            negative=f"[caption v{version} describing {image_name}, negatively]",
            generated_reward_margin=generated_reward_margin,
            positive_similarity=pos_sim, negative_similarity=neg_sim,
            baseline_reward_margin=baseline_reward_margin,
            caption_distance=caption_distance, baseline_distance=baseline_distance,
            label=label, correctness=correctness,
        ))

df = pd.DataFrame(rows)

GROUP = "image_name"

# Canonical ordering + color map, reused across figures 1-4
order = (df.groupby(GROUP)["generated_reward_margin"].mean()
           .sort_values(ascending=False).index.tolist())
palette = [OKABE_ITO[i % len(OKABE_ITO)] for i in range(len(order))]
color_of = dict(zip(order, palette))


# ---------------------------------------------------------------
# 1. GENERATED vs BASELINE REWARD MARGIN  (dot plot + error bars)
# ---------------------------------------------------------------
def fig_generated_vs_baseline(df, order, color_of, savepath=None):
    fig, ax = plt.subplots(figsize=(9, 5.5), constrained_layout=True)
    x = np.arange(len(order))

    ymax = max(df["generated_reward_margin"].max(), df["baseline_reward_margin"].max()) + 0.08
    ymin = min(df["generated_reward_margin"].min(), df["baseline_reward_margin"].min()) - 0.05
    ax.axhspan(0, ymax, color="#2a9d8f", alpha=0.05, zorder=0)
    ax.axhspan(ymin, 0, color="#e76f51", alpha=0.05, zorder=0)
    ax.axhline(0, color="#888888", linewidth=1, linestyle="--", zorder=1)

    for xi, image_name in zip(x, order):
        sub = df[df[GROUP] == image_name]
        vals = sub["generated_reward_margin"].values
        mean, std = vals.mean(), vals.std(ddof=1)
        baseline = sub["baseline_reward_margin"].mean()

        jitter = rng.uniform(-0.09, 0.09, size=len(vals))
        ax.scatter(np.full(len(vals), xi) + jitter, vals,
                  color=color_of[image_name], alpha=0.35, s=32, zorder=2)

        ax.errorbar(xi, mean, yerr=std, fmt="o", markersize=12,
                   color=color_of[image_name], ecolor="#333333",
                   elinewidth=1.4, capsize=5, zorder=3, markeredgecolor="white",
                   markeredgewidth=0.8)

        ax.scatter(xi, baseline, marker="D", s=80, facecolor="white",
                  edgecolor="#333333", linewidth=1.4, zorder=4)

        delta = mean - baseline
        ax.annotate(f"ΔR = {delta:+.2f}", (xi, max(mean, baseline) + 0.03),
                   ha="center", fontsize=8.5, color="#333333")

    ax.set_ylim(ymin, ymax)
    ax.set_xticks(x)
    ax.set_xticklabels([_short_label(n) for n in order], rotation=20, ha="right")
    ax.set_ylabel("Reward margin  (cos(I,p) − cos(I,n))")
    ax.set_title("Generated vs. baseline reward margin, by image")
    _style_axes(ax)

    handles = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor="gray",
              markeredgecolor="white", markersize=10,
              label="Generated: mean ± SD (faint dots = 5 paraphrase runs)"),
        Line2D([0], [0], marker="D", color="w", markerfacecolor="white",
              markeredgecolor="#333333", markersize=8, label="Generic baseline"),
    ]
    ax.legend(handles=handles, loc="upper right", frameon=False)
    if savepath:
        fig.savefig(savepath, dpi=150)
    return fig, ax


# ---------------------------------------------------------------
# 2. POSITIVE vs NEGATIVE SIMILARITY  (dumbbell chart)
# ---------------------------------------------------------------
def fig_similarity_dumbbell(df, order, color_of, savepath=None):
    agg = df.groupby(GROUP)[["positive_similarity", "negative_similarity"]].mean().loc[order]
    fig, ax = plt.subplots(figsize=(8, 0.75 * len(order) + 1.5), constrained_layout=True)
    y = np.arange(len(order))

    for yi, image_name in zip(y, order):
        sub = df[df[GROUP] == image_name]

        # faint underlying per-run points for context
        run_jitter = rng.uniform(-0.12, 0.12, size=len(sub))
        ax.scatter(sub["negative_similarity"], yi + run_jitter, color="#d62728",
                  alpha=0.25, s=18, zorder=1)
        ax.scatter(sub["positive_similarity"], yi + run_jitter, color="#2ca02c",
                  alpha=0.25, s=18, zorder=1)

        neg_v = agg.loc[image_name, "negative_similarity"]
        pos_v = agg.loc[image_name, "positive_similarity"]
        ax.plot([neg_v, pos_v], [yi, yi], color="#666666", linewidth=2.2, zorder=2)
        ax.scatter(neg_v, yi, color="#d62728", s=110, zorder=3, edgecolor="white",
                  linewidth=0.8, label="Negative similarity (mean)" if yi == y[0] else "")
        ax.scatter(pos_v, yi, color="#2ca02c", s=110, zorder=3, edgecolor="white",
                  linewidth=0.8, label="Positive similarity (mean)" if yi == y[0] else "")
        ax.annotate(f"+{pos_v - neg_v:.2f}", ((neg_v + pos_v) / 2, yi + 0.22),
                  ha="center", fontsize=8.5, color="#444444")

    ax.set_yticks(y)
    ax.set_yticklabels([_short_label(n) for n in order])
    ax.set_xlabel("Cosine similarity to image")
    ax.set_title("Image–caption similarity: negative vs. positive (mean of 5 runs)")
    _style_axes(ax, grid_axis="x")
    ax.legend(loc="lower right", frameon=False)
    if savepath:
        fig.savefig(savepath, dpi=150)
    return fig, ax


# ---------------------------------------------------------------
# 3. CAPTION COLLAPSE vs REWARD MARGIN  (scatter, generated + baseline)
# ---------------------------------------------------------------
def fig_caption_collapse(df, order, color_of, savepath=None):
    fig, ax = plt.subplots(figsize=(8, 6.5), constrained_layout=True)

    for image_name in order:
        sub = df[df[GROUP] == image_name]
        c = color_of[image_name]
        ax.scatter(sub["caption_distance"], sub["generated_reward_margin"],
                  label=_short_label(image_name), color=c, s=65,
                  edgecolor="white", linewidth=0.6, zorder=3)

        base_row = sub.iloc[0]
        ax.scatter(base_row["baseline_distance"], base_row["baseline_reward_margin"],
                  marker="X", s=130, color=c, edgecolor="#333333", linewidth=1.0,
                  zorder=4, label="Baseline pair" if image_name == order[0] else "")

    ax.axhline(0, color="#888888", linewidth=1, linestyle="--", zorder=1)
    ax.set_xlabel("Caption distance   D = 1 − cos(p, n)")
    ax.set_ylabel("Reward margin")
    ax.set_title("Caption collapse check: distance vs. reward margin")
    _style_axes(ax)

    ax.text(0.02, 0.03, "low distance / low margin\n→ probable caption collapse",
           transform=ax.transAxes, ha="left", va="bottom", fontsize=8.5, color="#666666")
    ax.text(0.98, 0.97, "high distance / high margin\n→ useful contrast",
           transform=ax.transAxes, ha="right", va="top", fontsize=8.5, color="#666666")

    ax.set_xlabel("Caption distance   D = 1 − cos(p, n)\n"
                 "(very high distance + high margin can mean a fabricated/unrelated "
                 "negative — worth spot-checking)")

    ax.legend(loc="center right", fontsize=8, frameon=False)
    if savepath:
        fig.savefig(savepath, dpi=150)
    return fig, ax


# ---------------------------------------------------------------
# 4. STABILITY ACROSS PARAPHRASES  (box + jittered dots, colored by correctness)
# ---------------------------------------------------------------
def fig_stability(df, order, savepath=None):
    fig, ax = plt.subplots(figsize=(9, 5.5), constrained_layout=True)
    data = [df[df[GROUP] == s]["generated_reward_margin"].values for s in order]

    bp = ax.boxplot(data, positions=np.arange(len(order)), widths=0.5,
                    showfliers=False, patch_artist=True, zorder=2)
    for patch in bp["boxes"]:
        patch.set_facecolor("#e9e9e9")
        patch.set_edgecolor("#999999")
        patch.set_alpha(0.8)
    for median in bp["medians"]:
        median.set_color("#555555")

    for xi, image_name in enumerate(order):
        sub = df[df[GROUP] == image_name]
        jitter = rng.uniform(-0.09, 0.09, size=len(sub))
        colors = np.where(sub["correctness"].values == 1, CORRECT_COLOR, INCORRECT_COLOR)
        ax.scatter(xi + jitter, sub["generated_reward_margin"], color=colors,
                  s=48, zorder=3, edgecolor="white", linewidth=0.6)

    ax.axhline(0, color="#888888", linestyle="--", linewidth=1)
    ax.set_xticks(np.arange(len(order)))
    ax.set_xticklabels([_short_label(n) for n in order], rotation=20, ha="right")
    ax.set_ylabel("Generated reward margin")
    ax.set_title("Stability across paraphrase runs (dot color = correctness)")
    _style_axes(ax)

    handles = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor=CORRECT_COLOR,
              markersize=9, label="Correct sign"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=INCORRECT_COLOR,
              markersize=9, label="Incorrect sign"),
    ]
    ax.legend(handles=handles, loc="best", frameon=False)
    if savepath:
        fig.savefig(savepath, dpi=150)
    return fig, ax


# ---------------------------------------------------------------
# 5. CORRECTNESS GRID + PER-IMAGE ACCURACY  (demonstrates correctness directly)
# ---------------------------------------------------------------
def fig_correctness(df, savepath=None):
    acc_by_image = df.groupby(GROUP)["correctness"].mean()
    order_acc = acc_by_image.sort_values(ascending=True).index.tolist()  # best on top when plotted
    n_img = len(order_acc)
    versions = sorted(df["version"].unique())
    n_ver = len(versions)

    grid = np.full((n_img, n_ver), np.nan)
    margin_grid = np.full((n_img, n_ver), np.nan)
    for r, image_name in enumerate(order_acc):
        sub = df[df[GROUP] == image_name].set_index("version")
        for c, v in enumerate(versions):
            if v in sub.index:
                grid[r, c] = sub.loc[v, "correctness"]
                margin_grid[r, c] = sub.loc[v, "generated_reward_margin"]

    fig, (ax_grid, ax_bar) = plt.subplots(
        1, 2, figsize=(10, 0.6 * n_img + 2), sharey=True,
        gridspec_kw={"width_ratios": [3, 1], "wspace": 0.05},
        constrained_layout=True,
    )

    cmap = ListedColormap([INCORRECT_COLOR, CORRECT_COLOR])
    ax_grid.imshow(grid, cmap=cmap, vmin=0, vmax=1, aspect="auto",
                  origin="lower", extent=(-0.5, n_ver - 0.5, -0.5, n_img - 0.5))

    for r in range(n_img):
        for c in range(n_ver):
            if not np.isnan(margin_grid[r, c]):
                ax_grid.text(c, r, f"{margin_grid[r, c]:+.2f}", ha="center", va="center",
                           fontsize=8.5, color="white", fontweight="bold")

    ax_grid.set_xticks(range(n_ver))
    ax_grid.set_xticklabels([f"Paraphrase {v}" for v in versions])
    ax_grid.set_yticks(range(n_img))
    ax_grid.set_yticklabels([_short_label(n) for n in order_acc])
    ax_grid.set_title("Correct (teal) vs. incorrect (coral) sign, per run")
    ax_grid.set_xticks(np.arange(-0.5, n_ver, 1), minor=True)
    ax_grid.set_yticks(np.arange(-0.5, n_img, 1), minor=True)
    ax_grid.grid(which="minor", color="white", linewidth=2)
    ax_grid.tick_params(which="minor", length=0)

    acc_vals = acc_by_image.loc[order_acc].values
    bar_colors = [CORRECT_COLOR if a >= 0.5 else INCORRECT_COLOR for a in acc_vals]
    ax_bar.barh(range(n_img), acc_vals, color=bar_colors, alpha=0.85, height=0.6)
    for r, a in enumerate(acc_vals):
        n_correct = int(round(a * n_ver))
        ax_bar.text(min(a + 0.04, 0.72), r, f"{n_correct}/{n_ver}", va="center", fontsize=9)
    ax_bar.set_xlim(0, 1.05)
    ax_bar.set_xlabel("Accuracy")
    ax_bar.set_title("Per-image accuracy")
    ax_bar.spines["top"].set_visible(False)
    ax_bar.spines["right"].set_visible(False)
    ax_bar.axvline(0.5, color="#888888", linewidth=0.8, linestyle=":")

    overall_acc = df["correctness"].mean()
    overall_n = df["correctness"].sum()
    fig.suptitle(f"Overall sign correctness: {overall_acc:.0%}  ({overall_n:.0f}/{len(df)} runs)",
               fontsize=12, fontweight="bold")

    legend_handles = [
        Patch(facecolor=CORRECT_COLOR, label="Correct sign"),
        Patch(facecolor=INCORRECT_COLOR, label="Incorrect sign"),
    ]
    fig.legend(handles=legend_handles, loc="lower center", ncol=2, frameon=False)

    if savepath:
        fig.savefig(savepath, dpi=150)
    return fig, (ax_grid, ax_bar)


# ---------------------------------------------------------------
# SUMMARY TABLE + HEADLINE METRICS + FAILURE INSPECTION
# ---------------------------------------------------------------
def summarize_per_image(df, order):
    rows = []
    for image_name in order:
        sub = df[df[GROUP] == image_name]
        vals = sub["generated_reward_margin"].values
        rows.append(dict(
            image_name=image_name,
            mean_reward=vals.mean(),
            standard_deviation=vals.std(ddof=1),
            minimum_reward=vals.min(),
            maximum_reward=vals.max(),
            fraction_positive=(vals > 0).mean(),
            accuracy=sub["correctness"].mean(),
        ))
    return pd.DataFrame(rows).set_index("image_name")


def headline_metrics(df):
    return dict(
        mean_reward_margin=df["generated_reward_margin"].mean(),                       # R̄
        improvement_over_baseline=(df["generated_reward_margin"]
                                   - df["baseline_reward_margin"]).mean(),             # ΔR
        sign_accuracy=df["correctness"].mean(),                                        # actual field, not a proxy
        caption_distance=df["caption_distance"].mean(),                                # D_text
        baseline_caption_distance=df["baseline_distance"].mean(),                      # for comparison
    )


def inspect_incorrect(df, n=5):
    """Pull the captions for rows where the sign came out wrong, for spot-checking."""
    cols = ["image_name", "version", "generated_reward_margin", "caption_distance",
            "positive", "negative"]
    return df[df["correctness"] == 0][cols].head(n)


if __name__ == "__main__":
    fig_generated_vs_baseline(df, order, color_of, "fig1_generated_vs_baseline.png")
    fig_similarity_dumbbell(df, order, color_of, "fig2_similarity_dumbbell.png")
    fig_caption_collapse(df, order, color_of, "fig3_caption_collapse.png")
    fig_stability(df, order, "fig4_stability.png")
    fig_correctness(df, "fig5_correctness.png")

    print("\nPer-image summary:\n", summarize_per_image(df, order))
    print("\nHeadline metrics:\n", headline_metrics(df))
    print("\nIncorrect-sign examples to spot-check:\n", inspect_incorrect(df))