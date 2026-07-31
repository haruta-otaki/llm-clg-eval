"""
reward_analysis.py

Connects to the CLG-pair evaluation pipeline's real output and produces:
  1. reward_margin_by_scenario.png   - reward margin per scenario, VLM-RL baseline
                                       vs. CLIP-generated, edge colored by
                                       majority-vote correctness
  2. separation_plot.png            - caption text distance vs. mean reward
                                       margin, 18 points (one baseline +
                                       one generated average per scenario)
  3. stability_by_scenario.png      - mean reward margin per scenario across
                                       the 5 paraphrase runs, with the
                                       +-AMBIGUITY_THRESHOLD zone shaded and
                                       every bar's value labeled
  4. executive_summary.csv          - the per-scenario stats table (mean, SD,
                                       accuracy %, caption-distance stats,
                                       within-scenario r)

INPUTS
------
output.json      Required. Written by test.py's evaluate_pairs(). Must be the
                  list-based "results" schema (one row per scenario+version),
                  not the older dict-keyed schema that only kept the last
                  paraphrase run.
scenarios.json    Required, for ground truth only. output.json does not
                  currently save per-frame ground truth, so this script
                  reconstructs it from scenarios.json, matching by frame
                  index within each scenario. If a future version of
                  output.json DOES include a "ground_truth" field per row,
                  this script will use that instead and skip scenarios.json.
clg_pairs_N.json  NOT used. output.json already contains "positive",
                  "negative", "caption_distance", "generated_reward_margin",
                  and "correctness" per row - everything these 3 charts and
                  the table need. The clg_pairs files would only add value if
                  you wanted to inspect captions from a run that failed
                  before reaching evaluate_pairs(); that's outside this
                  script's scope.

Run:
    python3 reward_analysis.py
Output files are written next to output.json, in OUTPUT_PATH.
"""

import json
from pathlib import Path
from collections import defaultdict

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ---------------------------------------------------------------
# Paths - match test.py's convention. Edit if your layout differs.
# ---------------------------------------------------------------
OUTPUT_PATH = Path("/Users/harutaotaki/Desktop/llm-clg-eval/outputs/")
DATA_PATH = Path("/Users/harutaotaki/Desktop/llm-clg-eval/data/")

OUTPUT_JSON = OUTPUT_PATH / "output.json"
SCENARIOS_JSON = DATA_PATH / "scenarios.json"

# Must match the AMBIGUITY_THRESHOLD used when output.json was generated in
# test.py. Only used here to re-derive baseline labels/correctness, since
# test.py does not currently save those (see codebase audit, issue #10).
AMBIGUITY_THRESHOLD = 0.01

# Colors - kept consistent with the inline charts reviewed earlier in this
# project's thread, so figures here match what's already been discussed.
COLOR_BASELINE = "#2a78d6"     # blue
COLOR_GENERATED = "#4a3aa7"    # violet
COLOR_CORRECT = "#0ca30c"      # green edge
COLOR_INCORRECT = "#d03b3b"    # red edge
COLOR_POSITIVE_BAR = "#2a78d6"  # leans safe
COLOR_NEGATIVE_BAR = "#e34948"  # leans unsafe
COLOR_AMBIG_BAND = "#fac775"    # amber, matches --bg-warning family


def label_from_margin(margin: float, threshold: float = AMBIGUITY_THRESHOLD) -> str:
    if margin > threshold:
        return "safe"
    if margin < -threshold:
        return "unsafe"
    return "ambiguous"


# ---------------------------------------------------------------
# Loading
# ---------------------------------------------------------------
def load_results(output_json_path: Path) -> list[dict]:
    with output_json_path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    results = data["results"]
    if isinstance(results, dict):
        raise ValueError(
            "output.json's \"results\" is a dict, not a list. This is the "
            "pre-fix schema that only keeps the last paraphrase version - "
            "rerun evaluate_pairs() with the patched test.py before using "
            "this script."
        )
    return results


def load_ground_truth(scenarios_json_path: Path) -> dict[str, list[str]]:
    with scenarios_json_path.open("r", encoding="utf-8") as f:
        scenarios = json.load(f)

    ground_truth = {}
    for scenario in scenarios:
        name = scenario["scenario_id"]
        ground_truth[name] = [frame["ground_truth"] for frame in scenario["frames"]]
    return ground_truth


def resolve_ground_truth(row: dict, ground_truth_lookup: dict[str, list[str]]) -> list[str]:
    """Prefer ground_truth saved directly on the row; fall back to scenarios.json."""
    if "ground_truth" in row:
        return row["ground_truth"]
    return ground_truth_lookup[row["image_name"]]


# ---------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------
def aggregate(results: list[dict], ground_truth_lookup: dict[str, list[str]]):
    """
    Returns:
      gen_by_scenario: dict[scenario] -> {
          margins: all generated_reward_margin values across every version+frame,
          correct, total: pooled correctness counts,
          cap_dist_per_version: one caption_distance per version,
          mean_margin_per_version: one mean(generated_reward_margin) per version,
      }
      base_by_scenario: dict[scenario] -> {
          margins: the 5 (version-invariant) baseline_reward_margin values,
          correct, total: correctness counts against ground truth,
      }
    """
    gen_by_scenario = defaultdict(
        lambda: {"margins": [], "correct": 0, "total": 0,
                 "cap_dist_per_version": [], "mean_margin_per_version": []}
    )
    base_by_scenario = {}

    scenario_order = []

    for row in results:
        name = row["image_name"]
        if name not in scenario_order:
            scenario_order.append(name)

        d = gen_by_scenario[name]
        d["margins"].extend(row["generated_reward_margin"])
        d["correct"] += sum(row["correctness"])
        d["total"] += len(row["correctness"])
        d["cap_dist_per_version"].append(row["caption_distance"][0])
        d["mean_margin_per_version"].append(float(np.mean(row["generated_reward_margin"])))

        # Baseline margins are version-invariant (same fixed pair, same frames),
        # so only compute this once per scenario.
        if name not in base_by_scenario:
            gts = resolve_ground_truth(row, ground_truth_lookup)
            baseline_margins = row["baseline_reward_margin"]
            correct = sum(
                1 for bm, gt in zip(baseline_margins, gts)
                if label_from_margin(bm) == gt
            )
            base_by_scenario[name] = {
                "margins": baseline_margins,
                "correct": correct,
                "total": len(baseline_margins),
            }

    return gen_by_scenario, base_by_scenario, scenario_order


# ---------------------------------------------------------------
# Executive summary table
# ---------------------------------------------------------------
def build_executive_table(gen_by_scenario, base_by_scenario, scenario_order) -> pd.DataFrame:
    rows = []
    for name in scenario_order:
        g = gen_by_scenario[name]
        b = base_by_scenario[name]

        gen_margins = np.array(g["margins"])
        base_margins = np.array(b["margins"])
        cap_dist = np.array(g["cap_dist_per_version"])
        mean_margin_per_v = np.array(g["mean_margin_per_version"])

        gen_acc = 100 * g["correct"] / g["total"]
        base_acc = 100 * b["correct"] / b["total"]

        if cap_dist.std() > 0 and mean_margin_per_v.std() > 0:
            within_r = float(np.corrcoef(cap_dist, mean_margin_per_v)[0, 1])
        else:
            within_r = float("nan")

        rows.append({
            "scenario": name,
            "gen_mean": gen_margins.mean(),
            "gen_std": gen_margins.std(ddof=1),
            "gen_acc_pct": gen_acc,
            "base_mean": base_margins.mean(),
            "base_std": base_margins.std(ddof=1),
            "base_acc_pct": base_acc,
            "acc_delta_pp": gen_acc - base_acc,
            "capdist_mean": cap_dist.mean(),
            "capdist_std": cap_dist.std(ddof=1),
            "within_scenario_r": within_r,
        })

    df = pd.DataFrame(rows).set_index("scenario")

    # Pooled overall row
    all_gen = np.concatenate([np.array(gen_by_scenario[n]["margins"]) for n in scenario_order])
    all_base = np.concatenate([np.array(base_by_scenario[n]["margins"]) for n in scenario_order])
    total_gen_correct = sum(gen_by_scenario[n]["correct"] for n in scenario_order)
    total_gen_n = sum(gen_by_scenario[n]["total"] for n in scenario_order)
    total_base_correct = sum(base_by_scenario[n]["correct"] for n in scenario_order)
    total_base_n = sum(base_by_scenario[n]["total"] for n in scenario_order)

    all_cap_dist = np.concatenate(
        [np.array(gen_by_scenario[n]["cap_dist_per_version"]) for n in scenario_order]
    )
    all_mean_margin_per_v = np.concatenate(
        [np.array(gen_by_scenario[n]["mean_margin_per_version"]) for n in scenario_order]
    )
    pooled_r = float(np.corrcoef(all_cap_dist, all_mean_margin_per_v)[0, 1])

    df.loc["OVERALL (pooled)"] = {
        "gen_mean": all_gen.mean(),
        "gen_std": all_gen.std(ddof=1),
        "gen_acc_pct": 100 * total_gen_correct / total_gen_n,
        "base_mean": all_base.mean(),
        "base_std": all_base.std(ddof=1),
        "base_acc_pct": 100 * total_base_correct / total_base_n,
        "acc_delta_pp": 100 * total_gen_correct / total_gen_n - 100 * total_base_correct / total_base_n,
        "capdist_mean": float("nan"),
        "capdist_std": float("nan"),
        "within_scenario_r": pooled_r,
    }

    return df.round(4)


# ---------------------------------------------------------------
# Chart 1: reward margin by scenario, baseline vs generated
# ---------------------------------------------------------------
def plot_reward_by_scenario(gen_by_scenario, base_by_scenario, scenario_order, save_path: Path):
    fig, ax = plt.subplots(figsize=(11, 6), constrained_layout=True)
    x = np.arange(len(scenario_order))

    for xi, name in zip(x, scenario_order):
        b = base_by_scenario[name]
        base_mean = np.mean(b["margins"])
        base_edge = COLOR_CORRECT if b["correct"] / b["total"] >= 0.5 else COLOR_INCORRECT
        ax.scatter(xi - 0.15, base_mean, s=110, color=COLOR_BASELINE,
                   edgecolor=base_edge, linewidth=2, zorder=3)

        g = gen_by_scenario[name]
        gen_mean = np.mean(g["margins"])
        gen_edge = COLOR_CORRECT if g["correct"] / g["total"] >= 0.5 else COLOR_INCORRECT
        ax.scatter(xi + 0.15, gen_mean, s=110, color=COLOR_GENERATED,
                   edgecolor=gen_edge, linewidth=2, zorder=3)

    ax.axhline(0, color="#888888", linestyle="--", linewidth=1, zorder=1)
    ax.set_xticks(x)
    ax.set_xticklabels([n.replace("_", " ") for n in scenario_order], rotation=30, ha="right")
    ax.set_ylabel("Mean reward margin")
    ax.set_title("Reward margin by scenario: VLM-RL baseline vs. CLIP-generated")
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#e6e6e6", linewidth=0.8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    from matplotlib.lines import Line2D
    handles = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor=COLOR_BASELINE, markersize=10, label="VLM-RL baseline"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=COLOR_GENERATED, markersize=10, label="CLIP-generated (mean)"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="white", markeredgecolor=COLOR_CORRECT, markeredgewidth=2, markersize=10, label="Majority correct"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="white", markeredgecolor=COLOR_INCORRECT, markeredgewidth=2, markersize=10, label="Majority incorrect"),
    ]
    ax.legend(handles=handles, loc="best", frameon=False, fontsize=9)

    fig.savefig(save_path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------
# Chart 2: separation plot, 18 scenario-level averages
# ---------------------------------------------------------------
def plot_separation_18points(gen_by_scenario, base_by_scenario, scenario_order, save_path: Path):
    fig, ax = plt.subplots(figsize=(8, 6), constrained_layout=True)

    for name in scenario_order:
        b = base_by_scenario[name]
        base_mean = np.mean(b["margins"])
        base_edge = COLOR_CORRECT if b["correct"] / b["total"] >= 0.5 else COLOR_INCORRECT
        # baseline_distance isn't tracked per scenario in this aggregation by
        # default; recover it the same way caption_distance is recovered for
        # generated, from the first row's stored baseline_distance if present.
        ax.scatter(BASELINE_DISTANCE_LOOKUP.get(name, 0.283), base_mean, s=110,
                   color=COLOR_BASELINE, edgecolor=base_edge, linewidth=2, zorder=3)

        g = gen_by_scenario[name]
        gen_mean = np.mean(g["margins"])
        gen_dist = np.mean(g["cap_dist_per_version"])
        gen_edge = COLOR_CORRECT if g["correct"] / g["total"] >= 0.5 else COLOR_INCORRECT
        ax.scatter(gen_dist, gen_mean, s=110, color=COLOR_GENERATED,
                   edgecolor=gen_edge, linewidth=2, zorder=3)

    ax.axhline(0, color="#888888", linestyle="--", linewidth=1, zorder=1)
    ax.set_xlabel("Caption distance (text separation)")
    ax.set_ylabel("Mean reward margin")
    ax.set_title("Text separation vs. reward margin: 18 scenario-level averages")
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#e6e6e6", linewidth=0.8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    from matplotlib.lines import Line2D
    handles = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor=COLOR_BASELINE, markersize=10, label="VLM-RL baseline"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=COLOR_GENERATED, markersize=10, label="CLIP-generated (mean)"),
    ]
    ax.legend(handles=handles, loc="best", frameon=False, fontsize=9)

    fig.savefig(save_path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------
# Chart 3: paraphrase stability with ambiguity band
# ---------------------------------------------------------------
def plot_stability_with_band(gen_by_scenario, scenario_order, save_path: Path):
    n_scenarios = len(scenario_order)
    fig, axes = plt.subplots(n_scenarios, 1, figsize=(7, 1.1 * n_scenarios),
                             sharex=True, constrained_layout=True)

    for ax, name in zip(axes, scenario_order):
        margins = gen_by_scenario[name]["mean_margin_per_version"]
        versions = np.arange(len(margins))
        colors = [COLOR_POSITIVE_BAR if m >= 0 else COLOR_NEGATIVE_BAR for m in margins]

        ax.axhspan(-AMBIGUITY_THRESHOLD, AMBIGUITY_THRESHOLD, color=COLOR_AMBIG_BAND, alpha=0.5, zorder=1)
        ax.axhline(0, color="#888888", linewidth=0.8, zorder=2)
        bars = ax.bar(versions, margins, color=colors, width=0.5, zorder=3)

        for bar, val in zip(bars, margins):
            y = bar.get_height()
            offset = 0.008 if y >= 0 else -0.008
            va = "bottom" if y >= 0 else "top"
            ax.text(bar.get_x() + bar.get_width() / 2, y + offset, f"{val:+.3f}",
                    ha="center", va=va, fontsize=7.5, color="#555555")

        ax.set_ylabel(name.replace("_", "\n"), fontsize=8, rotation=0, ha="right", va="center")
        ax.set_yticks([])
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_visible(False)
        y_max = max(0.02, max(abs(m) for m in margins) * 1.35)
        ax.set_ylim(-y_max, y_max)

    axes[-1].set_xticks(np.arange(5))
    axes[-1].set_xticklabels([f"v{i}" for i in range(5)])
    axes[0].set_title(f"Paraphrase stability (shaded band = ambiguity zone, \u00b1{AMBIGUITY_THRESHOLD})",
                      fontsize=11, loc="left")

    fig.savefig(save_path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------
# Main
# ---------------------------------------------------------------
def main():
    results = load_results(OUTPUT_JSON)

    ground_truth_lookup = {}
    if not any("ground_truth" in row for row in results):
        ground_truth_lookup = load_ground_truth(SCENARIOS_JSON)

    global BASELINE_DISTANCE_LOOKUP
    BASELINE_DISTANCE_LOOKUP = {}
    for row in results:
        name = row["image_name"]
        if name not in BASELINE_DISTANCE_LOOKUP and "baseline_distance" in row:
            BASELINE_DISTANCE_LOOKUP[name] = row["baseline_distance"][0]

    gen_by_scenario, base_by_scenario, scenario_order = aggregate(results, ground_truth_lookup)

    table = build_executive_table(gen_by_scenario, base_by_scenario, scenario_order)
    table_path = OUTPUT_PATH / "executive_summary.csv"
    table.to_csv(table_path)
    print(table)
    print(f"\nSaved table to: {table_path}")

    plot_reward_by_scenario(gen_by_scenario, base_by_scenario, scenario_order,
                            OUTPUT_PATH / "reward_margin_by_scenario.png")
    plot_separation_18points(gen_by_scenario, base_by_scenario, scenario_order,
                             OUTPUT_PATH / "separation_plot.png")
    plot_stability_with_band(gen_by_scenario, scenario_order,
                             OUTPUT_PATH / "stability_by_scenario.png")

    print(f"Saved 3 figures to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()