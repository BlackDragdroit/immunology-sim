"""Compares the rules ONE, OR and AND across thresholds.

    python compare.py                     uses config/default.toml
    python compare.py my_settings.toml    uses your own settings

Writes results/comparison.png and results/comparison.csv.
"""

import csv
import sys
from pathlib import Path

from immunosim.config import DEFAULT_PATH, RULES, load_config
from immunosim.scoring import (
    World,
    best_threshold,
    evaluate_all,
    make_pool,
    mean_and_margin,
    with_design,
)

THRESHOLDS = range(8, 17)
PENALTIES = (0, 0.5, 1, 2, 5)
OUTPUT = Path(__file__).parent / "results"

INK, MUTED, GRIDLINE = "#191919", "#666666", "#e7e7e7"
STYLES = {"ONE": ("#257de0", "o"), "OR": ("#f47230", "s"), "AND": ("#00b894", "^")}


def save_table(results, penalty, path):
    with open(path, "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(
            ["rule", "threshold", "cleared", "cleared_margin", "healthy_killed",
             "healthy_killed_margin", f"score_penalty_{penalty:g}", "score_margin"]
        )
        for (rule, threshold), result in results.items():
            columns = (result.cleared, result.killed, result.scores(penalty))
            numbers = [f"{n:.4f}" for values in columns for n in mean_and_margin(values)]
            writer.writerow([rule, threshold, *numbers])


def save_plot(results, config, path):
    # Imported here so that the worker processes don't load graphics.
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    penalty = config.scoring.penalty
    panels = [
        ("Infections cleared", lambda r: r.cleared),
        ("Healthy cells killed by machines", lambda r: r.killed),
        (f"Score = cleared - {penalty:g} x healthy killed", lambda r: r.scores(penalty)),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.6), facecolor="white")
    fig.subplots_adjust(left=0.05, right=0.98, top=0.74, bottom=0.17, wspace=0.2)

    for ax, (title, values) in zip(axes, panels):
        for rule, (color, marker) in STYLES.items():
            points = [mean_and_margin(values(results[rule, t])) for t in THRESHOLDS]
            means = [mean for mean, _ in points]
            ax.fill_between(
                THRESHOLDS, [m - e for m, e in points], [m + e for m, e in points],
                color=color, alpha=0.18, lw=0,
            )
            ax.plot(
                THRESHOLDS, means, color=color, lw=2, marker=marker, ms=8,
                mec="white", mew=1.2, label=rule,
            )
        ax.set_title(title, loc="left", color=INK, fontsize=12, weight="bold", pad=12)
        ax.set_xticks(list(THRESHOLDS))
        ax.set_xlabel("Threshold: bits that must match\n(aggressive on the left, cautious on the right)", color=MUTED)
        ax.grid(axis="y", color=GRIDLINE, lw=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(colors=MUTED, length=0)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color("#c2c2c2")
    for ax in axes[:2]:
        ax.set_ylim(-0.03, 1.03)
        ax.yaxis.set_major_formatter(PercentFormatter(1))

    # Ring the best threshold of each rule.
    for rule in RULES:
        t = best_threshold(results, rule, penalty)
        axes[2].plot(t, results[rule, t].scores(penalty).mean(), "o", ms=16, mfc="none", mec=INK, mew=1.3)

    fig.text(0.05, 0.94, "How cautious should the machines be?", color=INK, fontsize=16, weight="bold")
    fig.text(
        0.05, 0.89,
        f"Average over {config.scoring.worlds} worlds, the same for every design. "
        "Shading: 95% margin. Rings: best threshold for each rule. "
        "The machines know the pathogen's markers in advance.",
        color=MUTED, fontsize=10,
    )
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", ncols=3, frameon=False, labelcolor=INK,
               fontsize=12, bbox_to_anchor=(0.985, 0.985))
    fig.savefig(path, dpi=130)
    plt.close(fig)


def evaluate_designs(config, designs, seeds, pool):
    """Run every (rule, threshold) design on the same worlds."""
    configs = [with_design(config, *design) for design in designs]
    return dict(zip(designs, evaluate_all(configs, [World(seed) for seed in seeds], pool)))


def main(config_path):
    config = load_config(config_path)
    with make_pool() as pool:
        compare(config, pool)


def compare(config, pool):
    worlds = config.scoring.worlds
    designs = [(rule, t) for rule in RULES for t in THRESHOLDS]

    print(f"Running {len(designs)} designs on {worlds} worlds each...", flush=True)
    results = evaluate_designs(config, designs, range(config.seed, config.seed + worlds), pool)
    OUTPUT.mkdir(exist_ok=True)
    save_table(results, config.scoring.penalty, OUTPUT / "comparison.csv")
    save_plot(results, config, OUTPUT / "comparison.png")

    # Picking the best of many is a bit like training: the winner was partly lucky.
    # So the winners are scored again on worlds that played no part in the choice.
    penalties = sorted({*PENALTIES, config.scoring.penalty})
    winners = {(rule, p): best_threshold(results, rule, p) for rule in RULES for p in penalties}
    unique = sorted({(rule, t) for (rule, _), t in winners.items()})
    print(f"Checking {len(unique)} winning designs on {worlds} new worlds...", flush=True)
    fresh_seeds = range(config.seed + worlds, config.seed + 2 * worlds)
    fresh = evaluate_designs(config, unique, fresh_seeds, pool)

    print("\nBest threshold for each rule, scored on the new worlds:")
    print(f"{'penalty':>7}  {'rule':<4} {'threshold':>9} {'cleared':>8} {'killed':>8}  score")
    for p in penalties:
        for rule in RULES:
            t = winners[rule, p]
            result = fresh[rule, t]
            score, margin = mean_and_margin(result.scores(p))
            print(
                f"{p:>7g}  {rule:<4} {t:>9} {result.cleared.mean():>8.1%} "
                f"{result.killed.mean():>8.1%}  {score:+.3f} +/- {margin:.3f}"
            )
    print(f"\nPlot and table are in {OUTPUT}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else DEFAULT_PATH)
