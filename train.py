"""Evolves a machine design and tests it on pathogens it has never met.

    python train.py                     uses config/default.toml
    python train.py my_settings.toml    uses your own settings

Writes to results/:
    training.png        learning curve and final test
    training.csv        the best design of every generation
    best_design.toml    the final design against an unseen pathogen. To watch it, copy it
                        to config/own/ and choose it under "My scenarios" in the UI.
"""

import csv
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

from immunosim.config import DEFAULT_PATH, load_config, save_config
from immunosim.experiments import against_unseen_pathogen, shared_bits, train_and_test
from immunosim.families import make_pathogen_sets
from immunosim.scoring import make_pool, mean_and_margin

OUTPUT = Path(__file__).parent / "results"

INK, MUTED, GRIDLINE = "#191919", "#666666", "#e7e7e7"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"


def describe(design, config, sets):
    c = replace(config, machine=design)
    lines = [
        f"Rule {design.rule}, threshold {design.threshold}",
        f"Budget: speed {design.speed_share:.0%}, lifetime {design.lifetime_share:.0%}, "
        f"accuracy {design.accuracy_share:.0%}",
        f"That buys {c.speed:.1f} steps per tick for {c.lifetime} ticks, misreading {c.misread:.1%} of bits",
        f"Alarm signals: {'on' if c.alarm.enabled else 'off'}",
        "Bits each receptor shares with the pattern of:",
    ]
    for name, shared in shared_bits(design, sets).items():
        lines.append(f"  {name:<14} receptor 1: {shared[0]:2d}   receptor 2: {shared[1]:2d}")
    return "\n".join(lines)


def save_history(history, curve, path):
    with open(path, "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(
            ["generation", "best_training_score", "median_training_score", "real_score_training",
             "real_score_unseen_members", "rule", "threshold", "receptor_1", "receptor_2",
             "speed_share", "lifetime_share", "accuracy_share"]
        )
        for g in history:
            real = [f"{v:.4f}" for v, _ in curve[g.number]] if g.number in curve else ["", ""]
            d = g.best
            writer.writerow(
                [g.number, f"{g.best_score:.4f}", f"{g.median_score:.4f}", *real, d.rule, d.threshold,
                 *(f"0x{r:04X}" for r in d.receptors),
                 *(f"{s:.3f}" for s in (d.speed_share, d.lifetime_share, d.accuracy_share))]
            )


def save_plot(curve, table, config, path):
    # Imported here so that the worker processes don't load graphics.
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (left, right) = plt.subplots(1, 2, figsize=(15, 6), facecolor="white")
    fig.subplots_adjust(left=0.05, right=0.98, top=0.76, bottom=0.12, wspace=0.14)
    fig.text(0.05, 0.94, "Can machines learn to recognise pathogens?", color=INK, fontsize=16, weight="bold")
    fig.text(
        0.05, 0.89,
        f"Score = infections cleared - {config.scoring.penalty:g} x healthy cells killed. "
        "Margins are 95%. A machine that does nothing scores 0. "
        f"Alarm signals {'on' if config.alarm.enabled else 'off'}.",
        color=MUTED, fontsize=10,
    )

    generations = list(curve)
    for i, (label, color, marker) in enumerate(
        [("Pathogens used in training", BLUE, "o"), ("Unseen members of the same families", ORANGE, "s")]
    ):
        points = [curve[g][i] for g in generations]
        means = [m for m, _ in points]
        left.fill_between(
            generations, [m - e for m, e in points], [m + e for m, e in points],
            color=color, alpha=0.18, lw=0,
        )
        left.plot(generations, means, color=color, lw=2, marker=marker, ms=7, mec="white", mew=1, label=label)
    left.set_title("Learning curve", loc="left", color=INK, fontsize=12, weight="bold", pad=34)
    left.set_xlabel("Generation", color=MUTED)
    left.legend(loc="lower left", bbox_to_anchor=(-0.01, 1.0), ncols=2, frameon=False, labelcolor=INK)

    set_names = list(next(iter(table.values())))
    width = 0.26
    for i, (design, color) in enumerate(zip(table, (BLUE, ORANGE, AQUA))):
        x = np.arange(len(set_names)) + (i - 1) * width
        means, margins = zip(*(mean_and_margin(table[design][s].scores(config.scoring.penalty)) for s in set_names))
        right.bar(x, means, width - 0.03, color=color, label=design)
        right.errorbar(x, means, margins, fmt="none", ecolor=INK, elinewidth=1, capsize=3)
        for xi, m, e in zip(x, means, margins):
            above = m >= 0
            right.annotate(
                f"{m:.2f}", (xi, m + e if above else m - e), xytext=(0, 4 if above else -4),
                textcoords="offset points", ha="center", va="bottom" if above else "top",
                color=INK, fontsize=10,
            )
    right.set_xticks(np.arange(len(set_names)), set_names)
    right.set_title("Final test", loc="left", color=INK, fontsize=12, weight="bold", pad=34)
    right.legend(loc="lower left", bbox_to_anchor=(-0.01, 1.0), ncols=3, frameon=False, labelcolor=INK)
    right.margins(y=0.12)

    for ax in (left, right):
        ax.axhline(0, color="#c2c2c2", lw=1)
        ax.grid(axis="y", color=GRIDLINE, lw=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(colors=MUTED, length=0)
        ax.spines[:].set_visible(False)
    right.tick_params(axis="x", colors=INK)
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main(config_path):
    config = load_config(config_path)
    sets = make_pathogen_sets(config)
    t = config.training
    print(
        f"Training on {len(sets.training)} pathogens from {config.families.count} families: "
        f"{t.generations} generations of {t.population} designs, {t.worlds} worlds each"
    )

    def show(g):
        d = g.best
        print(
            f"generation {g.number:3d}   best {g.best_score:+.2f}   median {g.median_score:+.2f}   "
            f"{d.rule} {d.threshold}",
            flush=True,
        )

    with make_pool() as pool:
        report = train_and_test(config, pool, show, lambda: print("Testing on unseen pathogens...", flush=True))
    best, table = report.best, report.table

    OUTPUT.mkdir(exist_ok=True)
    save_history(report.history, report.curve, OUTPUT / "training.csv")
    save_plot(report.curve, table, config, OUTPUT / "training.png")
    save_config(
        against_unseen_pathogen(config, report),
        OUTPUT / "best_design.toml",
        "Written by train.py: the evolved design against a pathogen it never met in training.",
    )

    print(f"\nEvolved design\n{describe(best, config, sets)}\n")
    print(f"{'design':<28}{'tested on':<18}{'cleared':>8}{'killed':>8}   score")
    for name, by_set in table.items():
        for set_name, result in by_set.items():
            score, margin = mean_and_margin(result.scores(config.scoring.penalty))
            print(
                f"{name:<28}{set_name:<18}{result.cleared.mean():>8.1%}{result.killed.mean():>8.1%}"
                f"   {score:+.3f} +/- {margin:.3f}"
            )
    print(f"\nFiles are in {OUTPUT}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else DEFAULT_PATH)
