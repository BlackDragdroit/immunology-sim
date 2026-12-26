"""Tests what mutation and memory change.

    python memory.py                     uses config/memory.toml
    python memory.py my_settings.toml    uses your own settings

Writes results/memory.png and results/memory.csv.
"""

import csv
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

from immunosim.config import COPY_PATHOGEN, DEFAULT_PATH, FROM_FIRST, NEW, VARIED, load_config
from immunosim.scoring import World, evaluate_all, make_pool, mean_and_margin
from immunosim.simulation import Simulation

MUTATION_RATES = (0.0, 0.01, 0.03, 0.1, 0.2)
THRESHOLDS = range(8, 14)
SECOND_PATHOGENS = {  # settings for [second_infection]
    "The same": {"markers": FROM_FIRST, "change": 0.0},
    "A relative\n(10% of bits differ)": {"markers": FROM_FIRST, "change": 0.1},
    "Unrelated": {"markers": NEW},
}
OUTPUT = Path(__file__).parent / "results"

INK, MUTED, GRIDLINE = "#191919", "#666666", "#e7e7e7"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"


def change(config, section, **changes):
    return replace(config, **{section: replace(getattr(config, section), **changes)})


def follow_infections(config, world):
    """Returns pathogens alive in every tick, and ticks until the second infection was cleared."""
    sim = Simulation(world.apply(config))
    sim.run()
    alive = np.zeros(config.run.max_ticks + 1)
    alive[: len(sim.history)] = [counts.pathogens for counts in sim.history]
    start = config.second_infection.tick
    cleared = np.flatnonzero(alive[start + 1 :] == 0)
    longest = config.run.max_ticks - start
    return alive, cleared[0] + 1 if len(cleared) else longest


def run_memory(config, worlds, pool):
    """{(second pathogen, with memory): (pathogens alive per world and tick, ticks to clear)}"""
    cases = {}
    for name, second in SECOND_PATHOGENS.items():
        for memory in (False, True):
            case = change(config, "second_infection", enabled=True, **second)
            cases[name, memory] = case if memory else change(case, "learning", remember=0.0)
    jobs = [(case, world) for case in cases.values() for world in worlds]
    parts = list(pool.map(follow_infections, *zip(*jobs), chunksize=10))
    results = {}
    for i, key in enumerate(cases):
        alive, ticks = zip(*parts[i * len(worlds) : (i + 1) * len(worlds)])
        results[key] = np.array(alive), np.array(ticks, dtype=float)
    return results


def run_mutation(config, worlds, pool):
    """Fixed machines that know the first pathogen against varied ones, for rising mutation rates."""
    config = change(config, "second_infection", enabled=False)
    designs = {
        "Fixed: all given the original pathogen's markers": change(
            config, "machine", receptors=COPY_PATHOGEN, rule="AND", threshold=14
        ),
        "Varied: random receptors": change(config, "machine", receptors=VARIED),
    }
    keys = [(name, rate) for name in designs for rate in MUTATION_RATES]
    configs = [change(designs[name], "pathogen", mutation_rate=rate) for name, rate in keys]
    return dict(zip(keys, evaluate_all(configs, worlds, pool)))


def run_caution(config, worlds, pool):
    configs = [change(config, "machine", threshold=t) for t in THRESHOLDS]
    return dict(zip(THRESHOLDS, evaluate_all(configs, worlds, pool)))


def save_table(memory, mutation, caution, penalty, path):
    with open(path, "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["experiment", "case", "measure", "mean", "margin"])

        def add(experiment, case, measure, values):
            writer.writerow([experiment, case, measure, *(f"{n:.4f}" for n in mean_and_margin(values))])

        for (name, has_memory), (_, ticks) in memory.items():
            case = f"{' '.join(name.split())}, {'memory' if has_memory else 'no memory'}"
            add("second infection", case, "ticks to clear", ticks)
        for experiment, results in (("mutation rate", mutation), ("threshold", caution)):
            for case, r in results.items():
                case = case if isinstance(case, int) else f"{case[0]}, {case[1]:g}"
                add(experiment, case, "cleared", r.cleared)
                add(experiment, case, "healthy killed", r.killed)
                add(experiment, case, "score", r.scores(penalty))


def save_plot(memory, mutation, caution, config, worlds, path):
    # Imported here so that the worker processes don't load graphics.
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    fig, axes = plt.subplots(2, 2, figsize=(15, 11), facecolor="white")
    fig.subplots_adjust(left=0.055, right=0.98, top=0.84, bottom=0.07, wspace=0.16, hspace=0.5)
    fig.text(0.055, 0.955, "Mutating pathogens and memory", color=INK, fontsize=16, weight="bold")
    fig.text(
        0.055, 0.93, f"Averages over {worlds} worlds. Margins are 95%.", color=MUTED, fontsize=10,
    )

    def titled(ax, title, xlabel, ylabel, legend_columns=2):
        ax.set_title(title, loc="left", color=INK, fontsize=12, weight="bold", pad=34)
        ax.set_xlabel(xlabel, color=MUTED)
        ax.set_ylabel(ylabel, color=MUTED)
        ax.legend(
            loc="lower left", bbox_to_anchor=(-0.01, 1.0), ncols=legend_columns, frameon=False, labelcolor=INK
        )
        ax.grid(axis="y", color=GRIDLINE, lw=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(colors=MUTED, length=0)
        ax.spines[:].set_visible(False)
        ax.set_ylim(bottom=0)

    def line(ax, x, values, color, marker, label):
        means, margins = np.array([mean_and_margin(v) for v in values]).T
        ax.fill_between(x, means - margins, means + margins, color=color, alpha=0.18, lw=0)
        ax.plot(x, means, color=color, lw=2, marker=marker, ms=7, mec="white", mew=1, label=label)

    styles = [(False, "Without memory", ORANGE), (True, "With memory", BLUE)]

    ax = axes[0, 0]
    same = next(iter(SECOND_PATHOGENS))
    for has_memory, label, color in styles:
        alive = memory[same, has_memory][0]
        means = alive.mean(axis=0)
        margins = 1.96 * alive.std(axis=0, ddof=1) / np.sqrt(len(alive))
        ax.fill_between(range(len(means)), means - margins, means + margins, color=color, alpha=0.18, lw=0)
        ax.plot(means, color=color, lw=2, label=label)
    ax.axvline(config.second_infection.tick, color=MUTED, lw=1, ls="--")
    ax.annotate(
        "same pathogen again", (config.second_infection.tick, 1), xycoords=("data", "axes fraction"),
        xytext=(-5, -4), textcoords="offset points", ha="right", va="top", color=MUTED,
    )
    titled(ax, "Two infections in a row", "Tick", "Pathogens alive")

    ax = axes[0, 1]
    for i, (has_memory, label, color) in enumerate(styles):
        x = np.arange(len(SECOND_PATHOGENS)) + (i - 0.5) * 0.36
        means, margins = np.array([mean_and_margin(memory[n, has_memory][1]) for n in SECOND_PATHOGENS]).T
        ax.bar(x, means, 0.33, color=color, label=label)
        ax.errorbar(x, means, margins, fmt="none", ecolor=INK, elinewidth=1, capsize=3)
        for xi, mean, margin in zip(x, means, margins):
            ax.annotate(
                f"{mean:.0f}", (xi, mean + margin), xytext=(0, 4), textcoords="offset points",
                ha="center", color=INK,
            )
    titled(ax, "How long the second infection lasts", "Second pathogen, compared with the first", "Ticks until cleared")
    ax.set_xticks(range(len(SECOND_PATHOGENS)), SECOND_PATHOGENS)
    ax.tick_params(axis="x", colors=INK)

    ax = axes[1, 0]
    for name, color, marker in zip(dict.fromkeys(n for n, _ in mutation), (AQUA, BLUE), ("s", "o")):
        line(ax, range(len(MUTATION_RATES)), [mutation[name, r].cleared for r in MUTATION_RATES], color, marker, name)
    titled(
        ax, "Can a pathogen escape by mutating? (first infection only)",
        "Chance for each marker bit to flip in every copy", "Infections cleared",
    )
    ax.set_xticks(range(len(MUTATION_RATES)), [f"{r:.0%}" for r in MUTATION_RATES])

    ax = axes[1, 1]
    penalty = config.scoring.penalty
    for label, color, marker, pick in (
        ("Both infections cleared", BLUE, "o", lambda r: r.cleared),
        ("Healthy cells killed", ORANGE, "s", lambda r: r.killed),
        (f"Score (penalty {penalty:g})", AQUA, "^", lambda r: r.scores(penalty)),
    ):
        line(ax, list(THRESHOLDS), [pick(caution[t]) for t in THRESHOLDS], color, marker, label)
    titled(
        ax, "How cautious should machines with memory be?",
        f"Threshold: bits that must match, rule {config.machine.rule} (aggressive on the left, cautious on the right)",
        "", legend_columns=3,
    )
    ax.set_xticks(list(THRESHOLDS))
    ax.axhline(0, color="#c2c2c2", lw=1)
    ax.set_ylim(min(0, ax.get_ylim()[0], *(caution[t].scores(penalty).mean() - 0.05 for t in THRESHOLDS)), 1.03)
    for ax in axes[1]:
        ax.yaxis.set_major_formatter(PercentFormatter(1))
    axes[1, 1].yaxis.set_major_formatter(lambda v, _: f"{v:.1f}")
    axes[1, 0].set_ylim(0, 1.03)
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main(config_path):
    config = load_config(config_path)
    worlds = [World(config.seed + i) for i in range(config.scoring.worlds)]
    with make_pool() as pool:
        print(f"Every case runs on the same {len(worlds)} worlds.\nSecond infection with and without memory...", flush=True)
        memory = run_memory(config, worlds, pool)
        print("Rising mutation rates...", flush=True)
        mutation = run_mutation(config, worlds, pool)
        print("From aggressive to cautious...", flush=True)
        caution = run_caution(config, worlds, pool)

    penalty = config.scoring.penalty
    OUTPUT.mkdir(exist_ok=True)
    save_table(memory, mutation, caution, penalty, OUTPUT / "memory.csv")
    save_plot(memory, mutation, caution, config, len(worlds), OUTPUT / "memory.png")

    print("\nTicks until the second infection was cleared:")
    for name in SECOND_PATHOGENS:
        without, with_memory = (memory[name, m][1] for m in (False, True))
        saved, margin = mean_and_margin(without - with_memory)
        print(
            f"  {' '.join(name.split()):<35} without memory {without.mean():4.0f}   with {with_memory.mean():4.0f}"
            f"   saved {saved:.0f} +/- {margin:.0f}"
        )
    for title, results in (("Mutation rate", mutation), ("Threshold", caution)):
        print(f"\n{title}:")
        for case, r in results.items():
            case = str(case) if isinstance(case, int) else f"{case[0]}, {case[1]:.0%}"
            score, margin = mean_and_margin(r.scores(penalty))
            print(
                f"  {case:<55} cleared {r.cleared.mean():6.1%}   healthy killed {r.killed.mean():6.1%}"
                f"   score {score:+.3f} +/- {margin:.3f}"
            )
    print(f"\nPlot and table are in {OUTPUT}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else DEFAULT_PATH.parent / "memory.toml")
