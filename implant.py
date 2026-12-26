"""Who wins the race for an implant's surface: bacteria or body cells?

    python implant.py                     uses config/implant.toml
    python implant.py my_settings.toml    uses your own settings

Writes results/implant.png and results/implant.csv.
"""

import csv
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

from immunosim.config import DEFAULT_PATH, load_config
from immunosim.scoring import make_pool, mean_and_margin
from immunosim.simulation import Simulation

BACTERIA = (5, 20, 60, 150)
BODY_CELLS = (0, 20, 100, 500)
RELEASE_TICKS = (20, 100, 200, 300)
INVASION = (0.0, 0.1, 0.2, 0.5, 1.0)
THRESHOLDS = (8, 9, 10, 11, 12)
OUTPUT = Path(__file__).parent / "results"

INK, MUTED, GRIDLINE = "#191919", "#666666", "#e7e7e7"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"


def change(config, section, **changes):
    return replace(config, **{section: replace(getattr(config, section), **changes)})


def race(config):
    """Runs one world.

    Returns the share of the implant held by body cells and by bacteria in every tick,
    whether all bacteria were cleared, and healthy cells killed by machines as a share
    of the healthy cells at the start.
    """
    sim = Simulation(config)
    sim.run()
    squares = np.count_nonzero(sim.implant)
    held = np.array([(c.healthy_on_implant, c.pathogens_on_implant) for c in sim.history]) / squares
    # A run can end early, once nothing changes any more.
    held = np.pad(held, ((0, config.run.max_ticks + 1 - len(held)), (0, 0)), mode="edge")
    killed = sim.history[-1].healthy_killed_by_machines / sim.history[0].healthy
    return held[:, 0], held[:, 1], float(sim.cleared), killed


class Results:
    """How one case did, with one entry per world."""

    def __init__(self, runs):
        self.cells, self.bacteria, self.cleared, self.killed = (np.array(part) for part in zip(*runs))
        self.covered = self.cells[:, -1]

    def scores(self, penalty):
        return self.cleared - penalty * self.killed


def make_experiments(config):
    """{experiment: {(line in the plot, position on the x-axis): settings}}"""

    def without_machines(c):
        return change(c, "machine", count=0)

    def both(setting, values):
        cases = {("With machines", v): change(config, "implant", **{setting: v}) for v in values}
        return cases | {("Without machines", v): without_machines(c) for (_, v), c in cases.items()}

    no_slime = change(config, "implant", shield=0.0)
    return {
        "race": {("With machines", ""): config, ("Without machines", ""): without_machines(config)},
        "bacteria at the start": both("bacteria", BACTERIA),
        "body cells at the start": both("body_cells", BODY_CELLS),
        "arrival of the machines": {
            (name, tick): change(c, "machine", release_tick=tick)
            for name, c in (("With slime", config), ("Without slime", no_slime))
            for tick in RELEASE_TICKS
        },
        "invasion": {("With machines", v): change(config, "implant", invasion=v) for v in INVASION},
        "threshold": {("With machines", t): change(config, "machine", threshold=t) for t in THRESHOLDS},
    }


def run_experiments(config, pool):
    experiments = make_experiments(config)
    # Some cases appear in several experiments, but only need to run once.
    cases = list(dict.fromkeys(case for cases in experiments.values() for case in cases.values()))
    worlds = config.scoring.worlds
    # Every case runs on the same worlds.
    jobs = [replace(case, seed=config.seed + i) for case in cases for i in range(worlds)]
    print(f"{len(cases)} cases on the same {worlds} worlds...", flush=True)
    runs = list(pool.map(race, jobs, chunksize=5))
    results = {case: Results(runs[i * worlds : (i + 1) * worlds]) for i, case in enumerate(cases)}
    return {
        name: {key: results[case] for key, case in cases.items()} for name, cases in experiments.items()
    }


def measures(result, penalty):
    """covered: share of the implant held by body cells at the end.
    bacteria: share held by bacteria, averaged over all ticks.
    """
    return {
        "covered": result.covered,
        "bacteria": result.bacteria.mean(axis=1),
        "cleared": result.cleared,
        "killed": result.killed,
        "score": result.scores(penalty),
    }


def report(experiments, penalty, path):
    """Prints every result and saves them as a table."""
    with open(path, "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["experiment", "line", "value", "measure", "mean", "margin"])
        for name, results in experiments.items():
            print(f"\n{name.capitalize()}:")
            for (line, value), result in results.items():
                texts = []
                for measure, values in measures(result, penalty).items():
                    mean, margin = mean_and_margin(values)
                    writer.writerow([name, line, value, measure, f"{mean:.4f}", f"{margin:.4f}"])
                    number = f"{mean:+.2f} +/- {margin:.2f}" if measure == "score" else f"{mean:4.0%} +/- {margin:3.0%}"
                    texts.append(f"{measure} {number}")
                print(f"  {line:<17}{value!s:>5}   " + "   ".join(texts))


def save_plot(experiments, config, path):
    # Imported here so that the worker processes don't load graphics.
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    penalty = config.scoring.penalty
    fig, axes = plt.subplots(2, 3, figsize=(19, 11), facecolor="white")
    fig.subplots_adjust(left=0.045, right=0.985, top=0.83, bottom=0.07, wspace=0.17, hspace=0.52)
    fig.text(0.045, 0.955, "The race for the implant", color=INK, fontsize=17, weight="bold")
    fig.text(
        0.045, 0.93,
        f"Averages over {config.scoring.worlds} worlds, measured at tick {config.run.max_ticks} unless the x-axis shows ticks. "
        "Shaded bands are 95% margins.",
        color=MUTED, fontsize=10.5,
    )

    def finish(ax, title, xlabel, ylabel, columns=2, pad=32):
        ax.set_title(title, loc="left", color=INK, fontsize=12.5, weight="bold", pad=pad)
        ax.set_xlabel(xlabel, color=MUTED)
        ax.set_ylabel(ylabel, color=MUTED)
        ax.legend(
            loc="lower left", bbox_to_anchor=(-0.01, 1.0), ncols=columns, frameon=False, labelcolor=INK,
            columnspacing=1.4,
        )
        ax.grid(axis="y", color=GRIDLINE, lw=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(colors=MUTED, length=0)
        ax.spines[:].set_visible(False)
        ax.set_ylim(0, 1.03)
        ax.yaxis.set_major_formatter(PercentFormatter(1))

    def draw(ax, x, values, color, label, marker=None, style="-"):
        values = np.array(values)
        means = values.mean(axis=1)
        margins = 1.96 * values.std(axis=1, ddof=1) / np.sqrt(values.shape[1])
        ax.fill_between(x, means - margins, means + margins, color=color, alpha=0.16, lw=0)
        ax.plot(x, means, color=color, lw=2, ls=style, marker=marker, ms=7, mec="white", mew=1, label=label)

    def draw_cases(ax, name, line, pick, color, label, marker, style="-"):
        """One line; its cases are evenly spaced on the x-axis."""
        cases = {value: result for (its_line, value), result in experiments[name].items() if its_line == line}
        draw(ax, range(len(cases)), [pick(r) for r in cases.values()], color, label, marker, style)
        ax.set_xticks(range(len(cases)), [f"{v:g}" for v in cases])

    def covered(result):
        return result.covered

    ax = axes[0, 0]
    ticks = range(config.run.max_ticks + 1)
    for line, style in (("With machines", "-"), ("Without machines", "--")):
        result = experiments["race"][line, ""]
        draw(ax, ticks, result.cells.T, BLUE, f"Body cells, {line.lower()}", style=style)
        draw(ax, ticks, result.bacteria.T, ORANGE, f"Bacteria, {line.lower()}", style=style)
    finish(ax, "The race", "Tick", "Share of the implant", pad=48)

    for ax, name, title, xlabel in (
        (axes[0, 1], "bacteria at the start", "More bacteria at the start", "Bacteria on the implant at the start"),
        (axes[0, 2], "body cells at the start", "A head start for body cells", "Body cells on the implant at the start"),
    ):
        draw_cases(ax, name, "With machines", covered, BLUE, "With machines", "o")
        draw_cases(ax, name, "Without machines", covered, ORANGE, "Without machines", "s", "--")
        finish(ax, title, xlabel, "Implant covered by body cells")

    ax = axes[1, 0]
    for tick, color in ((RELEASE_TICKS[0], BLUE), (RELEASE_TICKS[-1], ORANGE)):
        for line, style in (("With slime", "-"), ("Without slime", "--")):
            result = experiments["arrival of the machines"][line, tick]
            draw(ax, ticks, result.bacteria.T, color, f"Arrival at {tick}, {line.lower()}", style=style)
    finish(ax, "Slime and late machines", "Tick", "Bacteria, share of the implant", pad=48)
    ax.set_ylim(0, 0.62)

    ax = axes[1, 1]
    draw_cases(ax, "invasion", "With machines", lambda r: r.cleared, BLUE, "All bacteria cleared", "o")
    draw_cases(ax, "invasion", "With machines", covered, AQUA, "Implant covered by body cells", "^")
    finish(
        ax, "Quiet bacteria stay hidden",
        "How easily bacteria overrun body cells (0 = never, 1 = like empty squares)", "",
    )

    ax = axes[1, 2]
    for label, color, marker, pick in (
        ("All bacteria cleared", BLUE, "o", lambda r: r.cleared),
        ("Healthy killed", ORANGE, "s", lambda r: r.killed),
        (f"Score (penalty {penalty:g})", AQUA, "^", lambda r: r.scores(penalty)),
    ):
        draw_cases(ax, "threshold", "With machines", pick, color, label, marker)
    finish(
        ax, "How cautious should the machines be?",
        f"Threshold: bits that must match, rule {config.machine.rule} (aggressive left, cautious right)", "", columns=3,
    )
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.1f}")
    lowest = min(r.scores(penalty).mean() for r in experiments["threshold"].values())
    ax.set_ylim(min(0, lowest - 0.05), 1.03)
    ax.axhline(0, color="#c2c2c2", lw=1)
    fig.savefig(path, dpi=100)
    plt.close(fig)


def main(config_path):
    config = load_config(config_path)
    if not config.implant.enabled:
        raise SystemExit("This experiment needs an implant: set enabled = true in the [implant] section.")
    with make_pool() as pool:
        experiments = run_experiments(config, pool)
    OUTPUT.mkdir(exist_ok=True)
    report(experiments, config.scoring.penalty, OUTPUT / "implant.csv")
    save_plot(experiments, config, OUTPUT / "implant.png")
    print(f"\nPlot and table are in {OUTPUT}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else DEFAULT_PATH.parent / "implant.toml")
