"""Questions that need many runs: which of two settings is better, what one setting does, training.

Used by the UI and by train.py. No graphics.
"""

from dataclasses import dataclass, replace

import numpy as np

from .config import COPY_PATHOGEN
from .evolution import FINAL_WORLDS, shrink, train
from .families import PathogenSets, make_pathogen_sets, make_worlds
from .scoring import OWN_PATTERNS, World, evaluate, evaluate_all, join, mean_and_margin, split

SHARES = ("speed_share", "lifetime_share", "accuracy_share")
CHECK_EVERY = 2  # test every second generation's best design, for the learning curve
CURVE_WORLDS = 120


def effort(config, worlds):
    """How long runs take, roughly: every square of every world counts."""
    return worlds * config.world.size**2


def with_value(config, key, value):
    """A copy with another value for "section.name". Raises ValueError if it does not fit the rest."""
    section, name = key.split(".")
    changes = {name: value}
    if name in SHARES:  # the other two get what is left, in proportion to what they had
        others = {other: getattr(config.machine, other) for other in SHARES if other != name}
        total = sum(others.values())
        changes |= {o: (1 - value) * (s / total if total else 0.5) for o, s in others.items()}
    return replace(config, **{section: replace(getattr(config, section), **changes)})


def summary(result, penalty):
    """[average, margin] of everything that is measured."""
    columns = {"score": result.scores(penalty), "cleared": result.cleared, "killed": result.killed}
    return {name: [float(n) for n in mean_and_margin(values)] for name, values in columns.items()}


def _evaluate_or_explain(config, worlds):
    try:
        return evaluate(config, worlds)
    except ValueError as error:  # for example no receptors left after the check for healthy cells
        return str(error)


def measure(configs, seeds, pool):
    """Run every config on the same seeds. Returns Results, or a text if a config is impossible."""
    # The world with one's own patterns, if there are any, instead of always random ones.
    chunks = split([World(seed, OWN_PATTERNS, OWN_PATTERNS) for seed in seeds])
    jobs = [(config, chunk) for config in configs for chunk in chunks]
    parts = list(pool.map(_evaluate_or_explain, *zip(*jobs)))
    results = []
    for i in range(len(configs)):
        mine = parts[i * len(chunks) : (i + 1) * len(chunks)]
        results.append(next((part for part in mine if isinstance(part, str)), None) or join(mine))
    return results


def compare_two(a, b, pool):
    """Which of two settings gets the better score, on the same worlds."""
    seeds, penalty = range(a.seed, a.seed + a.scoring.worlds), a.scoring.penalty
    results = measure([a, b], seeds, pool)
    for letter, result in zip("AB", results):
        if isinstance(result, str):
            raise ValueError(f"{letter} cannot run: {result}")
    # Both had the same worlds, so luck that hits both of them cancels out in the difference.
    difference = results[1].scores(penalty) - results[0].scores(penalty)
    return {
        "worlds": len(seeds),
        "sides": [summary(result, penalty) for result in results],
        "difference": [float(n) for n in mean_and_margin(difference)],
    }


def sweep(config, key, values, rules, pool):
    """Try every value of one setting, once per attack rule."""
    worlds, penalty = config.scoring.worlds, config.scoring.penalty
    lines, variants = [], {}
    for rule in rules:
        points = []
        for value in values:
            point = {"value": value}
            points.append(point)
            try:
                variants[rule, value] = point, with_value(with_value(config, "machine.rule", rule), key, value)
            except ValueError as error:
                point["problem"] = str(error)
        lines.append({"rule": rule, "points": points, "best": None})
    if not variants:
        raise ValueError(lines[0]["points"][0]["problem"])

    seeds = range(config.seed, config.seed + worlds)
    results = measure([variant for _, variant in variants.values()], seeds, pool)
    for (point, _), result in zip(variants.values(), results):
        point.update({"problem": result} if isinstance(result, str) else summary(result, penalty))

    # The best of many values was partly lucky, so it is scored again on worlds that played no part in the choice.
    winners = {}
    for line in lines:
        possible = [point for point in line["points"] if "score" in point]
        if possible:
            winners[line["rule"]] = line, max(possible, key=lambda point: point["score"][0])["value"]
    if not winners:
        raise ValueError(lines[0]["points"][0]["problem"])
    fresh = measure(
        [variants[rule, value][1] for rule, (_, value) in winners.items()],
        range(config.seed + worlds, config.seed + 2 * worlds), pool,
    )
    for (line, value), result in zip(winners.values(), fresh):
        if not isinstance(result, str):
            line["best"] = {"value": value} | summary(result, penalty)
    return {"key": key, "worlds": worlds, "lines": lines}


def sweep_effort(config, key, values, rules):
    sizes = values if key == "world.size" else [config.world.size] * len(values)
    return config.scoring.worlds * len(rules) * (sum(size**2 for size in sizes) + max(sizes) ** 2)


# Training


def agreeing_bits(a, b):
    return 16 - (a ^ b).bit_count()


def shared_bits(design, sets):
    """How many bits both receptors share with every known pattern, as {name: (receptor 1, receptor 2)}."""
    patterns = {"healthy cells": sets.template}
    patterns |= {f"family {i}": pattern for i, pattern in enumerate(sets.patterns, 1)}
    return {
        name: tuple(agreeing_bits(r, p) for r, p in zip(design.receptors, pattern))
        for name, pattern in patterns.items()
    }


def reference_designs(config, sets):
    """Hand-made designs to compare with, using the hand-set budget."""
    return {
        "Given the enemy's markers": replace(
            config.machine, receptors=COPY_PATHOGEN, rule="AND", threshold=14
        ),
        # The opposite of the healthy pattern matches exactly where a marker differs from it.
        "Attacks what isn't healthy": replace(
            config.machine,
            receptors=tuple(t ^ 0xFFFF for t in sets.template),
            rule="AND",
            threshold=4,
        ),
    }


@dataclass(frozen=True)
class TrainingReport:
    sets: PathogenSets
    best: object  # the final design, a MachineConfig
    history: list
    curve: dict  # {generation: [(score, margin) on training pathogens, the same on unseen members]}
    table: dict  # {design: {pathogen set: Results}}


def _checked(generations):
    return [n for n in range(1, generations + 1) if n % CHECK_EVERY == 1 or n == generations]


def train_and_test(config, pool, on_generation=lambda generation: None, on_testing=lambda: None):
    """Evolves a design and tests it on pathogens it has never met."""
    sets = make_pathogen_sets(config)
    best, history = train(config, sets, pool, on_generation)

    # Everything below only measures. Nothing here influences the design.
    on_testing()
    rng = np.random.default_rng([config.seed, 3])
    checked = [history[n - 1] for n in _checked(len(history))]
    curve_configs = [replace(config, machine=g.best) for g in checked]
    columns = [
        evaluate_all(curve_configs, make_worlds(sets.template, pathogens, CURVE_WORLDS, rng), pool)
        for pathogens in (sets.training, sets.unseen_members)
    ]
    penalty = config.scoring.penalty
    curve = {
        g.number: [mean_and_margin(column[i].scores(penalty)) for column in columns]
        for i, g in enumerate(checked)
    }

    designs = {"Evolved": best, **reference_designs(config, sets)}
    table = {name: {} for name in designs}
    for set_name, pathogens in {
        "Used in training": sets.training,
        "Unseen members": sets.unseen_members,
        "Unseen families": sets.unseen_families,
    }.items():
        worlds = make_worlds(sets.template, pathogens, config.scoring.worlds, rng)
        results = evaluate_all([replace(config, machine=d) for d in designs.values()], worlds, pool)
        for name, result in zip(designs, results):
            table[name][set_name] = result
    return TrainingReport(sets, best, history, curve, table)


def training_effort(config):
    t, small = config.training, shrink(config, config.training.world_size)
    learning = t.generations * (t.population + 1) * t.worlds + (t.survivors + 1) * FINAL_WORLDS
    testing = 2 * len(_checked(t.generations)) * CURVE_WORLDS + 3 * 3 * config.scoring.worlds
    return effort(small, learning) + effort(config, testing)


def against_unseen_pathogen(config, report):
    """Settings that show the final design against a pathogen it never met in training."""
    return replace(
        config,
        world=replace(config.world, template=report.sets.template),
        pathogen=replace(config.pathogen, markers=report.sets.unseen_members[0]),
        machine=report.best,
    )
