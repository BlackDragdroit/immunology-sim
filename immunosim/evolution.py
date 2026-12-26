"""Evolves machine designs: score them, keep the best, copy with changes, repeat.

A design is simply a MachineConfig. Evolution changes its receptors, threshold,
rule and budget shares. The number of machines and the release time stay fixed.
"""

from dataclasses import dataclass, replace

import numpy as np

from .config import RULES, MachineConfig
from .families import make_worlds
from .markers import BITS, random_bit_flips
from .scoring import evaluate_all

FINAL_WORLDS = 200


@dataclass(frozen=True)
class Generation:
    number: int
    best: MachineConfig
    # Training scores, which include partial credit:
    best_score: float
    median_score: float


def _with_shares(design, shares, **changes):
    speed, lifetime, accuracy = (float(s) for s in shares / shares.sum())
    return replace(
        design, speed_share=speed, lifetime_share=lifetime, accuracy_share=accuracy, **changes
    )


def random_design(base, rng):
    return _with_shares(
        base,
        rng.dirichlet((1, 1, 1)),  # a random split of the budget
        receptors=tuple(int(r) for r in rng.integers(0, 1 << BITS, size=2)),
        threshold=int(rng.integers(0, BITS + 1)),
        rule=str(rng.choice(RULES)),
    )


def mutate(design, training, rng):
    """A copy with small random changes."""
    flips = random_bit_flips((2,), training.bit_flip, rng)
    threshold = design.threshold
    if rng.random() < training.threshold_step:
        threshold = min(max(threshold + int(rng.choice((-1, 1))), 0), BITS)
    rule = str(rng.choice(RULES)) if rng.random() < training.rule_change else design.rule
    shares = np.array([design.speed_share, design.lifetime_share, design.accuracy_share])
    shares = np.maximum(shares + rng.normal(0, training.budget_step, 3), 0)
    return _with_shares(
        design,
        shares,
        receptors=tuple(int(r ^ f) for r, f in zip(design.receptors, flips)),
        threshold=threshold,
        rule=rule,
    )


def shrink(config, size):
    """A smaller world with the same number of machines per square, and the implant to scale."""
    share = (size / config.world.size) ** 2
    implant, learning = config.implant, config.learning
    if implant.enabled:
        implant = replace(
            implant,
            radius=int(implant.radius * size / config.world.size),
            bacteria=round(implant.bacteria * share),
            body_cells=round(implant.body_cells * share),
        )
    return replace(
        config,
        world=replace(config.world, size=size),
        machine=replace(config.machine, count=round(config.machine.count * share)),
        learning=replace(learning, max_copies=round(learning.max_copies * share)),
        implant=implant,
    )


def training_scores(results, untreated, penalty):
    """The normal score, but with partial credit for holding the infection down.

    With all-or-nothing credit, machines that never attack (score 0) beat every
    half-good design, and evolution gets stuck. So half of the credit is for clearing
    the infection and half for how much smaller it is than without any machines.
    """
    held_down = np.maximum(1 - results.pathogens / untreated.pathogens, 0)
    return (results.cleared + held_down) / 2 - penalty * results.killed


def train(config, sets, pool=None, on_generation=lambda generation: None):
    """Returns the final design and the history. Only ever uses sets.training."""
    training = config.training
    count_in_full_world = config.machine.count
    config = shrink(config, training.world_size)
    no_machines = replace(config.machine, count=0)
    rng = np.random.default_rng([config.seed, 2])

    def score(designs, count):
        # Everyone gets the same worlds, but they are new every time.
        # A design that was only lucky once will not stay on top.
        worlds = make_worlds(sets.template, sets.training, count, rng)
        *results, untreated = evaluate_all(
            [replace(config, machine=d) for d in (*designs, no_machines)], worlds, pool
        )
        penalty = config.scoring.penalty
        return np.array([training_scores(r, untreated, penalty).mean() for r in results])

    population = [random_design(config.machine, rng) for _ in range(training.population)]
    history = []
    for number in range(1, training.generations + 1):
        scores = score(population, training.worlds)
        order = np.argsort(-scores, kind="stable")
        survivors = [population[i] for i in order[: training.survivors]]
        history.append(
            Generation(
                number,
                replace(survivors[0], count=count_in_full_world),
                float(scores[order[0]]),
                float(np.median(scores)),
            )
        )
        on_generation(history[-1])
        children = [
            mutate(survivors[rng.integers(len(survivors))], training, rng)
            for _ in range(training.population - training.survivors)
        ]
        population = survivors + children

    # The last winner may have been lucky, so compare the survivors more carefully.
    winner = survivors[int(np.argmax(score(survivors, FINAL_WORLDS)))]
    return replace(winner, count=count_in_full_world), history
