"""Scores machine designs by running them on many worlds. No graphics."""

import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace

import numpy as np

from .config import RANDOM
from .simulation import Simulation

WORLDS_PER_JOB = 10
OWN_PATTERNS = None  # for World: use the patterns that the config has


@dataclass(frozen=True)
class World:
    """One test case. By default the seed also decides the body and the pathogen."""

    seed: int
    template: str | tuple[int, int] | None = RANDOM
    pathogen: str | tuple[int, int] | None = RANDOM

    def apply(self, config):
        world, pathogen = config.world, config.pathogen
        if self.template is not OWN_PATTERNS:
            world = replace(world, template=self.template)
        if self.pathogen is not OWN_PATTERNS:
            pathogen = replace(pathogen, markers=self.pathogen)
        return replace(config, seed=self.seed, world=world, pathogen=pathogen)


@dataclass(frozen=True)
class Results:
    """How one design did, with one entry per world."""

    cleared: np.ndarray  # 1 if every pathogen was gone at the end, otherwise 0
    killed: np.ndarray  # fraction of healthy cells killed by machines, 0 to 1
    pathogens: np.ndarray  # pathogens left at the end

    def scores(self, penalty):
        return self.cleared - penalty * self.killed


def score_so_far(sim, counts):
    """The score that this run would get if it ended with these counts."""
    killed = counts.healthy_killed_by_machines / max(1, sim.history[0].healthy)
    return float(counts.pathogens == 0) - sim.config.scoring.penalty * killed


def with_design(config, rule, threshold):
    return replace(config, machine=replace(config.machine, rule=rule, threshold=threshold))


def evaluate(config, worlds):
    """Run one design on every world."""
    cleared, killed, pathogens = [], [], []
    for world in worlds:
        sim = Simulation(world.apply(config))
        end = sim.skip_to_end()
        cleared.append(float(sim.cleared))
        killed.append(end.healthy_killed_by_machines / sim.history[0].healthy)
        pathogens.append(end.pathogens)
    return Results(np.array(cleared), np.array(killed), np.array(pathogens))


def make_pool(workers=None):
    """Worker processes for evaluate_all. Leaves two processor cores free by default."""
    return ProcessPoolExecutor(workers or max(1, (os.cpu_count() or 1) - 2))


def split(worlds):
    """Portions of worlds for the worker processes."""
    return [worlds[i : i + WORLDS_PER_JOB] for i in range(0, len(worlds), WORLDS_PER_JOB)]


def join(parts):
    """The Results of all portions as one."""
    return Results(*(np.concatenate([getattr(p, name) for p in parts]) for name in ("cleared", "killed", "pathogens")))


def evaluate_all(configs, worlds, pool=None):
    """Run every design on the same worlds. Returns one Results per design."""
    chunks = split(worlds)
    jobs = [(config, chunk) for config in configs for chunk in chunks]
    run_all = pool.map if pool else map
    parts = list(run_all(evaluate, *zip(*jobs)))

    return [join(parts[i * len(chunks) : (i + 1) * len(chunks)]) for i in range(len(configs))]


def mean_and_margin(values):
    """The average, and how far off it could be by luck (95% margin)."""
    return values.mean(), 1.96 * values.std(ddof=1) / np.sqrt(len(values))


def best_threshold(results, rule, penalty):
    """The threshold with the highest average score for this rule."""
    thresholds = [t for r, t in results if r == rule]
    return max(thresholds, key=lambda t: results[rule, t].scores(penalty).mean())
