"""Explains why machines attack one cell and leave another alone. Changes nothing in the world.

The decisions themselves are made in core.py. This file works out the same odds without luck.
"""

from math import comb

import numpy as np

from . import core
from .markers import BITS

KINDS = {core.EMPTY: "empty", core.HEALTHY: "healthy", core.PATHOGEN: "pathogen"}


def count_matches(receptors, markers):
    """How many of the 16 bits agree, for each of the two pairs of receptor and marker."""
    different = np.asarray(receptors).astype(np.uint16) ^ np.asarray(markers).astype(np.uint16)
    return BITS - np.bitwise_count(different).astype(np.int64)


def combine(first, second, rule):
    """The ONE, OR or AND rule for two chances (or for 0 and 1 as no and yes)."""
    if rule == "ONE":
        return first
    if rule == "OR":
        return 1 - (1 - first) * (1 - second)
    return first * second


def yes_chances(threshold, misread):
    """Entry m is the chance that a receptor says yes if m of the 16 bits really match."""
    def exactly(k, n, chance):
        return comb(n, k) * chance**k * (1 - chance) ** (n - k)

    return np.array([
        sum(
            exactly(read_right, m, 1 - misread) * exactly(read_wrong, BITS - m, misread)
            for read_right in range(m + 1)
            for read_wrong in range(BITS - m + 1)
            if read_right + read_wrong >= threshold
        )
        for m in range(BITS + 1)
    ])


def _fits(matches, machine):
    """Whether the rule says attack if every bit is read correctly."""
    yes = matches >= machine.threshold
    return combine(yes[..., 0].astype(int), yes[..., 1].astype(int), machine.rule).astype(bool)


def _chances(matches, config):
    says_yes = yes_chances(config.machine.threshold, config.misread)[matches]
    return combine(says_yes[..., 0], says_yes[..., 1], config.machine.rule)


def _compare(receptors, markers, config, slime=False):
    """One machine and one cell, bit by bit."""
    matches = count_matches(receptors, markers)
    chance = float(_chances(matches, config))
    return {
        "receptors": [int(r) for r in receptors],
        "markers": [int(m) for m in markers],
        "matches": matches.tolist(),
        "yes": (matches >= config.machine.threshold).tolist(),
        "fits": bool(_fits(matches, config.machine)),
        "chance": chance * (1 - config.implant.shield) if slime else chance,
    }


def _design(config):
    """The part of the settings that decides about an attack."""
    return {
        "rule": config.machine.rule,
        "threshold": config.machine.threshold,
        "misread": config.misread,
        "shield": config.implant.shield,
    }


def _receptors(machines):
    return np.stack([machines["receptor_1"], machines["receptor_2"]], axis=-1)


def explain_square(sim, row, col):
    """What is in this square, and which machine at work fits it best."""
    config, kind = sim.config, sim.kind[row, col]
    info = {
        "type": "square", "row": row, "col": col, "kind": KINDS[int(kind)],
        "on_implant": bool(sim.implant[row, col]), "design": _design(config),
    }
    if kind == core.EMPTY:
        return info
    markers, slime = sim.markers[row, col], bool(sim.slime[row, col])
    origins = [sim.template]
    if kind == core.PATHOGEN:
        origins = [sim.pathogen]
        if config.second_infection.enabled and sim.tick > config.second_infection.tick:
            origins.append(sim.second_pathogen)
    changed = min(2 * BITS - int(count_matches(origin, markers).sum()) for origin in origins)
    machines = sim.active_machines
    info |= {"slime": slime, "changed": changed, "at_work": len(machines), "fitting": 0, "best": None}
    if len(machines):
        matches = count_matches(_receptors(machines), markers)
        info["fitting"] = int(np.count_nonzero(_fits(matches, config.machine)))
        used = matches[:, :1] if config.machine.rule == "ONE" else matches
        # If two are equally good, the older one, so that the answer does not jump around.
        best = machines[np.lexsort((machines["number"], -used.sum(axis=1), -_chances(matches, config)))[0]]
        info["best"] = {"number": int(best["number"])} | _compare(_receptors(best), markers, config, slime)
    return info


def explain_machine(sim, number):
    """What this machine is doing, and what it would attack."""
    found = sim.machines[sim.machines["number"] == number]
    if not len(found):
        return {"type": "machine", "number": number, "gone": True}
    machine, config = found[0], sim.config
    receptors = _receptors(machine)
    pathogens = sim.markers[sim.kind == core.PATHOGEN]
    healthy = sim.markers[sim.kind == core.HEALTHY]
    common = sim.pathogen
    if len(pathogens):
        both = pathogens[:, 0].astype(np.uint32) << BITS | pathogens[:, 1]
        patterns, counts = np.unique(both, return_counts=True)
        pattern = int(patterns[counts.argmax()])
        common = np.array([pattern >> BITS, pattern & 0xFFFF])

    def fitting(cells):
        return int(np.count_nonzero(_fits(count_matches(receptors, cells), config.machine)))

    return {
        "type": "machine", "number": number, "gone": False, "design": _design(config),
        "resting": bool(machine["resting"]), "veteran": bool(machine["veteran"]),
        "ticks_left": max(0, int(machine["expiry"]) - sim.tick),
        "pathogens": len(pathogens), "pathogens_fitting": fitting(pathogens),
        "healthy": len(healthy), "healthy_fitting": fitting(healthy),
        "against_pathogen": _compare(receptors, common, config),
        "against_healthy": _compare(receptors, sim.template, config),
    }
