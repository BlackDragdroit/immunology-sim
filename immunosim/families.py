"""One body, and the pathogen families that attack it."""

from dataclasses import dataclass

import numpy as np

from .markers import make_member, make_pathogen, make_template
from .scoring import World


@dataclass(frozen=True)
class PathogenSets:
    """Every pathogen is a pair of 16-bit numbers."""

    template: tuple[int, int]
    patterns: list  # the pattern of each training family
    training: list  # members used in training
    unseen_members: list  # other members of the same families
    unseen_families: list  # pathogens from completely different families


def _pair(markers):
    return tuple(int(m) for m in markers)


def make_pathogen_sets(config):
    families = config.families
    rng = np.random.default_rng([config.seed, 1])
    template = make_template(rng)

    def new_family():
        return make_pathogen(template, config.pathogen.disguise, rng)

    patterns = [new_family() for _ in range(families.count)]
    training, unseen_members = [], []
    used = set()
    for pattern in patterns:
        members = []
        while len(members) < families.training_members + families.unseen_members:
            member = _pair(make_member(pattern, families.member_variation, rng))
            if member not in used:  # so no test pathogen was ever seen in training
                used.add(member)
                members.append(member)
        training += members[: families.training_members]
        unseen_members += members[families.training_members :]

    return PathogenSets(
        template=_pair(template),
        patterns=[_pair(p) for p in patterns],
        training=training,
        unseen_members=unseen_members,
        unseen_families=[
            _pair(make_member(new_family(), families.member_variation, rng))
            for _ in range(families.unseen_families)
        ],
    )


def make_worlds(template, pathogens, count, rng):
    """Worlds that use the pathogens equally often, each with its own random cells."""
    order = [i % len(pathogens) for i in range(count)]
    if count % len(pathogens):  # not everyone gets the same number of turns, so draw lots
        shuffled = rng.permutation(len(pathogens))
        order = [int(shuffled[i]) for i in order]
    seeds = rng.integers(0, 2**31, size=count)
    return [World(int(seed), template, pathogens[i]) for seed, i in zip(seeds, order)]
