"""Builds a world from a config and runs it tick by tick. No graphics."""

from dataclasses import dataclass, replace

import numpy as np

from . import core
from .config import COPY_PATHOGEN, FROM_FIRST, NEW, RANDOM, VARIED, Config
from .markers import make_healthy, make_pathogen, make_template, make_varied_receptors, random_bit_flips

RULE_CODES = {"ONE": core.ONE, "OR": core.OR, "AND": core.AND}

# Settings that can change in the middle of a run. All others shape the world at the start.
LIVE = {
    "pathogen": ("growth_rate", "mutation_rate"),
    "machine": ("rule", "threshold", "speed_share", "lifetime_share", "accuracy_share"),
    "budget": ("speed", "lifetime", "misread"),
    "alarm": ("enabled", "range", "fade", "follow", "detection"),
    "learning": ("multiply", "danger", "max_copies", "remember", "travel"),
    "implant": ("cell_growth", "invasion", "slime_neighbours", "shield"),
    "run": ("max_ticks",),
    "scoring": ("penalty",),
}


@dataclass(frozen=True)
class Counts:
    tick: int
    healthy: int
    pathogens: int
    active_machines: int
    # Running totals since tick 0:
    healthy_killed_by_machines: int
    healthy_lost_to_pathogens: int
    pathogens_killed: int
    # Resting until the next alarm:
    memory_machines: int
    # Who lives on the implant (0 without one); the rest of it is empty:
    healthy_on_implant: int
    pathogens_on_implant: int


class Simulation:
    def __init__(self, config: Config):
        self.config = config
        # Separate random streams: changing the machine design leaves the world unchanged.
        world_rng, self._spread_rng, self._machine_rng, second_rng, implant_rng = (
            np.random.default_rng(s) for s in np.random.SeedSequence(config.seed).spawn(5)
        )

        size = config.world.size
        if config.world.template == RANDOM:
            self.template = make_template(world_rng)
        else:
            self.template = np.array(config.world.template, dtype=np.uint16)
        if config.pathogen.markers == RANDOM:
            self.pathogen = make_pathogen(self.template, config.pathogen.disguise, world_rng)
        else:
            self.pathogen = np.array(config.pathogen.markers, dtype=np.uint16)
        self.kind = np.full((size, size), core.HEALTHY, dtype=np.uint8)
        self.markers = make_healthy(
            self.template, (size, size), config.world.healthy_variation, world_rng
        )
        self.implant = config.implant_mask
        if config.implant.enabled:
            self._place_implant(implant_rng)
        else:
            centre = size // 2
            core.infect(self.kind, self.markers, centre, centre, config.pathogen.patch_radius, *self.pathogen)

        second = config.second_infection
        self.second_place = second_rng.integers(0, size, size=2)
        if second.markers == FROM_FIRST:
            self.second_pathogen = self.pathogen ^ random_bit_flips((2,), second.change, second_rng)
        elif second.markers == NEW:
            self.second_pathogen = make_pathogen(self.template, config.pathogen.disguise, second_rng)
        else:
            self.second_pathogen = np.array(second.markers, dtype=np.uint16)

        # How much alarm signal is in each square. Stays 0 if the alarm is switched off.
        self.alarm = np.zeros((size, size))
        self._machines = self._make_machines()
        self._machine_count = len(self._machines) - config.learning.max_copies
        self._machines_numbered = 0
        self._number_new_machines()
        self._rules = self._make_rules()

        self.tick = 0
        self._totals = np.zeros(3, dtype=np.int64)  # see core.one_tick
        self.history = [self._count()]

    def _place_implant(self, rng):
        """A bare surface with a few scattered pathogens and healthy cells on it."""
        self.kind[self.implant] = core.EMPTY
        # Pathogens take places from the front and cells from the back of the same random
        # order, so changing the number of one does not move the other.
        places = rng.permutation(np.argwhere(self.implant))
        implant = self.config.implant
        rows, cols = places[: implant.bacteria].T
        self.kind[rows, cols] = core.PATHOGEN
        self.markers[rows, cols] = self.pathogen
        rows, cols = places[len(places) - implant.body_cells :].T
        self.kind[rows, cols] = core.HEALTHY

    def _make_machines(self):
        """All doses, followed by empty rows for copies."""
        machine, rng = self.config.machine, self._machine_rng
        doses = [0]
        if self.config.second_infection.enabled:
            doses.append(self.config.second_infection.tick)
        machines = np.zeros(len(doses) * machine.count + self.config.learning.max_copies, dtype=core.MACHINE)
        for i, infection_tick in enumerate(doses):
            dose = machines[i * machine.count : (i + 1) * machine.count]
            dose["row"], dose["col"] = rng.integers(0, self.config.world.size, size=(machine.count, 2)).T
            if machine.receptors == VARIED:
                receptors = make_varied_receptors(
                    self.template, machine.count, machine.rule,
                    machine.threshold - self.config.learning.self_margin, rng,
                )
            elif machine.receptors == COPY_PATHOGEN:
                receptors = np.tile(self.pathogen, (machine.count, 1))
            else:
                receptors = np.tile(np.array(machine.receptors), (machine.count, 1))
            dose["receptor_1"], dose["receptor_2"] = receptors.T
            dose["start"] = infection_tick + machine.release_tick
            dose["expiry"] = dose["start"] + self.config.lifetime
        return machines

    def _make_rules(self):
        c = self.config
        passes, share = c.alarm.drift
        return core.Rules(
            growth_rate=float(c.pathogen.growth_rate),
            mutation_rate=float(c.pathogen.mutation_rate),
            patch_radius=int(c.pathogen.patch_radius),
            second_tick=int(c.second_infection.tick) if c.second_infection.enabled else core.NEVER,
            second_row=int(self.second_place[0]),
            second_col=int(self.second_place[1]),
            second_marker_1=int(self.second_pathogen[0]),
            second_marker_2=int(self.second_pathogen[1]),
            signal=1.0 if c.alarm.enabled else 0.0,
            drift_passes=int(passes),
            drift_share=float(share),
            fade=float(c.alarm.fade),
            follow=float(c.alarm.follow) if c.alarm.enabled else 0.0,
            detection=float(c.alarm.detection),
            rule=RULE_CODES[c.machine.rule],
            threshold=int(c.machine.threshold),
            speed=float(c.speed),
            misread=float(c.misread),
            lifetime=int(c.lifetime),
            multiply=float(c.learning.multiply),
            danger=float(c.learning.danger),
            remember=float(c.learning.remember),
            travel=float(c.learning.travel),
            cell_growth=float(c.implant.cell_growth) if c.implant.enabled else 0.0,
            invasion=float(c.implant.invasion) if c.implant.enabled else 1.0,
            implant_radius=int(c.implant.radius),
            slime_neighbours=int(c.implant.slime_neighbours),
            shield=float(c.implant.shield) if c.implant.enabled else 0.0,
            max_ticks=int(c.run.max_ticks),
        )

    def change(self, wanted: Config):
        """Take over the LIVE settings of `wanted` from the next tick on. The others stay as they are.

        Machines that already exist keep their receptors.
        """
        sections = {}
        for section, names in LIVE.items():
            source = getattr(wanted, section)
            sections[section] = replace(getattr(self.config, section), **{n: getattr(source, n) for n in names})
        self.config = replace(self.config, **sections)  # raises an error if they do not fit together
        self._rules = self._make_rules()
        if not self.config.alarm.enabled:
            self.alarm[:] = 0  # a leftover signal would never fade
        at_work = ~self.machines["resting"]
        self.machines["expiry"][at_work] = self.machines["start"][at_work] + self.config.lifetime
        # Rows for copies are added or removed at the end. Copies that already exist stay.
        doses = 2 if self.config.second_infection.enabled else 1
        rows = doses * self.config.machine.count + self.config.learning.max_copies
        resized = np.zeros(max(rows, self._machine_count), dtype=core.MACHINE)
        resized[: self._machine_count] = self.machines
        self._machines = resized

    @property
    def machines(self):
        """All machines that exist now, including ones waiting for release. See core.MACHINE."""
        return self._machines[: self._machine_count]

    @property
    def active_machines(self):
        m = self.machines
        return m[~m["resting"] & (m["start"] <= self.tick) & (self.tick < m["expiry"])]

    @property
    def memory_machines(self):
        return self.machines[self.machines["resting"]]

    @property
    def slime(self):
        """True for every pathogen that is protected by slime at the moment."""
        return core.slime_map(self.kind, self._rules)

    @property
    def cleared(self):
        return self.history[-1].pathogens == 0

    @property
    def finished(self):
        return core.is_finished(self.kind, self._machines, self._machine_count, self.tick, self._rules)

    def step(self):
        """One tick: pathogens spread, the alarm drifts, then machines move and attack."""
        self._machine_count = core.one_tick(*self._state(), self._rules, self._spread_rng, self._machine_rng)
        self._number_new_machines()
        self.tick += 1
        self.history.append(self._count())
        return self.history[-1]

    def run(self):
        while not self.finished:
            self.step()
        return self.history[-1]

    def skip_to_end(self):
        """Same result as run(), but faster, because the ticks in between are not recorded."""
        self.tick, self._machine_count = core.run_to_end(
            *self._state(), self._rules, self._spread_rng, self._machine_rng
        )
        self._number_new_machines()
        self.history.append(self._count())
        return self.history[-1]

    def _number_new_machines(self):
        new = np.flatnonzero(self.machines["number"] == 0)
        self._machines["number"][new] = np.arange(1, len(new) + 1) + self._machines_numbered
        self._machines_numbered += len(new)

    def _state(self):
        return (
            self.kind, self.markers, self.alarm, self._machines, self._machine_count, self.tick, self._totals
        )

    def _count(self):
        healthy_killed, healthy_lost, pathogens_killed = (int(n) for n in self._totals)
        return Counts(
            tick=self.tick,
            healthy=int(np.count_nonzero(self.kind == core.HEALTHY)),
            pathogens=int(np.count_nonzero(self.kind == core.PATHOGEN)),
            active_machines=len(self.active_machines),
            healthy_killed_by_machines=healthy_killed,
            healthy_lost_to_pathogens=healthy_lost,
            pathogens_killed=pathogens_killed,
            memory_machines=len(self.memory_machines),
            healthy_on_implant=int(np.count_nonzero(self.kind[self.implant] == core.HEALTHY)),
            pathogens_on_implant=int(np.count_nonzero(self.kind[self.implant] == core.PATHOGEN)),
        )
