"""Loads settings from a TOML file and rejects ones that make no sense."""

import json
import math
import tomllib
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

RULES = ("ONE", "OR", "AND")
COPY_PATHOGEN = "copy_pathogen"
VARIED = "varied"
RANDOM = "random"
FROM_FIRST = "from_first"
NEW = "new"
DEFAULT_PATH = Path(__file__).parent.parent / "config" / "default.toml"


def _check(ok, message):
    if not ok:
        raise ValueError(message)


def _check_chance(name, value):
    _check(0 <= value <= 1, f"{name} must be between 0 and 1, got {value}")


def _check_markers(name, value, *keywords):
    """Accepts one of the keywords or two 16-bit numbers."""
    valid = value in keywords or (
        not isinstance(value, str) and len(value) == 2 and all(0 <= v <= 0xFFFF for v in value)
    )
    _check(valid, f"{name} must be {' or '.join(map(repr, keywords))} or two 16-bit numbers")


@dataclass(frozen=True)
class WorldConfig:
    size: int
    healthy_variation: float
    template: str | tuple[int, int]

    def __post_init__(self):
        _check(self.size >= 3, "world.size must be at least 3")
        _check_chance("world.healthy_variation", self.healthy_variation)
        _check_markers("world.template", self.template, RANDOM)


@dataclass(frozen=True)
class PathogenConfig:
    growth_rate: float
    disguise: int
    mutation_rate: float
    patch_radius: int
    markers: str | tuple[int, int]

    def __post_init__(self):
        _check_chance("pathogen.growth_rate", self.growth_rate)
        _check(0 <= self.disguise <= 16, "pathogen.disguise must be from 0 to 16")
        _check_chance("pathogen.mutation_rate", self.mutation_rate)
        _check(self.patch_radius >= 0, "pathogen.patch_radius cannot be negative")
        _check_markers("pathogen.markers", self.markers, RANDOM)


@dataclass(frozen=True)
class MachineConfig:
    count: int
    release_tick: int
    rule: str
    threshold: int
    receptors: str | tuple[int, int]
    speed_share: float
    lifetime_share: float
    accuracy_share: float

    def __post_init__(self):
        _check(self.count >= 0, "machine.count cannot be negative")
        _check(self.release_tick >= 0, "machine.release_tick cannot be negative")
        _check(self.rule in RULES, f"machine.rule must be one of {RULES}, got {self.rule!r}")
        _check(0 <= self.threshold <= 16, "machine.threshold must be from 0 to 16")
        _check_markers("machine.receptors", self.receptors, COPY_PATHOGEN, VARIED)
        shares = (self.speed_share, self.lifetime_share, self.accuracy_share)
        _check(min(shares) >= 0, "budget shares cannot be negative")
        _check(math.isclose(sum(shares), 1), f"budget shares must add up to 1, got {sum(shares)}")


@dataclass(frozen=True)
class BudgetConfig:
    """What each share buys, as (value at share 0, value at share 1)."""

    speed: tuple[float, float]
    lifetime: tuple[float, float]
    misread: tuple[float, float]

    def __post_init__(self):
        _check(min(self.speed) >= 0, "budget.speed cannot be negative")
        _check(min(self.lifetime) >= 0, "budget.lifetime cannot be negative")
        for value in self.misread:
            _check_chance("budget.misread", value)


@dataclass(frozen=True)
class AlarmConfig:
    enabled: bool = False
    range: float = 8.0
    fade: float = 0.02
    follow: float = 0.5
    detection: float = 0.001

    def __post_init__(self):
        _check(isinstance(self.enabled, bool), "alarm.enabled must be true or false")
        _check(self.range > 0, "alarm.range must be above 0")
        _check(0 < self.fade <= 1, "alarm.fade must be above 0, up to 1")
        _check_chance("alarm.follow", self.follow)
        _check(self.detection >= 0, "alarm.detection cannot be negative")

    @property
    def drift(self):
        """(passes per tick, share given to each side per pass) that produce the range."""
        # A signal that drifts and fades drops off over a distance of sqrt(drift / fade).
        # More than a third per side in one pass would no longer be a smooth spread.
        drift = self.range**2 * self.fade
        passes = math.ceil(3 * drift)
        return passes, drift / passes


@dataclass(frozen=True)
class LearningConfig:
    self_margin: int = 2
    multiply: float = 0.0
    danger: float = 0.01
    max_copies: int = 0
    remember: float = 0.0
    travel: float = 0.1

    def __post_init__(self):
        for name in ("remember", "travel"):
            _check_chance(f"learning.{name}", getattr(self, name))
        _check(self.multiply >= 0, "learning.multiply cannot be negative")
        _check(self.danger > 0, "learning.danger must be above 0")
        _check(self.max_copies >= 0, "learning.max_copies cannot be negative")


@dataclass(frozen=True)
class SecondInfectionConfig:
    enabled: bool = False
    tick: int = 400
    change: float = 0.0
    markers: str | tuple[int, int] = FROM_FIRST

    def __post_init__(self):
        _check(isinstance(self.enabled, bool), "second_infection.enabled must be true or false")
        _check(self.tick >= 1, "second_infection.tick must be at least 1")
        _check_chance("second_infection.change", self.change)
        _check_markers("second_infection.markers", self.markers, FROM_FIRST, NEW)


@dataclass(frozen=True)
class ImplantConfig:
    enabled: bool = False
    radius: int = 40
    bacteria: int = 20
    body_cells: int = 20
    cell_growth: float = 0.08
    invasion: float = 0.2
    slime_neighbours: int = 4
    shield: float = 0.95

    def __post_init__(self):
        _check(isinstance(self.enabled, bool), "implant.enabled must be true or false")
        _check(self.radius >= 0, "implant.radius cannot be negative")
        _check(min(self.bacteria, self.body_cells) >= 0, "implant.bacteria and body_cells cannot be negative")
        for name in ("cell_growth", "invasion", "shield"):
            _check_chance(f"implant.{name}", getattr(self, name))
        _check(0 <= self.slime_neighbours <= 8, "implant.slime_neighbours must be from 0 to 8")


@dataclass(frozen=True)
class RunConfig:
    max_ticks: int

    def __post_init__(self):
        _check(self.max_ticks >= 0, "run.max_ticks cannot be negative")


@dataclass(frozen=True)
class ScoringConfig:
    penalty: float
    worlds: int

    def __post_init__(self):
        _check(self.penalty >= 0, "scoring.penalty cannot be negative")
        _check(self.worlds >= 2, "scoring.worlds must be at least 2")


@dataclass(frozen=True)
class FamiliesConfig:
    count: int
    member_variation: float
    training_members: int
    unseen_members: int
    unseen_families: int

    def __post_init__(self):
        counts = (self.count, self.training_members, self.unseen_members, self.unseen_families)
        _check(min(counts) >= 1, "every count in [families] must be at least 1")
        _check(0 < self.member_variation <= 1, "families.member_variation must be above 0, up to 1")


@dataclass(frozen=True)
class TrainingConfig:
    generations: int
    population: int
    survivors: int
    worlds: int
    world_size: int
    bit_flip: float
    threshold_step: float
    rule_change: float
    budget_step: float

    def __post_init__(self):
        _check(self.generations >= 1, "training.generations must be at least 1")
        _check(1 <= self.survivors < self.population, "training.survivors must be below population")
        _check(self.worlds >= 1, "training.worlds must be at least 1")
        _check(self.world_size >= 3, "training.world_size must be at least 3")
        for name in ("bit_flip", "threshold_step", "rule_change"):
            _check_chance(f"training.{name}", getattr(self, name))
        _check(self.budget_step >= 0, "training.budget_step cannot be negative")


def _buy(value_range, share):
    low, high = value_range
    return low + share * (high - low)


@dataclass(frozen=True)
class Config:
    seed: int
    world: WorldConfig
    pathogen: PathogenConfig
    machine: MachineConfig
    budget: BudgetConfig
    alarm: AlarmConfig
    learning: LearningConfig
    second_infection: SecondInfectionConfig
    implant: ImplantConfig
    run: RunConfig
    scoring: ScoringConfig
    families: FamiliesConfig
    training: TrainingConfig

    def __post_init__(self):
        learns = self.learning.multiply > 0 or self.learning.remember > 0
        _check(self.alarm.enabled or not learns, "machines can only multiply or remember if the alarm is enabled")
        second = self.second_infection
        _check(
            not second.enabled or second.tick < self.run.max_ticks,
            "second_infection.tick must be below run.max_ticks",
        )
        if self.implant.enabled:
            _check(2 * self.implant.radius < self.world.size, "implant.radius must be below half of world.size")
            _check(
                self.implant.bacteria + self.implant.body_cells <= np.count_nonzero(self.implant_mask),
                "implant.bacteria and implant.body_cells do not fit on the implant",
            )

    @property
    def implant_mask(self):
        """True for every square of the implant: a disc in the middle of the world."""
        from_centre = np.arange(self.world.size) - self.world.size // 2
        disc = from_centre[:, None] ** 2 + from_centre**2 <= self.implant.radius**2
        return disc & self.implant.enabled

    @property
    def speed(self):
        """Steps per tick. A fraction means an extra step on some ticks."""
        return _buy(self.budget.speed, self.machine.speed_share)

    @property
    def lifetime(self):
        """Ticks a machine works for after release."""
        return round(_buy(self.budget.lifetime, self.machine.lifetime_share))

    @property
    def misread(self):
        """Chance of misreading each marker bit."""
        return _buy(self.budget.misread, self.machine.accuracy_share)


SECTIONS = {
    "world": WorldConfig,
    "pathogen": PathogenConfig,
    "machine": MachineConfig,
    "budget": BudgetConfig,
    "alarm": AlarmConfig,
    "learning": LearningConfig,
    "second_infection": SecondInfectionConfig,
    "implant": ImplantConfig,
    "run": RunConfig,
    "scoring": ScoringConfig,
    "families": FamiliesConfig,
    "training": TrainingConfig,
}


def config_from_dict(raw):
    """The opposite of dataclasses.asdict. Lists are fine in place of tuples."""
    sections = {}
    for name, section in SECTIONS.items():
        values = {k: tuple(v) if isinstance(v, list) else v for k, v in raw[name].items()}
        sections[name] = section(**values)
    return Config(seed=raw["seed"], **sections)


def load_config(path=DEFAULT_PATH):
    with open(path, "rb") as file:
        raw = tomllib.load(file)
    for name in ("alarm", "learning", "second_infection", "implant"):
        raw.setdefault(name, {})  # files from before these existed: switched off
    return config_from_dict(raw)


def save_config(config, path, comment):
    """Write settings to a file that load_config and the UI can open."""
    lines = [f"# {comment}", f"seed = {config.seed}"]
    for name, values in asdict(config).items():
        if name != "seed":
            # For texts, numbers and lists, JSON and TOML look the same.
            lines += ["", f"[{name}]", *(f"{k} = {json.dumps(v)}" for k, v in values.items())]
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")
