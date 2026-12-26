"""Checks whole runs: settings, budget, repeatability, bookkeeping."""

import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from immunosim.config import load_config, save_config
from immunosim.simulation import Simulation


@pytest.fixture
def config():
    """The default settings on a smaller, faster grid."""
    base = load_config()
    return replace(
        base,
        world=replace(base.world, size=48),
        machine=replace(base.machine, count=60),
        run=replace(base.run, max_ticks=150),
    )


def with_machine(config, **changes):
    return replace(config, machine=replace(config.machine, **changes))


def with_alarm(config, **changes):
    return replace(config, alarm=replace(config.alarm, **changes))


def test_same_seed_gives_the_same_run(config):
    a, b = Simulation(config), Simulation(config)
    a.run()
    b.run()
    assert a.history == b.history
    assert (a.kind == b.kind).all()


@pytest.mark.parametrize("rule, count", [("ONE", 60), ("OR", 200), ("AND", 60), ("AND", 0)])
@pytest.mark.parametrize("lifetime", [30, 200])
@pytest.mark.parametrize("alarm", [True, False])
def test_skipping_to_the_end_gives_the_same_result(config, rule, count, lifetime, alarm):
    config = with_alarm(config, enabled=alarm)
    config = with_machine(config, rule=rule, count=count, speed_share=0.3, lifetime_share=0.2)
    config = replace(config, budget=replace(config.budget, lifetime=(lifetime, lifetime)))
    for seed in range(5):
        slow, quick = (Simulation(replace(config, seed=seed)) for _ in range(2))
        assert slow.run() == quick.skip_to_end()
        assert (slow.kind == quick.kind).all()
        assert (slow.alarm == quick.alarm).all()


def test_different_seed_gives_a_different_run(config):
    a, b = Simulation(config), Simulation(replace(config, seed=config.seed + 1))
    a.run()
    b.run()
    assert a.history != b.history


def test_changing_the_design_does_not_change_the_world(config):
    a = Simulation(config)
    b = Simulation(with_machine(config, rule="AND", threshold=10, count=5))
    assert (a.markers == b.markers).all()
    assert (a.pathogen == b.pathogen).all()


def test_pathogens_grow_without_machines(config):
    sim = Simulation(with_machine(config, count=0))
    start = sim.history[0].pathogens
    end = sim.run()
    assert end.pathogens > 5 * start
    assert end.healthy_killed_by_machines == 0


def test_every_healthy_cell_is_accounted_for(config):
    sim = Simulation(config)
    start = sim.history[0].healthy
    end = sim.run()
    assert end.healthy_killed_by_machines > 0
    lost = end.healthy_killed_by_machines + end.healthy_lost_to_pathogens
    assert end.healthy == start - lost


def test_machines_only_work_between_release_and_expiry(config):
    config = with_machine(config, threshold=0, release_tick=5)
    config = replace(config, budget=replace(config.budget, lifetime=(10, 10)))
    sim = Simulation(config)
    sim.run()
    kills = np.diff([c.healthy_killed_by_machines + c.pathogens_killed for c in sim.history])
    assert (kills[:5] == 0).all()
    assert (kills[5:15] > 0).all()
    assert (kills[15:] == 0).all()


def test_run_continues_after_clearance_until_machines_expire(config):
    """Otherwise damage done after the infection is gone would be missed."""
    sim = Simulation(with_machine(config, threshold=0, release_tick=0, count=2000))
    sim.run()
    cleared_at = next(c.tick for c in sim.history if c.pathogens == 0)
    assert cleared_at < sim.tick
    assert sim.tick == min(config.lifetime, config.run.max_ticks)


def test_alarm_brings_machines_to_the_infection(config):
    """Machines that never attack, so that only their movement matters."""
    config = with_machine(config, count=400, rule="AND", receptors=(0, 0), threshold=16, release_tick=0)

    def average_distance(alarm):
        sim = Simulation(with_alarm(config, enabled=alarm))
        for _ in range(100):
            sim.step()
        assert sim.history[-1].pathogens_killed == 0
        return np.mean([np.abs(sim.machines[axis] - config.world.size // 2) for axis in ("row", "col")])

    assert average_distance(True) < 0.75 * average_distance(False)


def test_alarm_does_not_change_the_infection_itself(config):
    config = with_machine(config, count=0)
    on, off = (Simulation(with_alarm(config, enabled=e)) for e in (True, False))
    assert on.run() == off.run()
    assert on.alarm.sum() > 0
    assert off.alarm.sum() == 0


def test_cells_killed_by_machines_stay_silent(config):
    config = with_machine(config, threshold=0, release_tick=0, count=500)
    config = replace(config, pathogen=replace(config.pathogen, growth_rate=0.0))
    sim = Simulation(with_alarm(config, enabled=True))
    assert sim.run().healthy_killed_by_machines > 0
    assert sim.alarm.sum() == 0


def test_files_from_before_later_milestones_load_with_the_new_parts_switched_off(config, tmp_path):
    save_config(config, tmp_path / "new.toml", "a comment")
    text = (tmp_path / "new.toml").read_text(encoding="utf-8")
    before, _, after = text.partition("[alarm]")  # followed by [learning] and [second_infection]
    (tmp_path / "old.toml").write_text(before + after[after.index("[run]"):], encoding="utf-8")
    old = load_config(tmp_path / "old.toml")
    assert not old.alarm.enabled
    assert old.learning.multiply == old.learning.remember == 0
    assert not old.second_infection.enabled


@pytest.mark.parametrize("bad", [{"enabled": "yes"}, {"range": 0}, {"fade": 0}, {"follow": 1.5}, {"detection": -1}])
def test_bad_alarm_settings_are_rejected(config, bad):
    with pytest.raises(ValueError, match="alarm"):
        with_alarm(config, **bad)


def test_budget_must_add_up(config):
    with pytest.raises(ValueError, match="add up to 1"):
        with_machine(config, speed_share=0.9)


def test_budget_trades_one_strength_for_another(config):
    fast = with_machine(config, speed_share=1.0, lifetime_share=0.0, accuracy_share=0.0)
    accurate = with_machine(config, speed_share=0.0, lifetime_share=0.0, accuracy_share=1.0)
    assert fast.speed > accurate.speed
    assert fast.misread > accurate.misread


@pytest.mark.parametrize(
    "bad", [{"rule": "XOR"}, {"threshold": 17}, {"receptors": (1, 70_000)}, {"receptors": "typo"}]
)
def test_bad_machine_settings_are_rejected(config, bad):
    with pytest.raises(ValueError):
        with_machine(config, **bad)


def test_saved_settings_load_back_unchanged(config, tmp_path):
    config = with_machine(config, receptors=(0xA3F0, 0x1C2B))
    save_config(config, tmp_path / "saved.toml", "a comment")
    assert load_config(tmp_path / "saved.toml") == config


def test_core_never_loads_graphics():
    code = (
        "import sys, immunosim.simulation; "
        "sys.exit(any(m.split('.')[0] in ('matplotlib', 'tkinter') for m in sys.modules))"
    )
    result = subprocess.run([sys.executable, "-c", code], cwd=Path(__file__).parent.parent)
    assert result.returncode == 0
