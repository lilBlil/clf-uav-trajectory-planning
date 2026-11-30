"""覆盖配置解析、参数校验和派生量。"""

import json
from pathlib import Path

import numpy as np
import pytest

from cltraj.config import load_config


def test_experiment_config_uses_its_own_directory_and_derives_dimensions(small_config):
    root = small_config.source.parent
    path = root / "experiments" / "case.json"
    path.parent.mkdir()
    case = {"baseline": "../baseline.json", "overrides": {"observation": {"neighbor_slots": 1}}}
    path.write_text(json.dumps(case), encoding="utf-8")
    config = load_config(path)
    assert config["observation"]["actor_input_dim"] == 7 + 27 * 4 + 5 + 4
    assert config["observation"]["critic_input_dim"] == 14
    case["overrides"] = {"timing": {"cycle_s": 4}}
    path.write_text(json.dumps(case), encoding="utf-8")
    with pytest.raises(ValueError, match="four stages"):
        load_config(path)


def test_main_comparison_freezes_disjoint_maps_and_representative_figure():
    from cltraj.study import experiment_protocol
    from cltraj.tasks import task_splits

    source = Path(__file__).resolve().parents[1] / "configs/experiments/counterfactual_mappo.json"
    config = load_config(source)
    protocol = experiment_protocol(config)
    train, validation, test, representative = task_splits(config)
    assert protocol["comparison"] == ["counterfactual_mappo", "murm_astar"]
    assert config.continuous_service
    assert representative == "test-map-1-service-task-1" and representative in dict(test)
    assert [len(split) for split in (train, validation, test)] == [6, 2, 5]
    layouts = [{case["scene"]["layout_id"] for _, case in split} for split in (train, validation, test)]
    assert [len(group) for group in layouts] == [3, 1, 3]
    assert len(set.union(*layouts)) == 7
    assert config["training"]["total_joint_steps"] == 204800
    assert config["observation"]["actor_input_dim"] == 138


def test_pressure_suite_contains_only_the_six_frozen_test_tasks():
    from cltraj.study import geometry_only
    from cltraj.tasks import task_splits

    source = Path(__file__).resolve().parents[1] / "configs/experiments/counterfactual_mappo.json"
    config = load_config(source)
    spec = config.experiment["protocol"]["pressure_test"]
    pressure = geometry_only(config, task_suite=spec["task_suite"])
    train, validation, test, representative = task_splits(pressure, test_only=True)
    assert not train and not validation
    assert len(test) == 6 and representative in dict(test)
    assert not pressure.continuous_service


def test_structured_urban_layout_preserves_coverage_and_separates_buildings():
    from cltraj.tasks import task_splits

    root = Path(__file__).resolve().parents[1] / "configs"
    baseline = load_config(root / "baseline.json")
    config = load_config(root / "experiments/counterfactual_mappo.json")
    train, _, _, _ = task_splits(config)
    scene = next(case["scene"] for _, case in train if case["scene"]["layout_id"] == "service-map-3")
    original = baseline["scene"]
    sizes = np.array([row["size_m"] for row in scene["buildings"]])
    centers = np.array([row["center_m"] for row in scene["buildings"]])
    low, high = centers[:, :2] - sizes[:, :2] / 2, centers[:, :2] + sizes[:, :2] / 2
    assert len(sizes) == original["building_count"]
    assert np.prod(sizes[:, :2], axis=1).sum() == pytest.approx(
        original["building_coverage_ratio"] * np.prod(scene["area_m"][:2]))
    assert sizes[:, 2].tolist() == [row["size_m"][2] for row in original["buildings"]]
    assert min(np.ptp(sizes[:, :2], axis=0)) > 0
    assert (low >= 0).all() and (high <= scene["area_m"][:2]).all()
    edge_gap = np.maximum(low[:, None] - high, low - high[:, None]).max(axis=2)
    assert (edge_gap[np.triu_indices(len(sizes), k=1)] >= scene["minimum_street_width_m"] - 1e-9).all()
    stations = np.array([row["position_m"][:2] for row in config.stations])
    assert not ((stations[:, None] >= low) & (stations[:, None] <= high)).all(axis=-1).any()


@pytest.mark.parametrize("count", [9, 12, 16])
def test_station_scale_matches_fixed_positioning_window(count):
    from cltraj.sensitivity import _station_variant

    source = Path(__file__).resolve().parents[1] / "configs/experiments/counterfactual_mappo.json"
    variant = _station_variant(load_config(source), count)
    timing = variant["timing"]
    assert len(variant.stations) == count
    assert timing["positioning_s"] == pytest.approx(count * timing["prs_per_bs_s"] + timing["prs_guard_total_s"])
    assert variant["observation"]["actor_input_dim"] == 126 + count
