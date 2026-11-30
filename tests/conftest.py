import json
from pathlib import Path

import pytest

from cltraj.config import load_config
from cltraj.env import World


@pytest.fixture
def small_config(tmp_path):
    source = Path(__file__).resolve().parents[1] / "configs" / "baseline.json"
    data = json.loads(source.read_text(encoding="utf-8"))
    params = data["parameters"]
    params["scene"].update(
        area_m=[50, 40, 50], building_count=0, buildings=[], bs_count=4, uav_count=2,
        flight_height_min_m=27.5, flight_height_max_m=42.5,
        base_stations=[
            {"id": 4, "position_m": [0, 0, 10], "azimuth_deg": 45},
            {"id": 1, "position_m": [50, 0, 12], "azimuth_deg": 130},
            {"id": 3, "position_m": [50, 40, 16], "azimuth_deg": 225},
            {"id": 2, "position_m": [0, 40, 8], "azimuth_deg": 315},
        ],
        tasks=[
            {"uav_id": 0, "start_m": [2.5, 2.5, 32.5], "goal_m": [7.5, 2.5, 32.5]},
            {"uav_id": 1, "start_m": [47.5, 37.5, 32.5], "goal_m": [37.5, 37.5, 32.5]},
        ],
    )
    params["motion"]["min_separation_m"] = 4.0
    params["training"].update(episode_step_cap=2, rollout_steps_per_update=3, ppo_epochs=1)
    destination = tmp_path / "baseline.json"
    destination.write_text(json.dumps(data), encoding="utf-8")
    return load_config(destination)


@pytest.fixture
def world(small_config):
    return World.build(small_config)
