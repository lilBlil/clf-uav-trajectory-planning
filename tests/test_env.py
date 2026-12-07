"""覆盖环境时序、奖励结算、到达与截断。"""

from dataclasses import replace
import json

import numpy as np
import pytest

from cltraj.config import load_config, parameter_variant
from cltraj.env import Environment, World
from cltraj.policies.geodesic import act


def test_arrival_step_counts_service_and_following_step_removes_load(small_config, world):
    environment = Environment(small_config, world)
    observation = environment.reset()
    first = environment.step(act(observation))
    assert first.arrived.tolist() == [True, False]
    assert first.active_before.tolist() == [True, True]
    assert first.radio.load.sum() == 2
    assert first.observation.action_mask[0].sum() == 1
    second = environment.step(act(first.observation))
    assert second.terminated
    assert second.radio.load.sum() == 1
    assert second.radio.rate_bps[0] == 0
    assert -second.reward == pytest.approx(0.5 * (2 - second.actual_fingerprint[1].mean()))


def test_fingerprint_ablation_preserves_mask_and_reward(small_config, world):
    ordinary = Environment(small_config, world)
    ablated = Environment(small_config, world, candidate_fingerprint=False)
    first, second = ordinary.reset(), ablated.reset()
    np.testing.assert_array_equal(first.action_mask, second.action_mask)
    candidate_features = second.local[:, 7:115].reshape(2, 27, 4)
    assert not candidate_features[..., 2:].any()
    assert ordinary.step(act(first)).reward == ablated.step(act(second)).reward


def test_service_lookahead_only_changes_policy_guidance(small_config):
    experiment = {**small_config.experiment, "arrival_guard": True, "service_lookahead": True}
    config = parameter_variant(replace(small_config, experiment=experiment), {"training": {"episode_step_cap": 5}})
    world = World.build(config)
    penalty = np.ones(len(world.geometry.positions))
    world = replace(world, service_penalty=penalty)
    full = Environment(config, world)
    removed = Environment(config, world, candidate_fingerprint=False)

    first, second = full.reset(), removed.reset()
    np.testing.assert_array_equal(first.action_mask, second.action_mask)
    np.testing.assert_array_equal(first.navigation_m, second.navigation_m)
    np.testing.assert_allclose(first.policy_navigation_m, 2 * second.policy_navigation_m)
    actions = act(first)
    assert full.step(actions).reward == removed.step(actions).reward

    state = full.snapshot()
    urgent = replace(state, arrival=replace(state.arrival, remaining=len(state.arrival.actions)))
    observation = full._observe(urgent)
    np.testing.assert_array_equal(observation.policy_navigation_m, observation.navigation_m)


def test_arrival_guard_keeps_a_safe_suffix_and_reaches_within_budget(small_config, world, tmp_path):
    path = tmp_path / "guided.json"
    tasks = [{"uav_id": 0, "start_m": [12.5, 12.5, 32.5], "goal_m": [22.5, 22.5, 32.5]}]
    path.write_text(json.dumps({
        "baseline": "baseline.json",
        "arrival_guard": True,
        "overrides": {"scene": {"uav_count": 1, "tasks": tasks}},
    }), encoding="utf-8")
    config = load_config(path)
    environment = Environment(config, world, candidate_fingerprint=False)
    initial = environment.reset()
    assert initial.local.shape == (1, config["observation"]["actor_input_dim"])
    assert initial.state.shape == (config["observation"]["critic_input_dim"],)
    assert initial.action_mask[0, 0]
    assert environment.simulate(environment.snapshot(), [0]).navigation_fallback
    detour = np.flatnonzero((world.geometry.offsets == [1, 0, 0]).all(axis=1))[0]
    assert initial.action_mask[0, detour]
    first = environment.step([detour])
    assert first.navigation_fallback and first.safety.actions[0] != detour
    assert not first.safety.intervention.any()
    final = environment.step(act(first.observation))
    assert final.terminated and not final.navigation_fallback
    np.testing.assert_array_equal(final.positions_m[0], tasks[0]["goal_m"])

    environment.arrival_guard.horizon = 3
    environment.reset()
    waited = environment.step([0])
    assert not waited.navigation_fallback
    np.testing.assert_array_equal(waited.safety.actions, [0])
