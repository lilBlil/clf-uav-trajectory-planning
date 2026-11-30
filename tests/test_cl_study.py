"""Check the formal CL execution rules without training a policy."""

from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import pytest

from cltraj.config import parameter_variant
from cltraj.env import Environment
from cltraj.evaluation import evaluate_policy
from cltraj.policies.geodesic import act
from cltraj.policies.murm_astar import MURMAStar
from cltraj.study import paired_intervals


@pytest.fixture
def formal_config(small_config):
    path = Path(__file__).resolve().parents[1] / "configs/experiments/counterfactual_mappo.json"
    experiment = json.loads(path.read_text(encoding="utf-8"))
    config = replace(small_config, experiment={**experiment, "continuous_service": False})
    return parameter_variant(config, {"training": {"episode_step_cap": 4}})


def test_snapshot_counterfactual_and_execution_match(formal_config, world):
    env = Environment(formal_config, world, candidate_fingerprint=False)
    observation = env.reset()
    before = env.snapshot()
    wait = np.zeros(env.agent_count, dtype=int)
    assert observation.action_mask[:, 0].all()
    assert observation.local[:, 8].max() > 0  # hover retains a nonzero distance to goal
    trial = env.simulate(before, wait)
    assert env.snapshot() is before and trial.state.arrival.remaining == before.arrival.remaining - 1
    assert not trial.navigation_fallback
    np.testing.assert_array_equal(before.voxels, trial.state.voxels)
    actions = act(observation)
    trial = env.simulate(before, actions)
    committed = env.step(actions)
    assert committed.reward == trial.reward
    np.testing.assert_array_equal(committed.observation.state, env.critic_features(trial.state))
    np.testing.assert_array_equal(committed.safety.actions, trial.safety.actions)
    np.testing.assert_allclose(committed.radio.rate_bps, trial.radio.rate_bps)
    assert before.arrival.remaining == formal_config["training"]["episode_step_cap"]


def test_counterfactual_baseline_uses_terminal_bootstrap_and_frozen_probabilities(formal_config, world):
    torch = pytest.importorskip("torch")
    from cltraj.policies.counterfactual_mappo import CounterfactualMAPPO

    env = Environment(formal_config, world)
    first = env.step(act(env.reset()))
    observation, before = first.observation, env.snapshot()
    actions = act(observation)
    assert env.simulate(before, actions).state.terminated
    model = CounterfactualMAPPO(formal_config, 0)
    with torch.no_grad():
        for parameter in model.critic.parameters():
            parameter.zero_()
        model.critic[-1].bias.fill_(4)
    probabilities = observation.action_mask / observation.action_mask.sum(axis=-1, keepdims=True)
    final = env.step(actions)
    baseline, count = model.counterfactual_baseline(env, before, observation, actions, probabilities, final.reward, 0)
    expected = 0
    active_agent = int(np.flatnonzero(observation.active)[0])
    for action in np.flatnonzero(observation.action_mask[active_agent]):
        alternative = actions.copy()
        alternative[active_agent] = action
        branch = env.simulate(before, alternative)
        expected += probabilities[active_agent, action] * (branch.reward + (0 if branch.state.terminated else 4))
    assert count == observation.action_mask[active_agent].sum() - 1
    assert baseline[active_agent] == pytest.approx(expected)
    assert env.snapshot().terminated


def test_murm_search_and_failure_fallback(formal_config, world):
    for cap, succeeds in ((64, True), (1, False)):
        env = Environment(formal_config, world, candidate_fingerprint=False)
        planner = MURMAStar(env, cap)
        result = evaluate_policy(formal_config, env, planner, prepare=planner.prepare)
        assert result["all_arrived"] and planner.statistics["initial_search_success"] is succeeds
        assert result["safety_intervention_rate"] == 0
        if succeeds:
            assert env.safety.trajectory_safe(planner.positions)
        else:
            assert planner.statistics["search_failures"][0]["reason"] == "expansion_cap"
            assert planner.statistics["search_fallback_steps"] > 0


def test_search_endpoint_batches_use_the_same_team_cost(formal_config, world):
    env = Environment(formal_config, world)
    observation = env.reset()
    alternatives = np.stack((env.voxels, env.geometry.adjacent[env.voxels, act(observation)]))
    service, peb, scores, cost = env.evaluate_endpoints(alternatives, observation.active)
    for index, endpoints in enumerate(alternatives):
        single, single_peb, single_scores, single_cost = env.evaluate_endpoints(endpoints, observation.active)
        np.testing.assert_array_equal(service.load[index], single.load)
        np.testing.assert_allclose(service.rate_bps[index], single.rate_bps)
        np.testing.assert_allclose(peb[index], single_peb)
        np.testing.assert_allclose(scores[index], single_scores)
        assert cost[index] == pytest.approx(single_cost)


def test_paired_report_weights_each_city_equally(small_config):
    first_city = replace(small_config, parameters={**small_config.parameters,
                         "scene": {**small_config["scene"], "layout_id": "first"}})
    second_city = replace(small_config, parameters={**small_config.parameters,
                          "scene": {**small_config["scene"], "layout_id": "second"}})
    cases = [("a", first_city), ("b", first_city), ("c", second_city)]
    left = {name: {"mean_rate_mbps": rate, "all_arrived": False} for name, rate in zip("abc", (2, 2, 10), strict=True)}
    right = {name: {"mean_rate_mbps": 1, "all_arrived": False} for name in "abc"}
    interval = paired_intervals([(left, right), (left, right)], cases,
                                {"seed": 10001, "confidence_level": 0.95, "bootstrap_replicates": 50})
    assert interval["mean_rate_mbps"] == {"first_minus_second": 5.0, "interval": [5.0, 5.0], "paired_seeds": 2}
