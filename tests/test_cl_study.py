"""Check the formal CL execution rules without training a policy."""

from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import pytest

from cltraj.config import parameter_variant
from cltraj.env import Environment, World
from cltraj.evaluation import evaluate_policy
from cltraj.policies.geodesic import act
from cltraj.policies.murm_astar import MURMAStar
from cltraj.policies.trajectory_refinement import TrajectoryRefinement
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


def test_batched_counterfactual_outcomes_match_safety_and_arrival_checks(formal_config, world):
    env = Environment(formal_config, world)
    observation = env.reset()
    while not observation.terminated:
        state = env.snapshot()
        alternatives = np.array([(a, b) for a in np.flatnonzero(observation.action_mask[0])
                                for b in np.flatnonzero(observation.action_mask[1])])
        rewards, nonterminal, features = env.counterfactual_outcomes(state, alternatives)
        branches = [env.simulate(state, actions, action_mask=observation.action_mask) for actions in alternatives]
        expected_rows = np.flatnonzero([not branch.state.terminated for branch in branches])
        np.testing.assert_array_equal(nonterminal, expected_rows)
        np.testing.assert_allclose(rewards, [branch.reward for branch in branches], rtol=0, atol=1e-15)
        if len(expected_rows):
            np.testing.assert_array_equal(features, [env.critic_features(branches[index].state)
                                                     for index in expected_rows])
        observation = env.step([0, 0]).observation


def test_complete_route_certificate_checks_arrival_horizon_and_motion(formal_config, world):
    env = Environment(formal_config, world)
    observation = env.reset()
    initial = env.snapshot()
    simulated = initial
    positions = [initial.voxels]
    while not simulated.terminated:
        next_step = env.simulate(simulated, act(observation))
        simulated = next_step.state
        positions.append(simulated.voxels)
        observation = env._observe(simulated)
    positions = np.stack(positions)
    too_long = np.concatenate((np.repeat(positions[:1], initial.arrival.remaining, axis=0), positions))
    conflicting = positions.copy()
    conflicting[1, 0] = conflicting[1, 1]
    for candidate in (positions[:-1], too_long, conflicting, positions[::-1]):
        assert not env.register_arrival_route(candidate)
        assert env.snapshot() is initial

    assert env.register_arrival_route(positions)
    assert env.snapshot().arrival.remaining == initial.arrival.remaining
    for target in positions[1:]:
        actions = np.asarray(env.snapshot().arrival.actions[0])
        executed = env.step(actions)
        assert not executed.navigation_fallback
        np.testing.assert_array_equal(env.snapshot().voxels, target)
    assert env.snapshot().terminated


def test_counterfactual_baseline_uses_terminal_bootstrap_and_frozen_probabilities(formal_config, world):
    torch = pytest.importorskip("torch")
    from cltraj.policies.counterfactual_mappo import CounterfactualMAPPO

    config = formal_config
    env = Environment(config, world)
    first = env.step(act(env.reset()))
    observation, before = first.observation, env.snapshot()
    actions = act(observation)
    assert env.simulate(before, actions).state.terminated
    model = CounterfactualMAPPO(config, 0)
    with torch.no_grad():
        for parameter in model.critic.parameters():
            parameter.zero_()
        model.critic[-1].bias.fill_(4)
    probabilities = observation.action_mask / observation.action_mask.sum(axis=-1, keepdims=True)
    simulated = env.simulate(before, actions)
    final = env.step(actions)
    assert final.reward == pytest.approx(simulated.reward)
    action_values = np.zeros_like(probabilities)
    baseline, count = model.counterfactual_baseline(
        env, before, observation, actions, probabilities, final.reward, 0, action_values=action_values,
    )
    expected = 0
    active_agent = int(np.flatnonzero(observation.active)[0])
    for action in np.flatnonzero(observation.action_mask[active_agent]):
        alternative = actions.copy()
        alternative[active_agent] = action
        branch = env.simulate(before, alternative)
        branch_value = branch.reward + (0 if branch.state.terminated else 4)
        assert action_values[active_agent, action] == pytest.approx(branch_value)
        expected += probabilities[active_agent, action] * branch_value
    assert count == observation.action_mask[active_agent].sum() - 1
    assert baseline[active_agent] == pytest.approx(expected)
    assert env.snapshot().terminated


def test_navigation_prior_reaches_sampling_and_ppo(formal_config, world):
    torch = pytest.importorskip("torch")
    from cltraj.policies.counterfactual_mappo import CounterfactualMAPPO

    config = parameter_variant(formal_config, {"training": {"navigation_logit_weight": 4.0,
                                                          "navigation_slack_m": 0.0,
                                                          "counterfactual_ranking_weight": 0.0}})
    env = Environment(config, world)
    observation = env.reset()
    model = CounterfactualMAPPO(config, 0)
    with torch.no_grad():
        for parameter in model.actor.parameters():
            parameter.zero_()

    expected = observation.navigation_m.argmin(axis=1)
    np.testing.assert_array_equal(model.act(observation), expected)
    _, _, probabilities = model._sample_actions(observation)
    assert (probabilities[~observation.action_mask] == 0).all()
    assert (probabilities[env.rows, expected] > probabilities[:, 0]).all()
    report = model.train(env, max_steps=3)
    assert report["joint_steps"] == 3 and report["updates"] == 1


def test_ranking_uses_only_actions_within_available_navigation_slack(formal_config, world):
    torch = pytest.importorskip("torch")
    from cltraj.policies.counterfactual_mappo import CounterfactualMAPPO

    config = parameter_variant(formal_config, {"training": {
        "navigation_logit_weight": 4.0, "navigation_slack_m": 5.0, "counterfactual_ranking_weight": 0.5,
    }})
    model = CounterfactualMAPPO(config, 0)
    distances = torch.tensor([[16.0, 10.0, 12.0, 14.0, float("inf")]])
    mask = distances.isfinite()
    prior, eligible = model._navigation_prior(distances, mask, spare_cycles=1)
    assert eligible.tolist() == [[False, True, True, False, False]]
    assert prior[0, 1] == prior[0, 2] == 0.0 and prior[0, 0] < 0.0
    _, urgent = model._navigation_prior(distances, mask, spare_cycles=0)
    assert urgent.tolist() == [[False, True, False, False, False]]

    logits = torch.zeros_like(distances, requires_grad=True)
    values = torch.tensor([[100.0, -2.0, -1.0, 100.0, 100.0]])
    loss = model._ranking_loss(logits, values, eligible)
    loss.backward()
    assert logits.grad[0, 1] > 0.0 and logits.grad[0, 2] < 0.0
    assert not logits.grad[~eligible].any()
    assert model._ranking_loss(logits.detach(), values, urgent) == 0.0

    logged = []
    env = Environment(config, world)
    model.train(env, max_steps=3, on_update=lambda _, __, stats: logged.append(stats))
    assert np.isfinite(logged[0]["counterfactual_ranking_loss"])
    assert logged[0]["counterfactual_branches"] > 0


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


def test_trajectory_refinement_improves_delayed_seed_and_replays_safely(formal_config, world):
    env = Environment(formal_config, world)

    def delayed_actor(observation):
        if observation.local[0, -1] == 1.0:
            return np.zeros(env.agent_count, dtype=int)
        return act(observation)

    policy = TrajectoryRefinement(env, delayed_actor, sweeps=2)
    result = evaluate_policy(formal_config, env, policy, prepare=policy.prepare)
    assert result["all_arrived"]
    assert result["joint_steps"] <= policy.statistics["initial_actor_cycles"]
    assert result["objective_cost_observed"] == pytest.approx(policy.statistics["refined_plan_cost"])
    assert result["objective_cost_observed"] < policy.statistics["initial_actor_cost"]
    assert result["safety_intervention_rate"] == 0
    assert result["navigation_fallback_steps"] == policy.statistics["refinement_actor_fallback_steps"] == 0
    assert env.safety.trajectory_safe(policy.positions)


def test_joint_refinement_uses_its_cost_with_the_same_service_settlement(formal_config):
    experiment = {**formal_config.experiment, "service_lookahead": True, "joint_refinement_sweeps": 2}
    config = parameter_variant(replace(formal_config, experiment=experiment), {"training": {"episode_step_cap": 7}})
    env = Environment(config, World.build(config))

    def delayed_actor(observation):
        if observation.action_mask[observation.active, 0].all() and observation.local[0, -1] > 0.4:
            return np.zeros(env.agent_count, dtype=int)
        return act(observation)

    policy = TrajectoryRefinement(env, delayed_actor, sweeps=2, joint_quality=True)
    result = evaluate_policy(config, env, policy, prepare=policy.prepare)
    assert result["all_arrived"]
    assert env.safety.trajectory_safe(policy.positions)
    assert policy.statistics["registered_arrival_routes"] == 1
    assert policy.statistics["refinement_selected_seed"] == "remaining_hops"
    assert policy.statistics["initial_actor_cycles"] > 2 * result["joint_steps"]
    assert policy.statistics["refined_plan_cost"] <= policy.statistics["initial_actor_cost"]
    assert result["min_separation_m"] >= config["motion"]["min_separation_m"]


def test_murm_replans_from_executed_positions(formal_config, world):
    env = Environment(formal_config, world, candidate_fingerprint=False)
    observation = env.reset()
    planner = MURMAStar(env, 64)
    planner.prepare()
    assert planner.statistics["initial_search_success"]
    assert planner(observation).any()

    # A safe delay changes the actual position relative to the stored route.
    delayed = env.step(np.zeros(env.agent_count, dtype=int))
    assert not delayed.safety.actions.any() and not delayed.navigation_fallback
    actions = planner(delayed.observation)
    assert planner.statistics["replans"] == 1
    np.testing.assert_array_equal(planner.positions[0], env.voxels)
    assert env.safety.trajectory_safe(planner.positions)

    observation = env.step(actions).observation
    while not observation.terminated:
        observation = env.step(planner(observation)).observation
    assert planner.statistics["search_fallback_steps"] == 0


def test_murm_goal_bounds_are_consistent_with_the_shared_cost(formal_config, world):
    env = Environment(formal_config, world)
    observation = env.reset()
    planner = MURMAStar(env, 64)
    agent = 0
    steps, solo_cost = planner._goal_lower_bounds(agent)
    np.testing.assert_array_equal(steps[env.goal_sets[agent]], 0)
    np.testing.assert_array_equal(solo_cost[env.goal_sets[agent]], 0)

    origins, actions = np.nonzero(world.geometry.adjacent >= 0)
    destinations = world.geometry.adjacent[origins, actions]
    assert (steps[origins] <= 1 + steps[destinations]).all()
    assert (solo_cost[origins] <= planner._solo_cost[destinations] + solo_cost[destinations] + 1e-12).all()

    endpoints = world.geometry.adjacent[env.voxels, act(observation)]
    peer_active = observation.active.copy()
    peer_active[agent] = False
    peer_cost = env.evaluate_endpoints(endpoints, peer_active)[-1]
    joint_cost = env.evaluate_endpoints(endpoints, observation.active)[-1]
    assert peer_cost + planner._solo_cost[endpoints[agent]] <= joint_cost + 1e-12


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
