"""覆盖实际轨迹回报和反事实策略检查点。"""

import numpy as np
import pytest

from cltraj.env import Environment


def test_gae_breaks_at_reset_but_preserves_truncation_bootstrap():
    pytest.importorskip("torch")
    from cltraj.policies.counterfactual_mappo import generalized_advantages

    values = generalized_advantages([-2, -1, -5], [0, 1, 2], [1, 4, 0], [False, True, True], 1, 0.5)
    np.testing.assert_allclose(values, [0, 2, -7])


def test_counterfactual_checkpoint_preserves_actor_output(small_config, world, tmp_path):
    pytest.importorskip("torch")
    from cltraj.policies.counterfactual_mappo import CounterfactualMAPPO

    observation = Environment(small_config, world).reset()
    model = CounterfactualMAPPO(small_config, 0)
    path = tmp_path / "checkpoint.pt"
    metadata = {"method": "counterfactual_mappo", "candidate_fingerprint": True}
    model.save(path, metadata)
    restored = CounterfactualMAPPO(small_config, 1)
    assert restored.load(path) == metadata
    np.testing.assert_array_equal(model.act(observation), restored.act(observation))


@pytest.mark.parametrize("mode", ["mappo", "ippo"])
def test_standard_ppo_trains_with_the_expected_critic_and_no_counterfactual_branches(small_config, world, monkeypatch, mode):
    pytest.importorskip("torch")
    from cltraj.policies.counterfactual_mappo import CounterfactualMAPPO

    environment = Environment(small_config, world)
    observation = environment.reset()
    model = CounterfactualMAPPO(small_config, 0, mode=mode)
    value, _ = model.value(observation)
    expected_shape = observation.active.shape if mode == "ippo" else ()
    assert np.shape(value) == expected_shape

    def unexpected_branch(*args, **kwargs):
        pytest.fail("Standard PPO should use GAE without simulating counterfactual actions")

    monkeypatch.setattr(model, "counterfactual_baseline", unexpected_branch)
    assert model.train(environment, max_steps=6)["counterfactual_branches"] == 0


def test_ppo_episode_budget_reports_rewards_across_rollout_boundaries(small_config, world):
    pytest.importorskip("torch")
    from cltraj.policies.counterfactual_mappo import CounterfactualMAPPO

    model = CounterfactualMAPPO(small_config, 0, mode="mappo")
    rounds = []
    result = model.train(Environment(small_config, world), max_episodes=5, episodes_per_update=2,
                         on_update=lambda number, steps, row: rounds.append((number, steps, row)))
    assert result["episodes"] == 5 and result["updates"] == 3
    assert [row[2]["episodes"] for row in rounds] == [2, 4, 5]
    assert [len(row[2]["episode_rewards"]) for row in rounds] == [2, 2, 1]
    assert rounds[-1][1] == result["joint_steps"]
