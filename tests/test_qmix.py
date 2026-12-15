"""Check shared-action masking, TD updates and monotonic value mixing."""

import numpy as np
import pytest

from cltraj.env import Environment


def test_mixer_keeps_the_best_masked_local_actions_jointly_optimal():
    torch = pytest.importorskip("torch")
    from cltraj.policies.qmix import MonotonicMixer, QMIX

    mixer = MonotonicMixer(4, 2, 8)
    state = torch.tensor([[1.0, -2.0, 0.0, 3.0]])
    values = torch.tensor([[100.0, -1.0, 2.0], [0.0, 200.0, 3.0]])
    masks = torch.tensor([[False, True, True], [True, False, True]])
    actions = QMIX._greedy(values, masks)
    assert actions.tolist() == [2, 2]
    selected = mixer(values[torch.arange(2), actions].unsqueeze(0), state)
    alternatives = mixer(torch.cartesian_prod(values[0, masks[0]], values[1, masks[1]]), state.expand(4, -1))
    torch.testing.assert_close(selected[0], alternatives.max())


def test_qmix_updates_on_environment_rollouts(small_config, world):
    torch = pytest.importorskip("torch")
    from cltraj.policies.qmix import QMIX

    settings = {"learning_rate": 0.0005, "mixer_width": 8, "replay_capacity": 8, "batch_size": 4,
                "warmup_steps": 4, "train_every_steps": 1, "target_sync_updates": 2,
                "exploration_steps": 4, "final_epsilon": 0.05}
    environment = Environment(small_config, world)
    learner = QMIX(small_config, 0, settings)
    before = next(learner.agent.parameters()).detach().clone()
    metadata = learner.train(environment, 8)
    assert metadata == {"joint_steps": 8, "optimizer_updates": 5}
    assert not torch.equal(before, next(learner.agent.parameters()))
    observation = environment.reset()
    actions = learner.act(observation)
    assert np.all(observation.action_mask[np.arange(len(actions)), actions])

    rounds = []
    metadata = learner.train(environment, max_episodes=5, episodes_per_round=2,
                             on_progress=lambda step, row: rounds.append((step, row)))
    assert metadata["episodes"] == 5
    assert [row[1]["episodes"] for row in rounds] == [2, 4, 5]
    assert [len(row[1]["episode_rewards"]) for row in rounds] == [2, 2, 1]
    assert rounds[-1][0] == metadata["joint_steps"]
