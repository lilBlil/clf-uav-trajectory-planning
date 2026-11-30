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
