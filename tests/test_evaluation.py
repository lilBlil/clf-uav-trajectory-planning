"""覆盖指纹误差、任务完成和沿途服务指标的计算口径。"""

import numpy as np

from cltraj.env import Environment
from cltraj.evaluation import evaluate_policy, validate_fingerprint
from cltraj.map_resolution import _score
from cltraj.policies.geodesic import act


def test_truncated_trajectory_is_not_reported_as_completed(small_config, world):
    metrics = evaluate_policy(small_config, Environment(small_config, world), act, max_steps=1)
    assert metrics["truncated"]
    assert metrics["task_completion_rate"] == 0.5
    assert metrics["mission_time_s"] is None


def test_current_load_is_exact_if_peer_association_unchanged(small_config, world):
    result = validate_fingerprint(small_config, world, samples=3, seed=0)
    steady = result["load_aware_preview"]["others_unchanged"]
    assert steady["samples"] == 3
    assert steady["online_rate_mae_mbps"] == 0


def test_planning_tail_cost_is_finite_when_peers_cannot_localize(small_config, world, monkeypatch):
    environment = Environment(small_config, world)
    pebs = np.array([[np.inf, 25.0], [np.inf, 75.0]])
    costs = np.array([2.0, 3.0])
    monkeypatch.setattr(environment, "evaluate_endpoints", lambda *_: (None, pebs, None, costs))

    both = environment.planning_cost(None, [True, True], peb_trigger=50.0)
    peers = environment.planning_cost(None, [True, False], peb_trigger=50.0)

    np.testing.assert_allclose(peers, costs + environment.weights[1])
    np.testing.assert_allclose(both - peers, environment.weights[1] * np.array([0.0, 0.75]))


def test_resolution_scores_keep_missing_voxels_in_the_reference_denominator():
    reference = np.array([[1e6, 50], [2e6, 40], [2e6, np.inf], [2e6, 40]])
    lookup = np.array([[1e6, 50], [np.nan, np.nan], [2e6, 40], [0, 40]])
    common = np.array([True, False, True, True])

    result = _score(reference, lookup, common, 1e6, 50)

    assert result["represented_samples"] == 3
    assert result["reference_pass_without_voxel_samples"] == 1
    assert result["joint"]["false_pass_rate"] == 1 / 2
    assert result["joint"]["missed_pass_rate"] == 2 / 3
    assert result["joint_on_common_lookup"]["missed_pass_rate"] == 1 / 2
