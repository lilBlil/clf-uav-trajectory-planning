"""覆盖指纹误差、任务完成和沿途服务指标的计算口径。"""

from cltraj.env import Environment
from cltraj.evaluation import evaluate_policy, validate_fingerprint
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
