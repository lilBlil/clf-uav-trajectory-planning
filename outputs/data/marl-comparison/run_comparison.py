"""Train the same-map QMIX baseline and compare frozen policies on paired urban tasks."""

import argparse
from copy import deepcopy
import csv
import gzip
from hashlib import file_digest
import json
import os
from pathlib import Path
from time import perf_counter

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import numpy as np
import torch

from cltraj.config import Config
from cltraj.env import Environment
from cltraj.policies.counterfactual_mappo import CounterfactualMAPPO
from cltraj.policies.qmix import QMIX
from cltraj.records import record_policy_rollout, write_json, write_json_line
from cltraj.study import Study, summarize
from cltraj.tasks import TrainingTasks


ROOT = Path(__file__).resolve().parent
DATA = ROOT.parent
WEIGHTS = DATA / "service-weights"
BALANCED = WEIGHTS / "setting-2"
HOLDOUT = DATA / "generalization" / "6x4" / "task_suite.json"
CACHE = ROOT.parents[2] / ".cache" / "maps"
ALGORITHMS = ("Map-QMIX", "Map-CF-MAPPO")
QMIX_SETTINGS = {
    "learning_rate": 0.0005, "mixer_width": 32, "replay_capacity": 10000, "batch_size": 64,
    "warmup_steps": 256, "train_every_steps": 4, "target_sync_updates": 200,
    "exploration_steps": 4096, "final_epsilon": 0.05,
}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def freeze(path, payload):
    if path.exists():
        if read(path) != payload:
            raise ValueError(f"The frozen input changed: {path}")
    else:
        write_json(path, payload)


def prepare():
    originals = read(WEIGHTS / "sha256.json")
    sources = [BALANCED / name for name in ("effective_config.json", "summary.json", "final.pt")]
    sources.append(WEIGHTS / "task_suite.json")
    for path in sources:
        if sha(path) != originals[path.relative_to(WEIGHTS).as_posix()]:
            raise ValueError(f"Invalid archived input: {path}")
    config = read(BALANCED / "effective_config.json")
    fingerprint = config["parameters"]["fingerprint"]
    training = read(BALANCED / "summary.json")["training"]
    if (fingerprint["communication_weight"], fingerprint["localization_weight"]) != (0.5, 0.5):
        raise ValueError("Expected the balanced MAPPO anchor")
    if not training["candidate_fingerprint"] or training["service_lookahead"] or training["joint_refinement_sweeps"]:
        raise ValueError("The MAPPO checkpoint was trained with different map guidance")

    original_suite = read(sources[-1])
    expanded = read(HOLDOUT)
    suite = deepcopy(original_suite)
    suite["test"], suite["representative_test_id"] = expanded["test"], expanded["representative_test_id"]
    for task in suite["test"]:
        layout = task["map"]
        if layout in suite["map_layouts"] and suite["map_layouts"][layout] != expanded["map_layouts"][layout]:
            raise ValueError(f"Conflicting definitions for {layout}")
        suite["map_layouts"][layout] = expanded["map_layouts"][layout]
    if [task for task in suite["test"] if task in original_suite["test"]] != original_suite["test"]:
        raise ValueError("The six shared test missions must stay frozen")
    if len(suite["test"]) != 24 or len({task["map"] for task in suite["test"]}) != 6:
        raise ValueError("Expected the six-layout holdout set")

    config["source"] = "../service-weights/setting-2/effective_config.json"
    config["experiment"]["task_suite"] = "task_suite.json"
    freeze(ROOT / "task_suite.json", suite)
    freeze(ROOT / "effective_config.json", config)
    freeze(ROOT / "protocol.json", {
        "policies": list(ALGORITHMS), "seed": training["seed"], "training_joint_steps_each": training["joint_steps"],
        "checkpoint_selection": "last fixed-budget checkpoint", "shared_map_scores": True,
        "continuous_service_feasible_graph": True, "shared_navigation_prior": True,
        "additional_preflight_trajectory_refinement": False, "heldout_layouts": 6, "heldout_missions": 24,
        "balanced_mappo_checkpoint": "../service-weights/setting-2/final.pt",
        "balanced_mappo_sha256": sha(BALANCED / "final.pt"),
        "frozen_task_suite_sha256": sha(ROOT / "task_suite.json"),
        "training_suite_source_sha256": sha(sources[-1]), "test_suite_source_sha256": sha(HOLDOUT),
        "qmix": QMIX_SETTINGS,
    })


def load_study(*, test_only=False):
    file = ROOT / "effective_config.json"
    payload = read(file)
    protocol = read(ROOT / "protocol.json")
    if sha(ROOT / "task_suite.json") != protocol["frozen_task_suite_sha256"]:
        raise ValueError("The task suite changed after freezing")
    config = Config(payload["parameters"], payload["experiment"], file)
    return protocol, config, Study(config, CACHE, ROOT, test_only=test_only)


def train():
    prepare()
    protocol, config, study = load_study()
    checkpoint = ROOT / "qmix.pt"
    if checkpoint.exists():
        return
    seed, budget = protocol["seed"], protocol["training_joint_steps_each"]
    network = QMIX(config, seed, protocol["qmix"])
    environment = TrainingTasks(study.train_cases, study.worlds, seed, candidate_fingerprint=True)
    with (ROOT / "qmix_updates.jsonl").open("w", encoding="utf-8", buffering=1) as log:
        def progress(step, metrics):
            write_json_line(log, {"joint_steps": step, **metrics})
            print(f"QMIX {step:,}/{budget:,} joint steps, TD loss {metrics['mean_td_loss']:.4f}", flush=True)

        started = perf_counter()
        metadata = network.train(environment, budget, on_progress=progress)
    metadata.update(seed=seed, training_seconds=perf_counter() - started, training_task_episodes=environment.counts)
    pending = checkpoint.with_suffix(".tmp")
    torch.save({"agent": network.agent.state_dict(), "mixer": network.mixer.state_dict(), "training": metadata}, pending)
    pending.replace(checkpoint)


def evaluate():
    protocol, config, study = load_study(test_only=True)
    seed, budget = protocol["seed"], protocol["training_joint_steps_each"]
    weights = torch.load(ROOT / "qmix.pt", map_location="cpu", weights_only=True)
    qmix = QMIX(config, seed, protocol["qmix"])
    qmix.agent.load_state_dict(weights["agent"])
    qmix.mixer.load_state_dict(weights["mixer"])
    mappo = CounterfactualMAPPO(config, seed, "cpu")
    original = ROOT / protocol["balanced_mappo_checkpoint"]
    if sha(original) != protocol["balanced_mappo_sha256"]:
        raise ValueError("The MAPPO anchor changed")
    training = {ALGORITHMS[0]: weights["training"], ALGORITHMS[1]: mappo.load(original)}
    if any((row["seed"], row["joint_steps"]) != (seed, budget) for row in training.values()):
        raise ValueError("Both checkpoints must match the frozen seed and budget")
    freeze(ROOT / "evaluation_inputs.json",
           {"qmix_checkpoint_sha256": sha(ROOT / "qmix.pt"), "mappo_checkpoint_sha256": sha(original),
            "effective_config_sha256": sha(ROOT / "effective_config.json"),
            "task_suite_sha256": protocol["frozen_task_suite_sha256"]})
    raw = {}
    for tag, act in zip(ALGORITHMS, (qmix.act, mappo.act), strict=True):
        raw[tag] = {}
        for name, case in study.test:
            directory = ROOT / "rollouts" / tag / name
            directory.mkdir(parents=True, exist_ok=True)
            trace, result = directory / "evaluation_steps.jsonl.gz", directory / "metrics.json"
            if result.exists() and trace.exists():
                row = read(result)
            else:
                environment = Environment(case, study.worlds.get(case))
                row = record_policy_rollout(case, environment, act, directory)
                write_json(result, row)
            raw[tag][name] = row
            print(f"{tag} {name}: arrived={row['all_arrived']}, cycles={row['joint_steps']}", flush=True)
    write_json(ROOT / "evaluation.json", {"training": training, "results": raw})


def audit(case, path, metrics):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream]
    if (len(rows) != metrics["joint_steps"] or rows[-1]["terminated"] != metrics["all_arrived"]
            or [row["step"] for row in rows] != list(range(1, len(rows) + 1))):
        raise ValueError(f"Unexpected rollout record: {path}")
    positions = np.asarray([[task["start_m"] for task in case.tasks], *(row["position_m"] for row in rows)])
    if metrics["all_arrived"]:
        np.testing.assert_array_equal(positions[-1], [task["goal_m"] for task in case.tasks])
    active = np.asarray([row["active_before"] for row in rows])
    rate = np.asarray([row["rate_bps"] for row in rows])[active]
    peb = np.asarray([row["peb_m"] for row in rows], dtype=float)[active]
    finite = peb[np.isfinite(peb)]
    service = case["fingerprint"]
    joint = (rate >= service["required_rate_bps"]) & (peb <= service["required_peb_m"])
    np.testing.assert_allclose([rate.mean() / 1e6, joint.mean()], [metrics["mean_rate_mbps"], metrics["joint_service_pass_rate"]])
    if finite.size:
        np.testing.assert_allclose(finite.mean(), metrics["mean_finite_peb_m"])
    first, second = np.triu_indices(len(case.tasks), k=1)
    relative = positions[:, first] - positions[:, second]
    delta = np.diff(relative, axis=0)
    time = np.clip(-(relative[:-1] * delta).sum(axis=2) / np.maximum((delta ** 2).sum(axis=2), 1e-12), 0, 1)
    distance = np.linalg.norm(relative[:-1] + time[..., None] * delta, axis=2).min(axis=1)
    np.testing.assert_allclose(distance, [row["min_separation_m"] for row in rows])
    np.testing.assert_allclose(distance.min(), metrics["min_separation_m"])
    return int((distance < case["motion"]["min_separation_m"] - 1e-9).sum())


def report():
    protocol, _, study = load_study(test_only=True)
    evaluation = read(ROOT / "evaluation.json")
    fields = ("all_arrived", "mean_rate_mbps", "mean_finite_peb_m", "joint_service_pass_rate",
              "mission_time_s", "mean_uav_path_length_m", "min_separation_m", "navigation_fallback_rate")
    aggregate = {}
    with (ROOT / "per_task.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow(("method", "layout", "task", *fields, "safety_violation_cycles"))
        for tag in ALGORITHMS:
            raw = evaluation["results"][tag]
            if set(raw) != {name for name, _ in study.test}:
                raise ValueError(f"Unexpected test set for {tag}")
            violations = 0
            for name, case in study.test:
                trace = ROOT / "rollouts" / tag / name / "evaluation_steps.jsonl.gz"
                row = raw[name]
                invalid = audit(case, trace, row)
                violations += invalid
                writer.writerow((tag, case["scene"]["layout_id"], name, *(row[field] for field in fields), invalid))
            result = summarize(raw, study.test)
            average = result["equal_map_mean"]
            aggregate[tag] = {field: average[field] for field in fields}
            training = evaluation["training"][tag]
            aggregate[tag].update(completed=sum(row["all_arrived"] for row in raw.values()),
                                  min_separation_m=min(row["min_separation_m"] for row in raw.values()),
                                  safety_violation_cycles=violations,
                                  navigation_fallback_steps=sum(row["navigation_fallback_steps"] for row in raw.values()),
                                  total_joint_steps=sum(row["joint_steps"] for row in raw.values()),
                                  counterfactual_branches=training.get("counterfactual_branches", 0))
    write_json(ROOT / "summary.json", {"protocol": protocol, "methods": aggregate})
    lines = ["# 同地图 MARL 算法对比", "",
             "两组使用同一地图评分输入、导航先验、团队奖励、动作掩码和执行安全规则。"
             "均按种子 0 和 8,192 个实际联合交互步训练，使用最终检查点，直接回放策略。"
             "MAPPO 使用归档的均衡权重检查点，QMIX 使用共享的前馈 Q 网络和状态条件单调混合网络。", "",
             "| 方法 | 全员到达 | 平均下行速率（Mbit/s） | 平均三维 PEB（m） | 联合达标率（%） | 平均任务用时（s） | "
             "平均单机航程（m） | 最小机间距（m） | 违规周期 |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for tag, row in aggregate.items():
        lines.append(f"| {tag} | {row['completed']}/{len(study.test)} | {row['mean_rate_mbps']:.2f} | "
                     f"{row['mean_finite_peb_m']:.2f} | {100 * row['joint_service_pass_rate']:.2f} | "
                     f"{row['mission_time_s']:.2f} | {row['mean_uav_path_length_m']:.2f} | "
                     f"{row['min_separation_m']:.2f} | {row['safety_violation_cycles']} |")
    qm, cf = (aggregate[tag] for tag in ALGORITHMS)
    lines.extend(("", "六张留出布局各含四项配对任务。任务内平均 PEB 使用有限的在途样本，随后在布局内、布局间等权平均。"
                  "联合达标率将定位不可用计为未达标。以上结果对应单个冻结种子的等交互预算对比。", "",
                  f"Map-QMIX 有 {qm['navigation_fallback_steps']}/{qm['total_joint_steps']} 个周期调用共同续飞保护，"
                  f"Map-CF-MAPPO 有 {cf['navigation_fallback_steps']}/{cf['total_joint_steps']} 个周期。"
                  f"在相同的实际交互预算下，反事实 MAPPO 训练另计算了 {cf['counterfactual_branches']:,} 个反事实分支。", "",
                  "[逐任务数据](per_task.csv) · [运行协议](protocol.json) · [训练日志](qmix_updates.jsonl)"))
    (ROOT / "comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    files = [path for path in ROOT.rglob("*") if path.is_file() and path.name != "sha256.json"
             and "__pycache__" not in path.parts]
    write_json(ROOT / "sha256.json", {path.relative_to(ROOT).as_posix(): sha(path) for path in sorted(files)})
    print(f"Verified {len(ALGORITHMS) * len(study.test)} held-out rollouts.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("all", "train", "evaluate", "report"))
    phase = parser.parse_args().phase
    if phase in ("train", "all"):
        train()
    if phase in ("evaluate", "all"):
        evaluate()
    if phase in ("report", "all"):
        report()
