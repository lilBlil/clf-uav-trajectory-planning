"""Prepare and run an equal-budget service-weight sensitivity pilot."""

import argparse
from copy import deepcopy
from dataclasses import replace
from hashlib import file_digest
from itertools import product
import json
import os
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import numpy as np

from cltraj.config import Config, parameter_variant
from cltraj.env import Environment
from cltraj.evaluation import evaluate_policy
from cltraj.policies.geodesic import act as geodesic
from cltraj.records import write_json
from cltraj.sensitivity import _reference_cost
from cltraj.study import Study
from cltraj.tasks import TaskWorlds, task_splits


ROOT = Path(__file__).resolve().parent
SOURCE = Path("outputs/data/generalization/3x2")
DESIGN = Path("configs/experiments/counterfactual_mappo.json")
CACHE = Path(".cache/maps")
STEPS = 8192
SEED = 0


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def config_from(directory):
    path = directory / "effective_config.json"
    config = read(path)
    return Config(config["parameters"], config["experiment"], path)


def with_tasks(case, tasks):
    return replace(case, parameters={**case.parameters, "scene": {**case["scene"], "tasks": tasks}})


def check(case, world):
    try:
        env = Environment(case, world, candidate_fingerprint=False)
        env.reset()
    except ValueError:
        return None
    row = evaluate_policy(case, env, geodesic)
    if row["all_arrived"] and row["joint_service_pass_rate"] == 1:
        return {key: row[key] for key in ("joint_steps", "min_separation_m", "joint_service_pass_rate")}
    return None


def endpoint_options(task, siblings, geometry, min_separation):
    start = np.asarray(task["start_m"])
    goal = np.asarray(task["goal_m"])
    ids = [geometry.voxel_id(point, require_center=True) for point in (start, goal)]
    allowed = geometry.adjacent[:, 0] >= 0
    if allowed[ids].all() and np.isfinite(geometry.navigation_distances([ids[0]])[ids[1]]):
        return [(0.0, task)]

    positions = geometry.positions
    keys = ("start_m", "goal_m")
    points = (start, goal)
    od_limit = min(200.0, np.linalg.norm((goal - start)[:2]))
    options = []
    for fixed, anchor in enumerate(ids):
        if not allowed[anchor]:
            continue
        moving = 1 - fixed
        eligible = np.isfinite(geometry.navigation_distances([anchor])) & allowed
        eligible &= np.linalg.norm(positions[:, :2] - points[fixed][:2], axis=1) >= od_limit
        for other in siblings:
            eligible &= np.linalg.norm(positions - other[keys[moving]], axis=1) >= min_separation
        candidates = np.flatnonzero(eligible)
        shifts = np.linalg.norm(positions[candidates] - points[moving], axis=1)
        for index in np.argsort(shifts, kind="stable")[:12]:
            options.append((float(shifts[index]), {**task, keys[moving]: positions[candidates[index]].tolist()}))
    return options


def repair(case, world, geometry):
    original = case.tasks
    options = [endpoint_options(task, [other for other in original if other is not task], geometry,
                                case["motion"]["min_separation_m"]) for task in original]
    for group in sorted(product(*options), key=lambda group: sum(shift for shift, _ in group)):
        tasks = [item for _, item in group]
        if report := check(with_tasks(case, tasks), world):
            report["endpoint_changes"] = [
                {"uav_id": old["uav_id"], "field": key, "from_m": old[key], "to_m": new[key],
                 "shift_m": float(np.linalg.norm(np.asarray(new[key]) - old[key]))}
                for old, new in zip(original, tasks, strict=True) for key in ("start_m", "goal_m") if old[key] != new[key]
            ]
            return tasks, report
    raise ValueError("No certified repair found")


def prepare():
    frozen = ROOT / "task_suite.json"
    if frozen.exists():
        raise FileExistsError(frozen)
    config = config_from(SOURCE)
    suite = deepcopy(read(SOURCE / "task_suite.json"))
    splits = task_splits(config)
    worlds = TaskWorlds(CACHE)
    preflight = {}
    for label, cases in zip(("train", "validation", "test"), splits[:3], strict=True):
        records = {row["id"]: row for row in suite[label]}
        preflight[label] = {}
        for name, case in cases:
            world = worlds.get(case)
            report = check(case, world)
            if report is None:
                if label == "test":
                    raise ValueError(f"The archived test mission no longer passes: {name}")
                records[name]["uavs"], report = repair(case, world, world.geometry)
            preflight[label][name] = report
            print(label, name, report, flush=True)
    if suite["test"] != read(SOURCE / "task_suite.json")["test"]:
        raise ValueError("Test missions must match the frozen cross-layout archive")
    write_json(frozen, suite)
    write_json(ROOT / "preflight.json", {"task_suite_sha256": sha(frozen), "source_test_suite_sha256": sha(SOURCE / "task_suite.json"),
                                         "results": preflight})
    config = replace(config, source=ROOT / "effective_config.json")
    write_json(config.source, config.snapshot())
    write_json(ROOT / "protocol.json", {"seed": SEED, "joint_training_steps": STEPS,
                                         "training_from_scratch": True, "mode": "lightweight_weight_sweep",
                                         "test_archive": SOURCE.as_posix(), "trained_method": "Map-CF-MAPPO",
                                         "test_layouts": 3, "test_tasks": 6,
                                         "weights": read(DESIGN)["protocol"]["sensitivity"]["service-weights"]})


def run(index):
    config = config_from(ROOT)
    preflight = read(ROOT / "preflight.json")
    if sha(ROOT / "task_suite.json") != preflight["task_suite_sha256"]:
        raise ValueError("The frozen pilot task suite has changed")
    protocol = read(ROOT / "protocol.json")
    if not 1 <= index <= len(protocol["weights"]):
        raise ValueError(f"Setting must be between 1 and {len(protocol['weights'])}")
    comm, loc = protocol["weights"][index - 1]
    variant = parameter_variant(config, {"fingerprint": {"communication_weight": comm, "localization_weight": loc}})
    output = ROOT / f"setting-{index}"
    output.mkdir(exist_ok=False)
    variant = replace(variant, source=output / "effective_config.json",
                      experiment={**variant.experiment, "task_suite": f"../{config.experiment['task_suite']}"})
    write_json(variant.source, {**variant.snapshot(), "source": "../effective_config.json"})
    study = Study(variant, CACHE, output)
    train_result, test_results = study.train(SEED, output, STEPS, "cpu",
                                            reference_cost=_reference_cost(config),
                                            refinement_sweeps=study.protocol["trajectory_refinement"]["sweeps"])
    if train_result["joint_steps"] != STEPS:
        raise ValueError("The run used a different training budget")
    print(f"Completed wC={comm}, wL={loc} with {len(test_results)} fixed test missions.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prepare", "train"))
    parser.add_argument("--setting", type=int)
    args = parser.parse_args()
    if args.phase == "prepare":
        prepare()
    else:
        if args.setting is None:
            parser.error("--setting is required to train a weight variant")
        run(args.setting)
