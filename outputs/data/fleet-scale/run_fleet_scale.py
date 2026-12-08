"""Evaluate the same trained actor over paired two-, three-, and four-UAV missions."""

import gzip
from hashlib import file_digest
import json
import os
from pathlib import Path
import platform
from time import perf_counter
from zlib import crc32

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import numpy as np
import torch

from cltraj.config import Config, parameter_variant
from cltraj.env import Environment
from cltraj.policies.counterfactual_mappo import CounterfactualMAPPO
from cltraj.records import write_json
from cltraj.study import METHODS, Study


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT.parent / "generalization" / "6x4" / "effective_config.json"
CHECKPOINT = ROOT.parent / "city-crossing" / "seed-0-update-15.pt"
COUNTS = (2, 3, 4)
LAYOUTS = ("test-map-2", "test-map-5")
METHOD_IDS = (*METHODS, "geodesic")
ENDPOINT_GAP_M = 25.0
FOURTH_UAV_OD_M = 250.0
ROUTE_INTERACTION_RADIUS_M = 80.0
EXTRA_UAV_SEED = 1146138


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def with_tasks(case, tasks):
    return parameter_variant(case, {"scene": {"uav_count": len(tasks), "tasks": tasks}})


def nearby_route(start, goal, starts, goals):
    relative = start[:2] - starts[:, :2]
    velocity = goal[:2] - goals[:, :2] - relative
    squared_speed = (velocity * velocity).sum(axis=1)
    closest_time = np.clip(-(relative * velocity).sum(axis=1) / np.maximum(squared_speed, 1e-12), 0, 1)
    return np.linalg.norm(relative + closest_time[:, None] * velocity, axis=1).min() <= ROUTE_INTERACTION_RADIUS_M


def add_fourth_uav(case, world, name):
    geometry = world.geometry
    usable = np.flatnonzero(geometry.adjacent[:, 0] >= 0)
    starts, goals = (np.asarray([task[key] for task in case.tasks]) for key in ("start_m", "goal_m"))
    next_id = max(task["uav_id"] for task in case.tasks) + 1
    rng = np.random.default_rng(EXTRA_UAV_SEED + crc32(name.encode("utf-8")))
    for draw in range(1, 4097):
        start, goal = geometry.positions[rng.choice(usable, size=2, replace=False)]
        if (np.linalg.norm(start[:2] - goal[:2]) < FOURTH_UAV_OD_M
                or np.linalg.norm(starts - start, axis=1).min() < ENDPOINT_GAP_M
                or np.linalg.norm(goals - goal, axis=1).min() < ENDPOINT_GAP_M
                or not nearby_route(start, goal, starts, goals)):
            continue
        tasks = [*case.tasks, {"uav_id": next_id, "start_m": start.tolist(), "goal_m": goal.tolist()}]
        candidate = with_tasks(case, tasks)
        try:
            Environment(candidate, world, candidate_fingerprint=False).reset()
        except ValueError as error:
            if "safe geometric route" not in str(error) and "unreachable" not in str(error):
                raise
        else:
            return candidate, draw
    raise RuntimeError(f"No feasible fourth-UAV route for {name}")


def geometry_preflight(study, selected, archive):
    cases, records = {}, []
    for name, nominal in selected:
        world = study.worlds.get(nominal)
        expanded, draw = add_fourth_uav(nominal, world, name)
        variants = (with_tasks(nominal, nominal.tasks[:2]), nominal, expanded)
        for count, variant in zip(COUNTS, variants, strict=True):
            environment = Environment(variant, world, candidate_fingerprint=False)
            environment.reset()
            cases[count, name] = variant
            records.append({"uav_count": count, "task": name, "layout": nominal["scene"]["layout_id"],
                            "uavs": variant.tasks, "fourth_uav_draw": draw if count == 4 else None,
                            "safe_reference_cycles": len(environment.snapshot().arrival.actions),
                            "common_graph_voxels": int((world.geometry.adjacent[:, 0] >= 0).sum()),
                            "map_id": world.offline.map_id})
    frozen = {"source_task_suite_sha256": sha256(SOURCE.with_name("task_suite.json")), "cases": records}
    path = archive / "task_suite.json"
    if path.exists() and frozen != read_json(path):
        raise RuntimeError("Preflight does not reproduce the frozen fleet-size design")
    write_json(path, frozen)
    return cases


def audit_trace(trace, count, config, metrics):
    with gzip.open(trace, "rt", encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream]
    minimum = min(row["min_separation_m"] for row in rows)
    violations = sum(row["min_separation_m"] < config["motion"]["min_separation_m"] - 1e-9 for row in rows)
    if (len(rows) != metrics["joint_steps"] or minimum != metrics["min_separation_m"]
            or any(len(row["position_m"]) != count for row in rows)):
        raise RuntimeError(f"Trace and summary do not match: {trace}")
    return {"safety_violation_cycles": violations,
            "same_station_share_rate": sum(metrics["uav_co_served_cycles"]) / metrics["active_uav_steps"]}


def run():
    saved = read_json(SOURCE)
    suite = read_json(SOURCE.with_name("task_suite.json"))
    experiment = {**saved["experiment"], "task_suite": "task_suite.json"}
    config = Config(saved["parameters"], experiment, SOURCE)
    if len(config.stations) != 12 or len(config.tasks) != 3 or not config.continuous_service:
        raise ValueError("The archive must supply the nominal 3-UAV, 12-station service graph")
    study = Study(config, None, ROOT, test_only=True)
    selected = [(name, case) for name, case in study.test if case["scene"]["layout_id"] in LAYOUTS
                and name.rsplit("-", 1)[-1] in {"1", "2"}]
    if len(selected) != 4:
        raise ValueError("The fixed test set must contain two tasks from each of two layouts")
    inference = saved["actor_inference_training"]
    actor_config = parameter_variant(config, {"training": inference})
    if sha256(CHECKPOINT) != saved["checkpoint_sha256"]:
        raise ValueError("The checkpoint differs from the main comparison")
    actor = CounterfactualMAPPO(actor_config, 0, "cpu")
    actor.load(CHECKPOINT)
    actor.actor.eval()
    print("Preflight: building both shared nominal maps and fixing paired endpoints", flush=True)
    cases = geometry_preflight(study, selected, ROOT)
    if {case["observation"]["actor_input_dim"] for case in cases.values()} != {config["observation"]["actor_input_dim"]}:
        raise RuntimeError("Fleet-size evaluation changed the actor input shape")

    write_json(ROOT / "effective_config.json", {**config.snapshot(), "source": "../generalization/6x4/effective_config.json",
                                              "actor_inference_training": inference,
                                              "map_layouts": {layout: suite["map_layouts"][layout] for layout in LAYOUTS}})
    write_json(ROOT / "protocol.json", {
        "counts": COUNTS, "station_count": 12, "methods": METHOD_IDS, "layouts": LAYOUTS, "tasks_per_layout": 2,
        "source_config_sha256": sha256(SOURCE), "checkpoint": "../city-crossing/seed-0-update-15.pt",
        "checkpoint_sha256": sha256(CHECKPOINT), "seed": 0, "checkpoint_update": 15, "training": False,
        "fixed_graph": "same 3-UAV nominal service-screened graph for all counts; services recomputed per actual fleet",
        "site_protocol": "actual joint TDMA/SINR and TDOA thresholds; no task selection by compared method outcomes",
        "mission_pairing": "first two UAV IDs; all three original UAVs; one deterministic fourth UAV added",
        "extra_uav_seed": EXTRA_UAV_SEED, "extra_uav_horizontal_od_m": FOURTH_UAV_OD_M,
        "extra_uav_endpoint_gap_m": ENDPOINT_GAP_M, "relative_direct_route_nearness_m": ROUTE_INTERACTION_RADIUS_M,
        "actor_input_dim": config["observation"]["actor_input_dim"], "neighbor_slots": config["observation"]["neighbor_slots"],
        "map_build_seconds": study.worlds.build_seconds, "map_timing": "cold, no cache; shared across fleet sizes",
        "runtime": {"system": platform.platform(), "cpu": os.environ.get("PROCESSOR_IDENTIFIER", platform.processor()),
                    "python": platform.python_version(), "torch": torch.__version__, "threads": torch.get_num_threads()},
    })

    results = []
    for count in COUNTS:
        for name, nominal in selected:
            case = cases[count, name]
            study.figure = name
            for method in METHOD_IDS:
                out = ROOT / "trajectories" / str(count) / name / method
                out.mkdir(parents=True, exist_ok=True)
                metrics_path = out / "metrics.json"
                trace = out / "evaluation_steps.jsonl.gz"
                if metrics_path.exists() and trace.exists():
                    row = read_json(metrics_path)
                    audit_trace(trace, count, case, row)
                else:
                    options = {"candidate_fingerprint": method == METHODS[0], "search": method == METHODS[1]}
                    if method == METHODS[0]:
                        options.update(actor=actor, refinement_sweeps=study.protocol["trajectory_refinement"]["sweeps"])
                    started = perf_counter()
                    row = study.evaluate([(name, case)], directory=out, **options)[name]
                    row["evaluation_wall_seconds"] = perf_counter() - started
                    row.update(audit_trace(trace, count, case, row))
                    row.update(uav_count=count, layout=nominal["scene"]["layout_id"], task=name, method=method)
                    write_json(metrics_path, row)
                results.append(row)
                print(f"{len(results):2d}/36  {count} UAVs  {name}  {method}  "
                      f"arrived={row['all_arrived']}  joint={row['joint_service_pass_rate']:.1%}  "
                      f"wall={row['evaluation_wall_seconds']:.1f}s", flush=True)
    write_json(ROOT / "per_task.json", results)


if __name__ == "__main__":
    run()
