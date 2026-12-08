"""Train, replay, or report the archived ground-station count comparison."""

import argparse
from dataclasses import replace
from hashlib import file_digest
import json
import os
from pathlib import Path
from time import perf_counter

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

from cltraj.config import Config
from cltraj.env import Environment
from cltraj.policies.trajectory_refinement import TrajectoryRefinement
from cltraj.records import record_policy_rollout, write_json, write_json_line
from cltraj.study import METHODS, Study
from cltraj.tasks import TrainingTasks


ROOT = Path(__file__).resolve().parent
CACHE = ROOT.parents[2] / ".cache" / "maps"
COUNTS = (9, 12, 16)
METHOD_IDS = (*METHODS, "geodesic")
MAPPO, MURM = METHODS


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def archive_config(count):
    path = ROOT / f"config-{count}.json"
    saved = read(path)
    return Config(saved["parameters"], saved["experiment"], path)


def train(count, destination):
    from cltraj.policies.counterfactual_mappo import CounterfactualMAPPO

    destination.mkdir(parents=True, exist_ok=False)
    protocol = read(ROOT / "protocol.json")
    seed, budget = protocol["seed"], protocol["training_joint_steps_per_count"]
    config = archive_config(count)
    config = replace(config, experiment={**config.experiment, "task_suite": protocol["training_task_suite"]})
    study = Study(config, CACHE, destination)
    actor = CounterfactualMAPPO(config, seed, "cpu")
    environment = TrainingTasks(study.train_cases, study.worlds, seed, candidate_fingerprint=True)
    with (destination / "updates.jsonl").open("w", encoding="utf-8", buffering=1) as log:
        def on_update(update, steps, statistics):
            write_json_line(log, {"update": update, "joint_steps": steps, **statistics})

        start = perf_counter()
        result = actor.train(environment, max_steps=budget, on_update=on_update)
        result["wall_seconds"] = perf_counter() - start
    if result["joint_steps"] != budget:
        raise ValueError("The training used a different budget")
    result.update(seed=seed, method=MAPPO, station_count=count, candidate_fingerprint=True,
                  training_task_episodes=environment.counts)
    checkpoint = destination / "final.pt"
    actor.save(checkpoint, result)
    write_json(destination / "training.json", {**result, "checkpoint_sha256": digest(checkpoint)})


def replay(destination):
    from cltraj.policies.counterfactual_mappo import CounterfactualMAPPO
    from service_refinement import refine_replay

    destination.mkdir(parents=True, exist_ok=False)
    protocol = read(ROOT / "protocol.json")
    name, seed = protocol["task"], protocol["seed"]
    training_budget = protocol["training_joint_steps_per_count"]
    rows, choices = [], {}
    refinement_output = destination / "service-refinement"
    for count in COUNTS:
        config = archive_config(count)
        study = Study(config, CACHE, destination, test_only=True)
        case = dict(study.test)[name]
        world = study.worlds.get(case)
        study.figure = name
        checkpoint = ROOT / protocol["checkpoint_paths"][str(count)]
        if digest(checkpoint) != protocol["checkpoint_sha256"][str(count)]:
            raise ValueError(f"Invalid {count}-station checkpoint")
        actor = CounterfactualMAPPO(config, seed, "cpu")
        training = actor.load(checkpoint)
        if training["station_count"] != count or training["joint_steps"] != training_budget:
            raise ValueError("The checkpoint does not match its archived training configuration")
        actor.actor.eval()
        for method in METHOD_IDS:
            out = destination / "trajectories" / str(count) / method
            out.mkdir(parents=True)
            if method == MAPPO:
                env = Environment(case, world)
                limits = study.protocol["trajectory_refinement"]
                planner = TrajectoryRefinement(env, actor.act, limits["sweeps"], peb_tail=limits)
                result = record_policy_rollout(case, env, planner, out, prepare=planner.prepare)
                result.update(planner.statistics)
            else:
                result = study.evaluate([(name, case)], directory=out, candidate_fingerprint=False, search=method == MURM)[name]
            result.update(station_count=count, layout=case["scene"]["layout_id"], task=name, method=method)
            write_json(out / "metrics.json", result)
            rows.append(result)
            if method == MAPPO:
                choices[str(count)] = refine_replay(case, world, actor, out, refinement_output / str(count), result)
            print(f"{count} stations {method}: arrived={result['all_arrived']}", flush=True)
    write_json(destination / "per_replay.json", rows)
    write_json(refinement_output / "selection.json", choices)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="phase", required=True)
    training = commands.add_parser("train")
    training.add_argument("--stations", type=int, required=True, choices=COUNTS)
    training.add_argument("--output", type=Path, required=True)
    simulation = commands.add_parser("replay")
    simulation.add_argument("--output", type=Path, required=True)
    reporting = commands.add_parser("report")
    reporting.add_argument("--replays", type=Path, default=ROOT)
    reporting.add_argument("--figure-output", type=Path)
    args = parser.parse_args()
    if args.phase == "train":
        train(args.stations, args.output)
    elif args.phase == "replay":
        replay(args.output)
    else:
        from report_case import report

        report(args.replays.resolve(), args.figure_output)
