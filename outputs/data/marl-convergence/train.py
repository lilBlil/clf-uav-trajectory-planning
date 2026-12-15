"""Train four map-aided MARL methods and log round-by-round validation rewards."""

import argparse
from hashlib import file_digest
import json
import os
from pathlib import Path
from time import perf_counter

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import torch

from cltraj.config import Config
from cltraj.env import Environment
from cltraj.evaluation import evaluate_policy
from cltraj.policies.counterfactual_mappo import CounterfactualMAPPO
from cltraj.policies.qmix import QMIX
from cltraj.records import write_json, write_json_line
from cltraj.study import Study
from cltraj.tasks import TrainingTasks


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT.parent / "marl-comparison"
CACHE = ROOT.parents[2] / ".cache" / "maps"
METHODS = {
    "counterfactual": "Map-CF-MAPPO",
    "mappo": "Map-MAPPO",
    "ippo": "Map-IPPO",
    "qmix": "Map-QMIX",
}
SEED = 0
ROUNDS = 8
ROUND_STEPS = 2048


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def freeze(path, value):
    if path.exists():
        if read(path) != value:
            raise ValueError(f"The frozen experiment differs from {path}")
    else:
        write_json(path, value)


def prepare():
    source_files = ("effective_config.json", "task_suite.json", "protocol.json")
    sources = {name: sha(SOURCE / name) for name in source_files}
    source_manifest = read(SOURCE / "sha256.json")
    if any(source_manifest[name] != checksum for name, checksum in sources.items()):
        raise ValueError("The source experiments differ from their archive")
    suite = read(SOURCE / "task_suite.json")
    protocol = read(SOURCE / "protocol.json")
    settings = read(SOURCE / "effective_config.json")
    settings["source"] = "../marl-comparison/effective_config.json"
    settings["parameters"]["training"]["rollout_steps_per_update"] = ROUND_STEPS
    settings["parameters"]["reproducibility"]["evaluation_interval_updates"] = 0
    freeze(ROOT / "effective_config.json", settings)
    freeze(ROOT / "task_suite.json", suite)
    freeze(ROOT / "protocol.json", {
        "methods": METHODS, "seed": SEED, "rounds": ROUNDS, "joint_steps_per_round": ROUND_STEPS,
        "training_from_scratch": True, "checkpoint_selection": "last fixed-budget checkpoint",
        "reward_metric": "arithmetic mean of undiscounted cumulative team reward over all fixed validation tasks",
        "validation_tasks": [task["id"] for task in suite["validation"]],
        "shared_settings": "map observations, navigation prior, team reward, action masks, safety and arrival guard",
        "validation_execution": "deterministic argmax, no additional preflight trajectory refinement",
        "qmix": protocol["qmix"], "source_sha256": sources,
    })


def setup():
    config_path = ROOT / "effective_config.json"
    settings = read(config_path)
    protocol = read(ROOT / "protocol.json")
    return protocol, Config(settings["parameters"], settings["experiment"], config_path)


def save_checkpoint(model, method, path, metadata):
    temporary = path.with_suffix(".tmp")
    if method == "qmix":
        torch.save({"agent": model.agent.state_dict(), "mixer": model.mixer.state_dict(), "training": metadata}, temporary)
    else:
        model.save(temporary, metadata)
    temporary.replace(path)


def train(method):
    protocol, config = setup()
    seed = protocol["seed"]
    round_steps, rounds = protocol["joint_steps_per_round"], protocol["rounds"]
    budget = round_steps * rounds
    directory = ROOT / method
    directory.mkdir(exist_ok=True)
    if (directory / "training.json").is_file():
        if sha(directory / "final.pt") != read(directory / "training.json")["checkpoint_sha256"]:
            raise ValueError(f"The checkpoint changed for {method}")
        return
    study = Study(config, CACHE, directory)
    environment = TrainingTasks(study.train_cases, study.worlds, seed, candidate_fingerprint=True)
    model = QMIX(config, seed, protocol["qmix"]) if method == "qmix" else CounterfactualMAPPO(config, seed, mode=method)
    validation = [(name, case, Environment(case, study.worlds.get(case))) for name, case in study.validation]

    with (directory / "rounds.jsonl").open("w", encoding="utf-8", buffering=1) as log:
        validation_seconds = 0.0

        def monitor(steps, training_metrics):
            nonlocal validation_seconds
            started = perf_counter()
            replays = {}
            for name, case, env in validation:
                result = evaluate_policy(case, env, model.act)
                replays[name] = {"reward": -result["objective_cost_observed"], "all_arrived": result["all_arrived"],
                                 "joint_steps": result["joint_steps"], "min_separation_m": result["min_separation_m"]}
            validation_seconds += perf_counter() - started
            reward = sum(row["reward"] for row in replays.values()) / len(replays)
            round_number = steps // round_steps
            write_json_line(log, {"round": round_number, "joint_steps": steps, "mean_validation_reward": reward,
                                  "validation": replays, "training_metrics": training_metrics})
            print(f"{METHODS[method]} round {round_number}/{rounds}: reward={reward:.2f}", flush=True)

        started = perf_counter()
        monitor(0, {})
        if method == "qmix":
            metadata = model.train(environment, budget, on_progress=monitor, progress_interval=round_steps)
        else:
            metadata = model.train(environment, max_steps=budget, on_update=lambda _, steps, stats: monitor(steps, stats))
        seconds = perf_counter() - started - validation_seconds

    if metadata["joint_steps"] != budget:
        raise ValueError(f"The training budget changed for {method}")
    metadata.update(method=method, seed=seed, training_seconds=seconds, training_task_episodes=environment.counts)
    checkpoint = directory / "final.pt"
    save_checkpoint(model, method, checkpoint, metadata)
    write_json(directory / "training.json", {**metadata, "checkpoint_sha256": sha(checkpoint)})


def evaluate():
    protocol, config = setup()
    study = Study(config, CACHE, ROOT, test_only=True)
    seed = protocol["seed"]
    results = {}
    for method in protocol["methods"]:
        directory = ROOT / method
        checkpoint = directory / "final.pt"
        training = read(directory / "training.json")
        if (sha(checkpoint) != training["checkpoint_sha256"]
                or training["joint_steps"] != protocol["rounds"] * protocol["joint_steps_per_round"]):
            raise ValueError(f"The final checkpoint does not match the training record for {method}")
        if method == "qmix":
            model = QMIX(config, seed, protocol["qmix"])
            model.agent.load_state_dict(torch.load(checkpoint, weights_only=True, map_location="cpu")["agent"])
        else:
            model = CounterfactualMAPPO(config, seed, mode=method)
            model.load(checkpoint)
        results[method] = study.evaluate(study.test, actor=model)
        print(f"{METHODS[method]}: completed final-checkpoint evaluation on {len(study.test)} tasks", flush=True)
    write_json(ROOT / "heldout.json", results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", choices=("prepare", "evaluate", *METHODS))
    method = parser.parse_args().method
    if method == "prepare":
        prepare()
    elif method == "evaluate":
        evaluate()
    else:
        train(method)
