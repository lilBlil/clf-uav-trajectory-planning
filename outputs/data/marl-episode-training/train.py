"""Run the four map-aided MARL methods on the original 4,000-episode schedule."""

import argparse
from hashlib import file_digest
import json
import os
from pathlib import Path
from statistics import mean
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
METHODS = {"counterfactual": "Map-CF-MAPPO", "mappo": "Map-MAPPO", "qmix": "Map-QMIX", "ippo": "Map-IPPO"}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def freeze(path, value):
    if not path.exists():
        write_json(path, value)
    elif read(path) != value:
        raise ValueError(f"The frozen experiment differs from {path}")


def prepare():
    names = ("effective_config.json", "task_suite.json", "protocol.json")
    sources = {name: sha(SOURCE / name) for name in names}
    manifest = read(SOURCE / "sha256.json")
    if any(manifest[name] != checksum for name, checksum in sources.items()):
        raise ValueError("Source data do not match the archived manifest")
    config = read(SOURCE / names[0])
    config["source"] = "../marl-comparison/effective_config.json"
    suite = read(SOURCE / names[1])
    freeze(ROOT / names[0], config)
    freeze(ROOT / names[1], suite)
    freeze(ROOT / names[2], {
        "methods": METHODS, "seed": 0, "episodes": 4000, "episodes_per_round": 8, "ema_alpha": 0.12,
        "validation_interval_rounds": 50, "resume_interval_rounds": 10,
        "validation_tasks": [task["id"] for task in suite["validation"]],
        "reward_metric": "mean of 8 consecutive training-episode sums of undiscounted team rewards",
        "episode_end": "all UAVs arrive, or the shared episode step cap is reached",
        "checkpoint_selection": "last fixed-budget checkpoint after training from scratch",
        "ppo_rollout": "8 complete training episodes per update; bootstrap on timeout",
        "qmix": read(SOURCE / names[2])["qmix"],
        "legacy_figure": "first submission Figure 4(a); 4,000 episodes, 8 per round, EMA alpha 0.12",
        "source_sha256": sources,
    })


def setup():
    path = ROOT / "effective_config.json"
    settings = read(path)
    return read(ROOT / "protocol.json"), Config(settings["parameters"], settings["experiment"], path)


def atomic_save(path, payload):
    temporary = path.with_suffix(".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def save_resume(path, model, environment, row, totals):
    order = [int(index) for index in environment.order]
    environment.order = iter(order)
    atomic_save(path, {
        "progress": {**totals, **{name: row[name] for name in ("round", "joint_steps", "episodes")}},
        "actor": model.actor.state_dict(), "critic": model.critic.state_dict(),
        "actor_optimizer": model.actor_optimizer.state_dict(), "critic_optimizer": model.critic_optimizer.state_dict(),
        "value_scale": vars(model.value_scale), "rng": model.rng.bit_generator.state,
        "torch_rng": torch.get_rng_state(), "task_rng": environment.rng.bit_generator.state,
        "task_order": order, "task_counts": environment.counts, "protocol_sha256": sha(ROOT / "protocol.json"),
    })


def restore_resume(path, model, environment):
    saved = torch.load(path, weights_only=True, map_location="cpu")
    if saved["protocol_sha256"] != sha(ROOT / "protocol.json"):
        raise ValueError("Training checkpoint and protocol differ")
    model.actor.load_state_dict(saved["actor"])
    model.critic.load_state_dict(saved["critic"])
    model.actor_optimizer.load_state_dict(saved["actor_optimizer"])
    model.critic_optimizer.load_state_dict(saved["critic_optimizer"])
    model.value_scale.__dict__.update(saved["value_scale"])
    model.rng.bit_generator.state = saved["rng"]
    torch.set_rng_state(saved["torch_rng"])
    environment.rng.bit_generator.state = saved["task_rng"]
    environment.order, environment.counts = iter(saved["task_order"]), saved["task_counts"]
    return saved["progress"]


def train(method):
    protocol, config = setup()
    budget, batch, seed = (protocol[key] for key in ("episodes", "episodes_per_round", "seed"))
    directory = ROOT / method
    directory.mkdir(exist_ok=True)
    checkpoint, resume, journal = (directory / name for name in ("final.pt", "resume.pt", "rounds.jsonl"))
    training_file = directory / "training.json"
    if training_file.is_file():
        if sha(checkpoint) != read(training_file)["checkpoint_sha256"]:
            raise ValueError(f"The completed checkpoint changed for {method}")
        return

    study = Study(config, CACHE, directory)
    environment = TrainingTasks(study.train_cases, study.worlds, seed, candidate_fingerprint=True)
    validation = [(name, case, Environment(case, study.worlds.get(case))) for name, case in study.validation]
    model = QMIX(config, seed, protocol["qmix"]) if method == "qmix" else CounterfactualMAPPO(config, seed, mode=method)
    completed = restore_resume(resume, model, environment) if resume.is_file() else None
    totals = {name: completed[name] if completed else 0
              for name in ("counterfactual_branches", "counterfactual_seconds", "wall_seconds")}
    elapsed_before = totals["wall_seconds"]
    if completed:
        with journal.open(encoding="utf-8") as stream:
            kept = [stream.readline() for _ in range(completed["round"])]
        if not kept[-1] or json.loads(kept[-1])["round"] != completed["round"]:
            raise ValueError("Resume checkpoint differs from the training log")
        journal.write_text("".join(kept), encoding="utf-8")

    with journal.open("a" if completed else "w", encoding="utf-8", buffering=1) as log:
        started = perf_counter()

        def monitor(steps, stats):
            episodes = stats["episodes"]
            round_number = episodes // batch
            reward = mean(stats["episode_rewards"])
            row = {"round": round_number, "episodes": episodes, "joint_steps": steps,
                   "mean_training_reward": reward, "training": stats}
            if round_number % protocol["validation_interval_rounds"] == 0:
                row["validation"] = {}
                for name, case, env in validation:
                    metrics = evaluate_policy(case, env, model.act)
                    row["validation"][name] = {"reward": -metrics["objective_cost_observed"],
                                               "all_arrived": metrics["all_arrived"]}
            write_json_line(log, row)
            log.flush()
            totals["wall_seconds"] = elapsed_before + perf_counter() - started
            for name in ("counterfactual_branches", "counterfactual_seconds"):
                totals[name] += stats.get(name, 0)
            if method != "qmix" and round_number % protocol["resume_interval_rounds"] == 0:
                save_resume(resume, model, environment, row, totals)
            print(f"{METHODS[method]}: {episodes}/{budget} episodes, {steps} joint steps, reward={reward:.2f}", flush=True)

        if method == "qmix":
            metadata = model.train(environment, max_episodes=budget, episodes_per_round=batch, on_progress=monitor)
        else:
            metadata = model.train(environment, max_episodes=budget, episodes_per_update=batch,
                                   completed=completed, on_update=lambda _, steps, stats: monitor(steps, stats))
        seconds = elapsed_before + perf_counter() - started

    if metadata["episodes"] != budget or sum(environment.counts.values()) != budget:
        raise ValueError(f"The final episode budget changed for {method}")
    metadata.update(method=method, seed=seed, training_wall_seconds=seconds, round_count=budget // batch,
                    training_task_episodes=environment.counts)
    if method == "qmix":
        atomic_save(checkpoint, {"agent": model.agent.state_dict(), "mixer": model.mixer.state_dict(), "training": metadata})
    else:
        temporary = checkpoint.with_suffix(".tmp")
        model.save(temporary, metadata)
        temporary.replace(checkpoint)
    temporary = training_file.with_suffix(".tmp")
    write_json(temporary, {**metadata, "checkpoint_sha256": sha(checkpoint)})
    temporary.replace(training_file)
    resume.unlink(missing_ok=True)


def evaluate():
    protocol, config = setup()
    study = Study(config, CACHE, ROOT, test_only=True)
    seed = protocol["seed"]
    results = {}
    for method, label in METHODS.items():
        directory = ROOT / method
        checkpoint = directory / "final.pt"
        training = read(directory / "training.json")
        if sha(checkpoint) != training["checkpoint_sha256"] or training["episodes"] != protocol["episodes"]:
            raise ValueError(f"The completed checkpoint differs from the training record for {method}")
        if method == "qmix":
            model = QMIX(config, seed, protocol["qmix"])
            model.agent.load_state_dict(torch.load(checkpoint, weights_only=True, map_location="cpu")["agent"])
        else:
            model = CounterfactualMAPPO(config, seed, mode=method)
            model.load(checkpoint)
        results[method] = study.evaluate(study.test, actor=model)
        print(f"{label}: {len(study.test)} held-out tasks evaluated", flush=True)
    write_json(ROOT / "heldout.json", results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=("prepare", "evaluate", *METHODS))
    task = parser.parse_args().task
    if task == "prepare":
        prepare()
    elif task == "evaluate":
        evaluate()
    else:
        train(task)
