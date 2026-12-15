"""Evaluate the four archived policies on the pre-existing held-out split."""

from dataclasses import replace
import json
from pathlib import Path
from statistics import mean

import torch
import numpy as np

from cltraj.evaluation import evaluate_policy
from cltraj.policies.counterfactual_mappo import CounterfactualMAPPO
from cltraj.policies.qmix import QMIX
from cltraj.records import write_json
from cltraj.study import Study
from cltraj.tasks import TaskWorlds

from train import EvaluationEnvironment, experiment, use_candidate_scorer


ROOT = Path(__file__).resolve().parent


def initial_fallbacks(study, cache):
    """Certify a common start plan where unrestricted greedy navigation deadlocks."""
    reference_worlds = TaskWorlds(cache)
    fallbacks = {}
    for name, config in study.test:
        env = EvaluationEnvironment(config, study.worlds.get(config))
        guard = env.arrival_guard
        try:
            guard.initial_plan(env.starts)
        except ValueError:
            reference = replace(config, experiment={**config.experiment, "continuous_service": True})
            restricted = EvaluationEnvironment(reference, reference_worlds.get(reference))
            positions = [restricted.starts]
            for actions in restricted.arrival_guard.initial_plan(restricted.starts).actions:
                positions.append(restricted.geometry.adjacent[positions[-1], actions])
            route = guard.certify_route(np.stack(positions), env.starts, guard.horizon)
            if route is None:
                raise ValueError(f"No certifiable reference continuation for {name}")
            fallbacks[name] = route
    return fallbacks


def replay(study, policy, fallbacks):
    results = {}
    for name, config in study.test:
        env = EvaluationEnvironment(config, study.worlds.get(config))
        if name in fallbacks:
            env.arrival_guard.initial_plan = lambda _, route=fallbacks[name]: route
        result = evaluate_policy(config, env, policy)
        results[name] = {
            "reward": -result["objective_cost_observed"],
            "cycles": result["joint_steps"],
            "rate_mbps": result["mean_rate_mbps"],
            "finite_peb_m": result["mean_finite_peb_m"],
            "joint_service_pass_rate": result["joint_service_pass_rate"],
            "all_arrived": result["all_arrived"],
        }
    return results


def main():
    source, protocol, config = experiment("service")
    seed = protocol["seed"]
    study = Study(config, source["CACHE"], ROOT, test_only=True)
    fallbacks = initial_fallbacks(study, source["CACHE"])
    print(f"{len(fallbacks)} held-out tasks used the shared certified initial-route fallback", flush=True)
    methods = {}
    for method in ("counterfactual", "mappo", "qmix", "ippo"):
        summary = json.loads((ROOT / method / "summary.json").read_text(encoding="utf-8"))
        if summary["seed"] != seed or summary["episodes"] != 640:
            raise ValueError(f"Unexpected training budget for {method}")
        model = (QMIX(config, seed, protocol["qmix"]) if method == "qmix"
                 else CounterfactualMAPPO(config, seed, mode=method))
        use_candidate_scorer(model, config, seed)
        checkpoint = ROOT / method / "final.pt"
        if method == "qmix":
            model.agent.load_state_dict(torch.load(checkpoint, weights_only=True, map_location="cpu")["agent"])
        else:
            model.load(checkpoint)
        results = replay(study, model.act, fallbacks)
        methods[method] = {
            "tasks": results,
            "mean_reward": mean(row["reward"] for row in results.values()),
            "mean_cycles": mean(row["cycles"] for row in results.values()),
            "mean_joint_service_pass_rate": mean(row["joint_service_pass_rate"] for row in results.values()),
            "all_arrived_tasks": sum(row["all_arrived"] for row in results.values()),
        }
        print(f"{method}: {len(results)} tasks, mean return {methods[method]['mean_reward']:.2f}", flush=True)
    write_json(ROOT / "heldout.json", {"shared_initial_route_fallback_tasks": sorted(fallbacks), "methods": methods})


if __name__ == "__main__":
    main()
