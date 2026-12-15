"""Replay archived coordination policies on the disjoint test tasks."""

import json
from dataclasses import replace
from pathlib import Path
from statistics import mean

import numpy as np
import torch

from cltraj.config import parameter_variant
from cltraj.evaluation import evaluate_policy
from cltraj.records import write_json
from cltraj.study import Study
from cltraj.tasks import TaskWorlds

from train import BASE, METHODS, ContextualEvaluation, CoordinationEvaluation, RecoveryEvaluation, configuration
from train import AnnealedMAPPO, QMIX


ROOT = Path(__file__).resolve().parent


def shared_start_plans(study, cache):
    restricted_worlds = TaskWorlds(cache)
    plans = {}
    for name, case in study.test:
        env = CoordinationEvaluation(case, study.worlds.get(case))
        guard = env.arrival_guard
        try:
            guard.initial_plan(env.starts)
        except ValueError:
            reference = replace(case, experiment={**case.experiment, "continuous_service": True})
            reference = parameter_variant(reference, {"fingerprint": {"required_rate_bps": 1e6}})
            restricted = CoordinationEvaluation(reference, restricted_worlds.get(reference))
            positions = [restricted.starts]
            for move in restricted.arrival_guard.initial_plan(restricted.starts).actions:
                positions.append(restricted.geometry.adjacent[positions[-1], move])
            plan = guard.certify_route(np.stack(positions), env.starts, guard.horizon)
            if plan is None:
                raise ValueError(f"Shared start plan is infeasible for {name}")
            plans[name] = plan
    return plans


def evaluate():
    source, protocol, config = configuration(True)
    study = Study(config, source["CACHE"], ROOT, test_only=True)
    initial_plans = shared_start_plans(study, source["CACHE"])
    results = {}
    for method in METHODS:
        checkpoint = ROOT / method / "final.pt"
        settings = json.loads((checkpoint.parent / "summary.json").read_text(encoding="utf-8"))
        if not settings["contextual_critic"]:
            raise ValueError("This archive contains a non-contextual checkpoint")
        seed = settings["seed"]
        if method == "qmix":
            model = QMIX(config, seed, protocol["qmix"])
            BASE["use_candidate_scorer"](model, config, seed)
            state = torch.load(checkpoint, weights_only=True, map_location="cpu")
            model.agent.load_state_dict(state["agent"])
        else:
            model = AnnealedMAPPO(config, seed, mode=method)
            BASE["use_candidate_scorer"](model, config, seed)
            model.load(checkpoint)
        environment = RecoveryEvaluation if settings["coordinated_service_recovery"] else ContextualEvaluation
        rows = {}
        for name, case in study.test:
            env = environment(case, study.worlds.get(case))
            if name in initial_plans:
                env.arrival_guard.initial_plan = lambda _, fallback=initial_plans[name]: fallback
            row = evaluate_policy(case, env, model.act)
            rows[name] = {"reward": -row["objective_cost_observed"], "joint_pass": row["joint_service_pass_rate"],
                          "cycles": row["joint_steps"], "all_arrived": row["all_arrived"]}
        result = {"mean_reward": mean(row["reward"] for row in rows.values()),
                  "mean_joint_pass": mean(row["joint_pass"] for row in rows.values()),
                  "mean_cycles": mean(row["cycles"] for row in rows.values()),
                  "all_arrived_tasks": sum(row["all_arrived"] for row in rows.values()), "tasks": rows}
        results[method] = result
        print(f"{method} {result['mean_reward']:.2f} {result['all_arrived_tasks']}/{len(rows)}", flush=True)
    write_json(ROOT / "heldout.json", {"shared_certified_fallbacks": sorted(initial_plans), "methods": results})


if __name__ == "__main__":
    evaluate()
