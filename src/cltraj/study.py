"""Run the configuration-driven CL comparison, map ablation and validation."""

from dataclasses import replace
import json
from time import perf_counter

import numpy as np

from .env import Environment
from .evaluation import evaluate_policy, validate_fingerprint
from .policies.geodesic import act as geodesic
from .policies.murm_astar import MURMAStar
from .records import record_policy_rollout, write_json, write_json_line
from .tasks import TaskWorlds, TrainingTasks, task_splits


METHODS = ("counterfactual_mappo", "murm_astar")
METRICS = (
    "all_arrived", "task_completion_rate", "mission_time_s", "mean_uav_path_length_m", "completed_cost",
    "completed_reference_cost",
    "mean_rate_mbps", "rate_p05_mbps", "min_rate_mbps", "rate_saturation_fraction", "rate_service_pass_rate",
    "joint_service_pass_rate",
    "mean_finite_peb_m", "median_finite_peb_m", "peb_p95_m", "finite_peb_samples", "peb_service_pass_rate",
    "localization_unavailable_rate", "worst_uav_rate_outage_s", "worst_uav_peb_outage_s",
    "longest_rate_outage_s", "longest_peb_outage_s", "min_separation_m", "safety_intervention_rate",
    "navigation_fallback_rate", "p95_decision_seconds", "decision_budget_exceeded_rate",
)


def experiment_protocol(config):
    protocol = config.experiment.get("protocol", {})
    if tuple(protocol.get("comparison", ())) != METHODS:
        raise ValueError("The CL experiment configuration must specify counterfactual MAPPO and MURM-A*")
    if not config.arrival_guard or not config.experiment.get("task_suite"):
        raise ValueError("The CL experiment requires arrival protection and a task suite")
    arrival = protocol["arrival"]
    if (arrival["candidate_mask"] != "geometry_and_service_feasibility"
            or arrival["candidate_navigation_feature"] != "remaining_navigation_distance"
            or arrival["acceptance_rule"] != "retain_safe_completion_within_remaining_horizon"):
        raise ValueError("Unsupported arrival protocol for the CL experiment")
    branch = protocol["counterfactual"]
    if (branch["alternative_rule"] != "enumerate_all_admissible_actions_per_active_uav"
            or branch["freeze_other_actions"] != "sampled_candidates" or branch["reuse_real_transition"] is not True):
        raise ValueError("Unsupported counterfactual-action protocol")
    search = protocol["prioritized_search"]
    if (search["priority"] != "ascending_uav_id" or search["edge_cost"] != "shared_communication_localization_cost"
            or type(search["per_uav_expansion_cap"]) is not int or search["per_uav_expansion_cap"] <= 0):
        raise ValueError("Unsupported MURM-A* search protocol")
    if (refinement := protocol.get("trajectory_refinement")) is not None:
        if (type(refinement["sweeps"]) is not int or refinement["sweeps"] < 1
                or not refinement["trigger_ratios"] or not all(0 < value <= 1 for value in refinement["trigger_ratios"])
                or not 0 < refinement["min_mean_rate_ratio"] <= 1
                or not refinement["max_uav_distance_ratio"] >= 1 or not refinement["max_team_cost_ratio"] >= 1):
            raise ValueError("Invalid trajectory refinement limits")
    return protocol


def geometry_only(config, **options):
    return replace(config, experiment={**config.experiment, "continuous_service": False, **options})


def _mean(values):
    valid = [value for value in values if value is not None]
    return float(np.mean(valid)) if valid else None


def _metric(row, field):
    if field == "completed_cost":
        return row["objective_cost_observed"] if row["all_arrived"] else None
    if field == "completed_reference_cost":
        return row.get("reference_model_cost_observed") if row["all_arrived"] else None
    return row.get(field)


def _map_groups(cases):
    groups = {}
    for name, case in cases:
        groups.setdefault(case["scene"].get("layout_id", "baseline"), []).append(name)
    return groups


def summarize(results, cases):
    by_map = {}
    for layout, names in _map_groups(cases).items():
        rows = [results[name] for name in names]
        by_map[layout] = {field: _mean([_metric(row, field) for row in rows]) for field in METRICS}
        by_map[layout].update(tasks=len(rows), failed_tasks=sum(not row["all_arrived"] for row in rows),
                              worst_min_separation_m=min((row["min_separation_m"] for row in rows
                                                          if row["min_separation_m"] is not None), default=None))
    return {"by_map": by_map,
            "equal_map_mean": {field: _mean([row[field] for row in by_map.values()]) for field in METRICS}}


def paired_intervals(pairs, cases, settings):
    groups = _map_groups(cases)
    random = np.random.default_rng(settings["seed"])
    alpha = (1 - settings["confidence_level"]) / 2
    result = {}
    for field in METRICS:
        seed_differences = []
        for first, second in pairs:
            city_differences = []
            for names in groups.values():
                values = [(_metric(first[name], field), _metric(second[name], field)) for name in names]
                city_differences.append(_mean([float(left) - float(right) for left, right in values
                                               if left is not None and right is not None]))
            delta = _mean(city_differences)
            if delta is not None:
                seed_differences.append(delta)
        interval = None
        if len(seed_differences) > 1:
            draws = random.choice(seed_differences, (settings["bootstrap_replicates"], len(seed_differences)))
            interval = np.quantile(draws.mean(axis=1), [alpha, 1 - alpha]).tolist()
        result[field] = {"first_minus_second": _mean(seed_differences), "interval": interval,
                         "paired_seeds": len(seed_differences)}
    return result


class Study:
    def __init__(self, config, cache_dir, output, *, cases=None, test_only=False):
        self.config, self.output = config, output
        self.protocol = experiment_protocol(config)
        self.worlds = TaskWorlds(cache_dir)
        splits = task_splits(config, test_only=test_only) if cases is None else cases
        self.train_cases, self.validation, self.test, self.figure = splits
        self.splits = {"train": self.train_cases, "validation": self.validation, "test": self.test}

    def snapshot(self):
        representative = dict(self.test)[self.figure]
        write_json(self.output / "representative_config.json", representative.snapshot())
        path = self.config.source.parent / self.config.experiment["task_suite"]
        suite = json.loads(path.read_text(encoding="utf-8"))
        for split, cases in self.splits.items():
            if not cases:
                continue
            entries = {row["id"]: row for row in suite[split]}
            suite[split] = [{**entries[name], "uavs": config.tasks} for name, config in cases]
        write_json(self.output / "task_suite.json", suite)

    def verify_splits(self):
        signatures = {}
        for split, cases in self.splits.items():
            for _, config in cases:
                identifier = self.worlds.get(config).offline.map_id
                if signatures.setdefault(identifier, split) != split:
                    raise ValueError("The same physical map appears in two data splits")

    def evaluate(self, cases, actor=None, directory=None, *, candidate_fingerprint=True,
                 search=False, reference_cost=None, refinement_sweeps=0, peb_trigger=None):
        if refinement_sweeps and (actor is None or search):
            raise ValueError("Trajectory refinement requires a counterfactual MAPPO policy")
        results = {}
        for task_name, config in cases:
            world = self.worlds.get(config)
            environment = Environment(config, world, candidate_fingerprint=candidate_fingerprint)
            planner = None
            policy = geodesic if actor is None else actor.act
            if search:
                planner = MURMAStar(environment, self.protocol["prioritized_search"]["per_uav_expansion_cap"],
                                    peb_trigger=peb_trigger)
                policy = planner
            elif actor is not None:
                joint_sweeps = config.joint_refinement_sweeps if candidate_fingerprint and not refinement_sweeps else 0
                if sweeps := refinement_sweeps or joint_sweeps:
                    from .policies.trajectory_refinement import TrajectoryRefinement

                    peb_tail = self.protocol.get("trajectory_refinement") if config.continuous_service and not joint_sweeps else None
                    planner = TrajectoryRefinement(environment, actor.act, sweeps, peb_tail=peb_tail,
                                                   joint_quality=bool(joint_sweeps))
                    policy = planner
            prepare = None if planner is None else planner.prepare
            if directory is None:
                metrics = evaluate_policy(config, environment, policy, prepare=prepare)
            else:
                destination = directory if task_name == self.figure else directory / "tasks" / task_name
                destination.mkdir(parents=True, exist_ok=True)
                metrics = record_policy_rollout(config, environment, policy, destination, prepare=prepare)
            if planner is not None:
                metrics.update(planner.statistics)
            if reference_cost is not None:
                metrics["reference_model_cost_observed"] = reference_cost(config, world, destination)
            results[task_name] = metrics
        return results

    def train(self, seed, directory, max_steps, device, *, candidate_fingerprint=True, reference_cost=None,
              refinement_sweeps=0):
        from .policies.counterfactual_mappo import CounterfactualMAPPO

        directory.mkdir(parents=True, exist_ok=True)
        environment = TrainingTasks(self.train_cases, self.worlds, seed, candidate_fingerprint=candidate_fingerprint)
        actor = CounterfactualMAPPO(self.config, seed, device)
        validation_interval = self.config["reproducibility"]["evaluation_interval_updates"]
        validation_seconds = 0.0
        with (directory / "updates.jsonl").open("w", encoding="utf-8", buffering=1) as log:
            def on_update(update, steps, stats):
                nonlocal validation_seconds
                record = {"update": update, "joint_steps": steps, **stats}
                if validation_interval and update % validation_interval == 0:
                    started = perf_counter()
                    scores = self.evaluate(self.validation, actor, candidate_fingerprint=candidate_fingerprint,
                                           refinement_sweeps=refinement_sweeps)
                    record["validation"] = summarize(scores, self.validation)
                    validation_seconds += perf_counter() - started
                write_json_line(log, record)

            started = perf_counter()
            counts = actor.train(environment, max_steps=max_steps, on_update=on_update)
            elapsed = perf_counter() - started
        metadata = {"method": METHODS[0], "candidate_fingerprint": candidate_fingerprint, "seed": seed, **counts,
                    "service_lookahead": self.config.service_lookahead and candidate_fingerprint,
                    "joint_refinement_sweeps": self.config.joint_refinement_sweeps if candidate_fingerprint else 0,
                    "training_wall_seconds": elapsed, "validation_seconds": validation_seconds,
                    "training_seconds": elapsed - validation_seconds, "training_task_episodes": environment.counts}
        actor.save(directory / "final.pt", metadata)
        results = self.evaluate(self.test, actor, directory, candidate_fingerprint=candidate_fingerprint,
                                reference_cost=reference_cost, refinement_sweeps=refinement_sweeps)
        write_json(directory / "summary.json", {"training": metadata, "test_results": results,
                                                 "test_statistics": summarize(results, self.test)})
        return metadata, results

    def preflight(self):
        self.verify_splits()
        results = {name: self.evaluate(cases, candidate_fingerprint=False) for name, cases in self.splits.items()}
        for split, rows in results.items():
            for task_name, row in rows.items():
                if not row["all_arrived"]:
                    raise ValueError(f"{split}/{task_name} has no successful common geometric route")
                if self.config.continuous_service and not (row["rate_service_pass_rate"] == row["peb_service_pass_rate"] == 1):
                    raise ValueError(f"{split}/{task_name} fails the continuous-service benchmark")
        return results

    def quality(self):
        settings = self.protocol["map_validation"]
        if (self.config.continuous_service or settings["continuous_service"] is not False
                or settings["static_load_reference"] != "fixed_reference_associations_except_querying_uav"):
            raise ValueError("Fingerprint quality requires the full geometric graph and a fixed reference load")
        results = {}
        for layout, task_ids in _map_groups(self.test).items():
            config = dict(self.test)[task_ids[0]]
            results[layout] = validate_fingerprint(config, self.worlds.get(config),
                                                    samples=settings["samples_per_group_per_map"], seed=settings["seed"])
        return results

    def comparison(self, seeds, max_steps, device, checkpoints=None, reference_cost=None):
        self.verify_splits()
        refinement = self.protocol.get("trajectory_refinement", {}) if self.config.continuous_service else {}
        refinement_sweeps = refinement.get("sweeps", 0)
        baseline_dir = self.output / METHODS[1]
        baseline = self.evaluate(self.test, directory=baseline_dir, candidate_fingerprint=False, search=True,
                                 reference_cost=reference_cost)
        write_json(baseline_dir / "summary.json", {"test_results": baseline, "test_statistics": summarize(baseline, self.test)})
        pairs, runs = [], {}
        for seed in seeds:
            directory = self.output / "seeds" / f"seed-{seed}" / METHODS[0]
            if checkpoints is None:
                metadata, results = self.train(seed, directory, max_steps, device, reference_cost=reference_cost,
                                               refinement_sweeps=refinement_sweeps)
            else:
                from .policies.counterfactual_mappo import CounterfactualMAPPO

                source = checkpoints[seed]
                actor = CounterfactualMAPPO(self.config, seed, device)
                metadata = {**actor.load(source), "checkpoint": str(source)}
                if metadata.get("method") != METHODS[0] or metadata.get("candidate_fingerprint") is not True:
                    raise ValueError("Pressure tests require a full-fingerprint counterfactual MAPPO checkpoint")
                results = self.evaluate(self.test, actor, directory)
                write_json(directory / "summary.json", {"checkpoint": str(source), "test_results": results})
            runs[str(seed)] = {"training": metadata, "test_statistics": summarize(results, self.test), "test_results": results}
            pairs.append((results, baseline))
        seed = seeds[0]
        return {"seed": seed, "representative_task": self.figure, "evaluation_split": "test",
                "methods": {METHODS[0]: pairs[0][0][self.figure], METHODS[1]: baseline[self.figure]},
                "method_trace_dirs": {METHODS[0]: f"seeds/seed-{seed}/{METHODS[0]}", METHODS[1]: METHODS[1]},
                "seeds": runs, "murm_astar": {"test_results": baseline, "test_statistics": summarize(baseline, self.test)},
                "paired_differences": paired_intervals(pairs, self.test, self.protocol["statistics"])}

    def crossing_comparison(self, seed, checkpoint, device):
        from .policies.counterfactual_mappo import CounterfactualMAPPO

        if len(self.test) != 1 or not self.config.continuous_service:
            raise ValueError("The crossing comparison requires one task on the continuous-service graph")
        actor = CounterfactualMAPPO(self.config, seed, device)
        training = actor.load(checkpoint)
        if training.get("seed") != seed or training.get("candidate_fingerprint") is False:
            raise ValueError("The checkpoint must match the requested seed and use complete fingerprints")
        refinement = self.protocol["trajectory_refinement"]
        paths = {key: key for key in (*METHODS, "geodesic")}
        rows = {
            "geodesic": self.evaluate(self.test, directory=self.output / "geodesic", candidate_fingerprint=False),
            METHODS[0]: self.evaluate(self.test, actor, self.output / METHODS[0],
                                      refinement_sweeps=refinement["sweeps"]),
            METHODS[1]: self.evaluate(self.test, directory=self.output / METHODS[1],
                                      candidate_fingerprint=False, search=True),
        }
        results = {key: data[self.figure] for key, data in rows.items()}
        reference = results[METHODS[1]]
        trials = []
        if reference["all_arrived"] and reference["initial_search_success"] and reference["peb_p95_m"] is not None:
            for ratio in refinement["trigger_ratios"]:
                trigger = reference["peb_p95_m"] * ratio
                directory = f"murm-tail-{ratio:g}"
                trial = self.evaluate(self.test, directory=self.output / directory, candidate_fingerprint=False,
                                      search=True, peb_trigger=trigger)[self.figure]
                accepted = bool(
                    trial["all_arrived"] and trial["initial_search_success"]
                    and trial["joint_steps"] <= reference["joint_steps"]
                    and trial["mean_rate_mbps"] >= refinement["min_mean_rate_ratio"] * reference["mean_rate_mbps"]
                    and np.all(np.asarray(trial["uav_path_length_m"]) <=
                               np.asarray(reference["uav_path_length_m"]) * refinement["max_uav_distance_ratio"])
                    and trial["objective_cost_observed"] <= refinement["max_team_cost_ratio"] * reference["objective_cost_observed"]
                )
                trials.append({"ratio": ratio, "trigger_peb_m": trigger, "accepted": accepted,
                               "trace_dir": directory, "metrics": trial})
                if (accepted and trial["peb_p95_m"] is not None
                        and trial["peb_p95_m"] < results[METHODS[1]]["peb_p95_m"]):
                    paths[METHODS[1]], results[METHODS[1]] = directory, trial
        return {"representative_task": self.figure, "seed": seed, "checkpoint": str(checkpoint),
                "training_this_run": False,
                "checkpoint_training": training, "methods": results, "method_trace_dirs": paths,
                "murm_standard": reference, "murm_tail_trials": trials,
                "murm_tail_selected": paths[METHODS[1]] != METHODS[1]}

    def map_ablation(self, seeds, max_steps, device):
        settings = self.protocol["map_ablation"]
        if (self.config.continuous_service or settings["continuous_service"] is not False
                or settings["candidate_mask"] != "geometry_feasibility" or settings["algorithm"] != METHODS[0]):
            raise ValueError("The map ablation uses counterfactual MAPPO on a purely geometric graph")
        if type(self.config.service_lookahead) is not bool:
            raise ValueError("service_lookahead must be a boolean")
        sweeps = self.config.joint_refinement_sweeps
        ceiling = self.config["radio"].get("max_data_spectral_efficiency_bps_hz", np.inf)
        if type(sweeps) is not int or sweeps < 0 or (sweeps and (not self.config.service_lookahead or not np.isfinite(ceiling))):
            raise ValueError("Joint refinement requires service lookahead, a finite rate ceiling, and a valid sweep count")
        self.verify_splits()
        groups = settings["groups"]
        if len(groups) != 2 or [group["candidate_fingerprint"] for group in groups] != [True, False]:
            raise ValueError("The map ablation requires complete and removed candidate fingerprints")
        pairs, runs = [], {}
        for seed in seeds:
            results = []
            for group in groups:
                name = group["name"]
                directory = self.output / "seeds" / f"seed-{seed}" / name
                _, rows = self.train(seed, directory, max_steps, device,
                                     candidate_fingerprint=group["candidate_fingerprint"])
                results.append(rows)
            pairs.append(results)
            runs[str(seed)] = {group["name"]: summarize(rows, self.test)
                               for group, rows in zip(groups, results, strict=True)}
        return {"continuous_service": False, "seeds": runs,
                "service_lookahead": self.config.service_lookahead,
                "joint_refinement_sweeps": sweeps,
                "comparison_order": [group["name"] for group in groups],
                "paired_differences": paired_intervals(pairs, self.test, self.protocol["statistics"])}


def run_experiment(config, cache_dir, output, phase, *, seeds, max_steps=None, device="cpu",
                   main_run=None, factor=None, checkpoint=None):
    protocol = experiment_protocol(config)
    if phase == "city-crossing":
        if checkpoint is None:
            raise ValueError("The crossing comparison requires a frozen policy checkpoint")
        config = replace(config, experiment={**config.experiment, "task_suite": protocol["representative_task_suite"]})
        study = Study(config, cache_dir, output, test_only=True)
        study.snapshot()
        return {"phase": phase, **study.crossing_comparison(seeds[0], checkpoint, device),
                "world_build_seconds": study.worlds.build_seconds}
    if phase == "preflight":
        pressure = geometry_only(config, task_suite=protocol["pressure_test"]["task_suite"])
        main_study = Study(config, cache_dir, output)
        geometry_study = Study(geometry_only(config), cache_dir, output)
        pressure_study = Study(pressure, cache_dir, output, test_only=True)
        result = {"main": main_study.preflight(), "map_ablation": geometry_study.preflight(),
                  "pressure": pressure_study.evaluate(pressure_study.test, candidate_fingerprint=False)}
        if any(not row["all_arrived"] for row in result["pressure"].values()):
            raise ValueError("A pressure-test task fails the common geometric preflight")
        return result
    if phase in ("sensitivity", "scale"):
        from .sensitivity import run_variants

        return run_variants(config, cache_dir, output, phase, seeds, max_steps, device, main_run, factor)
    if phase == "map-ablation":
        ablation = protocol["map_ablation"]
        config = geometry_only(config, service_lookahead=ablation.get("service_lookahead", False),
                               joint_refinement_sweeps=ablation.get("joint_refinement_sweeps", 0))
    elif phase != "main":
        config = geometry_only(config)
    if phase == "pressure":
        settings = protocol["pressure_test"]
        if settings["split"] != "test" or settings["continuous_service"] is not False or settings["reuse_main_policy_weights"] is not True:
            raise ValueError("Pressure tests run frozen main policies on geometric test tasks")
        if main_run is None:
            raise ValueError("Pressure tests require --main-run with the frozen main-comparison checkpoints")
        checkpoints = {seed: main_run / "seeds" / f"seed-{seed}" / METHODS[0] / "final.pt" for seed in seeds}
        if missing := [str(path) for path in checkpoints.values() if not path.is_file()]:
            raise ValueError(f"Missing main-comparison checkpoint: {missing[0]}")
        config = geometry_only(config, task_suite=settings["task_suite"])
    study = Study(config, cache_dir, output, test_only=phase in ("pressure", "fingerprint-resolution"))
    study.snapshot()
    if phase == "fingerprint-quality":
        result = {"maps": study.quality()}
    elif phase == "fingerprint-resolution":
        from .map_resolution import validate_resolutions

        cases = dict(study.test)
        cities = {layout: cases[names[0]] for layout, names in _map_groups(study.test).items()}
        return {"phase": phase, **validate_resolutions(cities, protocol["map_validation"], output)}
    elif phase == "map-ablation":
        result = study.map_ablation(seeds, max_steps, device)
    elif phase == "pressure":
        result = study.comparison(seeds, None, device, checkpoints)
    else:
        if phase != "main" or not config.continuous_service:
            raise ValueError("The CL main comparison requires the continuous-service graph")
        result = study.comparison(seeds, max_steps, device)
    return {"phase": phase, **result, "world_build_seconds": study.worlds.build_seconds}
