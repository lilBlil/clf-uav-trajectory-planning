"""One-factor CL experiments and PEB checks on frozen main-comparison traces."""

import gzip
import json
from zlib import crc32

import numpy as np

from .config import parameter_variant
from .env import Environment
from .fingerprint import Fingerprint
from .positioning import Positioning
from .records import write_json
from .study import METHODS, Study, geometry_only
from .tasks import TaskWorlds, task_splits


def _trace_rows(path):
    with gzip.open(path / "evaluation_steps.jsonl.gz", "rt", encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def _reference_cost(settings):
    weights = [settings["fingerprint"][name] for name in ("communication_weight", "localization_weight")]
    tradeoff = settings["fingerprint"]["time_service_lambda"]

    def rescore(config, world, directory):
        rows = _trace_rows(directory)
        if not rows:
            return 0.0
        active = np.asarray([row["active_before"] for row in rows])
        rates = np.asarray([row["rate_bps"] for row in rows])
        pebs = np.asarray([row["peb_m"] for row in rows], dtype=float)
        pebs = np.where(np.isnan(pebs), np.inf, pebs)
        scores = Fingerprint(settings, world.radio, world.offline).normalize(rates, pebs)
        return float((active * (1 + tradeoff * (1 - scores @ weights))).mean(axis=-1).sum())

    return rescore


def _sync_residual(config, cache_dir, output, main_run, seeds, values):
    if main_run is None:
        raise ValueError("Synchronization sensitivity requires --main-run with frozen traces")
    main = json.loads((main_run / "summary.json").read_text(encoding="utf-8"))
    suite = json.loads((main_run / "task_suite.json").read_text(encoding="utf-8"))
    expected = json.loads((config.source.parent / config.experiment["task_suite"]).read_text(encoding="utf-8"))
    if main["phase"] != "main" or any(suite[key] != expected[key] for key in ("map_layouts", "test")):
        raise ValueError("Frozen traces must come from the main comparison on the configured test suite")
    study = Study(config, cache_dir, output)
    results = {str(value): {} for value in values}
    directories = {f"seed-{seed}": main_run / "seeds" / f"seed-{seed}" / METHODS[0] for seed in seeds}
    directories[METHODS[1]] = main_run / METHODS[1]
    for label, directory in directories.items():
        for name, case in study.test:
            trace = directory if name == study.figure else directory / "tasks" / name
            rows = _trace_rows(trace)
            points = np.asarray([point for row in rows for point, active in zip(row["position_m"], row["active_before"],
                                                                                strict=True) if active], dtype=float)
            world = study.worlds.get(case)
            gains, los = world.radio.link_gains(points.reshape(-1, 3))
            for value in values:
                settings = parameter_variant(case, {"positioning": {
                    "sync_residual_std_s": value * 1e-9, "sync_max_abs_error_s": 2 * value * 1e-9,
                }})
                solver = Positioning(settings, world.radio)
                peb = solver.pebs(points.reshape(-1, 3), gains, los)
                finite = peb[np.isfinite(peb)]
                result = {"samples": len(peb), "finite_peb_samples": len(finite),
                          "median_finite_peb_m": float(np.median(finite)) if len(finite) else None,
                          "peb_p95_m": float(np.quantile(finite, 0.95)) if len(finite) else None,
                          "peb_service_pass_rate": float((peb <= settings["fingerprint"]["required_peb_m"]).mean())
                          if len(peb) else None}
                results[str(value)].setdefault(label, {})[name] = result
    return results


def _station_variant(config, count):
    if count == len(config.stations):
        return config
    x, y = {9: ([100, 300, 500], [0, 300, 600]), 16: ([0, 200, 400, 600], [0, 200, 400, 600])}[count]
    center = np.asarray(config["scene"]["area_m"][:2]) / 2
    stations = []
    for row in y:
        for column in x:
            direction = center - [column, row]
            azimuth = float(np.degrees(np.arctan2(direction[1], direction[0]))) % 360
            index = len(stations)
            stations.append({"id": index + 1, "physical_cell_id": 6 * index, "azimuth_deg": azimuth,
                             "position_m": [column, row, config["scene"]["bs_height_m"]]})
    guard = config["timing"]["positioning_s"] - count * config["timing"]["prs_per_bs_s"]
    return parameter_variant(config, {"scene": {"bs_count": count, "base_stations": stations},
                                      "timing": {"prs_guard_total_s": guard}})


def _fleet_variant(case, count, world, label, settings):
    tasks = case.tasks
    if count <= len(tasks):
        return parameter_variant(case, {"scene": {"uav_count": count, "tasks": tasks[:count]}})
    if count != len(tasks) + 1:
        raise ValueError("Fleet sensitivity supports adding one UAV to the fixed task")
    random = np.random.default_rng(settings["extra_uav_seed"] + crc32(label.encode("utf-8")))
    points = world.geometry.positions
    start, goal = (np.asarray([task[key] for task in tasks]) for key in ("start_m", "goal_m"))
    minimum = case["motion"]["min_separation_m"] + world.geometry.tolerance
    next_id = max(task["uav_id"] for task in tasks) + 1
    for _ in range(256):
        first, last = points[random.choice(len(points), 2, replace=False)]
        if (np.linalg.norm(first[:2] - last[:2]) < settings["minimum_extra_uav_distance_m"]
                or (np.linalg.norm(start - first, axis=1) < minimum).any()
                or (np.linalg.norm(goal - last, axis=1) < minimum).any()):
            continue
        added = {"uav_id": next_id, "start_m": first.tolist(), "goal_m": last.tolist()}
        variant = parameter_variant(case, {"scene": {"uav_count": count, "tasks": [*tasks, added]}})
        try:
            Environment(variant, world, candidate_fingerprint=False).reset()
        except ValueError as error:
            if "safe geometric route" not in str(error) and "unreachable" not in str(error):
                raise
        else:
            return variant
    raise ValueError(f"No feasible additional UAV task for {label}")


def _fleet_cases(config, count, cache_dir):
    settings = config.experiment["protocol"]["scale"]
    *splits, representative = task_splits(config)
    worlds = TaskWorlds(cache_dir)
    cases = [[(name, _fleet_variant(case, count, worlds.get(case), name, settings))
              for name, case in split] for split in splits]
    return cases[0][0][1], (*cases, representative)


def run_variants(config, cache_dir, output, phase, seeds, max_steps, device, main_run, factor):
    settings = config.experiment["protocol"][phase]
    allowed = ("uav-count", "station-count") if phase == "scale" else (
        "communication-slope", "service-weights", "sync-residual",
    )
    factors = allowed if factor is None else (factor,)
    if any(name not in allowed for name in factors):
        raise ValueError(f"{phase} factor must be one of: {', '.join(allowed)}")
    if "sync-residual" in factors and main_run is None:
        raise ValueError("Supply --main-run for synchronization sensitivity or select a single factor")
    results = {}
    for name in factors:
        if name == "sync-residual":
            results[name] = _sync_residual(config, cache_dir, output, main_run, seeds, settings[name])
            continue
        results[name] = {}
        for index, value in enumerate(settings[name]):
            cases = None
            if name == "communication-slope":
                alpha = config["fingerprint"]["alpha_rate_per_bps"] * value
                variant = parameter_variant(config, {"fingerprint": {"alpha_rate_per_bps": alpha}})
            elif name == "service-weights":
                variant = parameter_variant(config, {"fingerprint": {"communication_weight": value[0],
                                                                      "localization_weight": value[1]}})
            elif name == "station-count":
                variant = _station_variant(geometry_only(config), value)
            else:
                variant, cases = _fleet_cases(geometry_only(config), value, cache_dir)
            directory = output / name / f"setting-{index + 1}"
            directory.mkdir(parents=True)
            study = Study(variant, cache_dir, directory, cases=cases)
            study.snapshot()
            if phase == "scale":
                study.preflight()
            reference = _reference_cost(config) if phase == "sensitivity" else None
            result = study.comparison(seeds, max_steps, device, reference_cost=reference)
            write_json(directory / "summary.json", {"factor": name, "value": value, **result})
            results[name][str(index + 1)] = {"value": value, "directory": str(directory.relative_to(output))}
    return {"phase": phase, "factors": results}
