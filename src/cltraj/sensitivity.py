"""One-factor CL experiments and PEB checks on frozen main-comparison traces."""

import gzip
from hashlib import file_digest
import json
from zlib import crc32

import numpy as np

from .config import Config, parameter_variant
from .env import Environment
from .fingerprint import Fingerprint
from .geometry import Geometry
from .positioning import Positioning
from .radio import Radio
from .records import write_json, write_json_line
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


def _sync_solver(config, radio, rms_ns):
    rms_s = rms_ns * 1e-9
    variant = parameter_variant(config, {"positioning": {
        "sync_residual_std_s": rms_s, "sync_max_abs_error_s": 2 * rms_s,
    }})
    return Positioning(variant, radio)


def _sync_metrics(peb, threshold):
    finite = peb[np.isfinite(peb)]
    return {"samples": len(peb), "finite_peb_samples": len(finite),
            "median_finite_peb_m": float(np.median(finite)) if finite.size else None,
            "peb_p95_m": float(np.quantile(finite, 0.95)) if finite.size else None,
            "peb_service_pass_rate": float((peb <= threshold).mean()) if peb.size else None}


def _archive_sync_residual(main_run, main, output, seeds, values):
    if tuple(seeds) != (main["seed"],):
        raise ValueError(f"Use --seed {main['seed']} for this single-seed archive")
    effective = main_run / "effective_config.json"
    saved = json.loads(effective.read_text(encoding="utf-8"))
    config = Config(saved["parameters"], saved["experiment"], effective)
    _, _, cases, representative = task_splits(config, test_only=True)
    nominal = round(config["positioning"]["sync_residual_std_s"] * 1e9, 6)
    if nominal not in values or main["representative_task"] != representative:
        raise ValueError("The scan must include the nominal setting and use the archived task suite")
    if set(main["method_trace_dirs"]) != {*METHODS, "geodesic"}:
        raise ValueError("The cross-layout archive must contain the three comparison methods")
    manifest = main_run.parent / "sha256.json"
    stage_prefix = main_run.name + "/"
    digests = json.loads(manifest.read_text(encoding="utf-8"))
    for name in ("effective_config.json", "summary.json", "task_suite.json"):
        with (main_run / name).open("rb") as stream:
            if file_digest(stream, "sha256").hexdigest() != digests[stage_prefix + name]:
                raise ValueError(f"Invalid archived checksum for {name}")

    results = {str(value): {method: {} for method in (*METHODS, "geodesic")} for value in values}
    layouts, geometry = {}, {}
    nominal_gap = 0.0
    thresholds = config["fingerprint"]
    cycle = config["timing"]["cycle_s"]
    with gzip.open(output / "peb_samples.jsonl.gz", "wt", encoding="utf-8") as stream:
        for name, case in cases:
            layout = case["scene"]["layout_id"]
            layouts[name] = layout
            if layout not in geometry:
                radio = Radio(case, Geometry(case, build_adjacency=False))
                geometry[layout] = radio, {value: _sync_solver(case, radio, value) for value in values}
            radio, solvers = geometry[layout]
            for method, trace_location in main["method_trace_dirs"].items():
                directory = main_run / trace_location
                if name != representative:
                    directory = directory / "tasks" / name
                relative = (directory / "evaluation_steps.jsonl.gz").relative_to(main_run).as_posix()
                with (main_run / relative).open("rb") as trace:
                    if file_digest(trace, "sha256").hexdigest() != digests[stage_prefix + relative]:
                        raise ValueError(f"Invalid archived checksum for {relative}")
                rows = _trace_rows(directory)
                active = np.asarray([row["active_before"] for row in rows], dtype=bool)
                positions = np.asarray([row["position_m"] for row in rows], dtype=float)[active]
                rates = np.asarray([row["rate_bps"] for row in rows], dtype=float)[active]
                original = np.asarray([row["peb_m"] for row in rows], dtype=float)[active]
                points, inverse = np.unique(positions, axis=0, return_inverse=True)
                gains, los = radio.link_gains(points)
                histories = {}
                for value, solver in solvers.items():
                    peb = solver.pebs(points, gains, los)[inverse]
                    finite = np.isfinite(peb)
                    if value == nominal:
                        np.testing.assert_array_equal(finite, np.isfinite(original))
                        np.testing.assert_allclose(peb[finite], original[finite], atol=1e-9, rtol=1e-10)
                        if finite.any():
                            nominal_gap = max(nominal_gap, float(np.abs(peb[finite] - original[finite]).max()))
                    timeline = np.full(active.shape, np.nan)
                    timeline[active] = peb
                    streak = np.zeros(active.shape[1], dtype=int)
                    longest = np.zeros_like(streak)
                    for failed in active & ~(timeline <= thresholds["required_peb_m"]):
                        streak = np.where(failed, streak + 1, 0)
                        longest = np.maximum(longest, streak)
                    results[str(value)][method][name] = {
                        **_sync_metrics(peb, thresholds["required_peb_m"]),
                        "joint_service_pass_rate": float(((rates >= thresholds["required_rate_bps"])
                                                          & (peb <= thresholds["required_peb_m"])).mean()),
                        "longest_peb_outage_s": float(longest.max() * cycle),
                        "uav_longest_peb_outage_s": (longest * cycle).tolist(),
                    }
                    histories[str(value)] = np.where(np.isfinite(timeline), timeline, None).tolist()
                write_json_line(stream, {"layout": layout, "task": name, "method": method, "source_trace": relative,
                                         "steps": [row["step"] for row in rows], "active_before": active.tolist(),
                                         "peb_m_by_rms_ns": histories})
    return {"source": main_run.as_posix(), "seed": main["seed"], "layouts": layouts,
            "cycle_s": cycle, "positioning_threshold_m": thresholds["required_peb_m"],
            "rms_ns": values, "nominal_rms_ns": nominal, "nominal_max_abs_difference_m": nominal_gap,
            "mode": "fixed_executed_positions", "by_rms_ns": results}


def _sync_residual(config, cache_dir, output, main_run, seeds, values):
    if main_run is None:
        raise ValueError("Synchronization sensitivity requires --main-run with frozen traces")
    main = json.loads((main_run / "summary.json").read_text(encoding="utf-8"))
    if main["phase"] == "main-frozen-pilot":
        return _archive_sync_residual(main_run, main, output, seeds, values)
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
                peb = _sync_solver(case, world.radio, value).pebs(points.reshape(-1, 3), gains, los)
                results[str(value)].setdefault(label, {})[name] = _sync_metrics(peb, case["fingerprint"]["required_peb_m"])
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
