"""Verify or replay the archived paired fingerprint ablation."""

import argparse
import gzip
from hashlib import file_digest
import json
from pathlib import Path

import numpy as np

from .config import Config, parameter_variant
from .records import write_json
from .tasks import task_splits


MASKED = "without_candidate_fingerprint"
FULL = "full_fingerprint"
GROUPS = (MASKED, FULL)
FIELDS = (
    "mean_rate_mbps", "mean_finite_peb_m", "joint_service_pass_rate", "localization_unavailable_rate",
    "longest_peb_outage_s", "mission_time_s", "mean_uav_path_length_m",
)


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


class AblationArchive:
    def __init__(self, directory):
        self.directory = Path(directory)
        path = self.directory / "effective_config.json"
        saved = _read(path)
        self.config = Config(saved["parameters"], saved["experiment"], path)
        self.protocol = _read(self.directory / "protocol.json")
        self.seeds = tuple(self.protocol["seeds"])
        self.holdout = tuple(self.protocol["original_holdout_tasks"])
        self.crossing = tuple(self.protocol["crossing_tasks"])
        self.tasks = dict(task_splits(self.config, test_only=True)[2])
        if (set(self.holdout) & set(self.crossing) or set(self.tasks) != set(self.holdout + self.crossing)
                or tuple(self.protocol["groups"]) != GROUPS
                or self.protocol["primary_trajectory_task"] not in self.crossing):
            raise ValueError("Archived tasks or groups do not match the declared protocol")

    def verify_hashes(self):
        manifest = _read(self.directory / "sha256.json")
        for name, expected in manifest.items():
            with (self.directory / name).open("rb") as stream:
                if file_digest(stream, "sha256").hexdigest() != expected:
                    raise ValueError(f"Archived file failed verification: {name}")

    def case(self, task):
        config = self.tasks[task]
        if task in self.crossing:
            return parameter_variant(config, {"training": {"episode_step_cap": self.protocol["crossing_deadline_cycles"]}})
        return config

    def read_pair(self, seed, task):
        paths = self.directory / "rollouts" / f"seed-{seed}" / task
        record = _read(paths / "summary.json")
        if record["seed"] != seed or record["task"] != task or set(record["groups"]) != set(GROUPS):
            raise ValueError(f"Mismatched ablation pair: seed {seed}, {task}")
        traces = {}
        config = self.case(task)
        for group in GROUPS:
            with gzip.open(paths / group / "evaluation_steps.jsonl.gz", "rt", encoding="utf-8") as stream:
                traces[group] = [json.loads(line) for line in stream]
            _verify_trace(config, record["groups"][group], traces[group])
        return record["groups"], traces


def _trace_metrics(config, rows):
    active = np.array([row["active_before"] for row in rows], dtype=bool)
    if not active.any():
        raise ValueError("An archived trajectory has no in-flight samples")
    rates = np.array([row["rate_bps"] for row in rows], dtype=float)[active]
    peb_history = np.array([row["peb_m"] for row in rows], dtype=float)
    pebs = peb_history[active]
    finite_pebs = pebs[np.isfinite(pebs)]
    limits = config["fingerprint"]
    streak = np.zeros(len(config.tasks), dtype=int)
    longest = 0
    for outage in active & ~(peb_history <= limits["required_peb_m"]):
        streak = np.where(outage, streak + 1, 0)
        longest = max(longest, int(streak.max()))
    cycle = config["timing"]["cycle_s"]
    starts = [task["start_m"] for task in config.tasks]
    positions = np.asarray([starts, *[row["position_m"] for row in rows]])
    distances = np.linalg.norm(np.diff(positions, axis=0), axis=-1)
    return active, {
        "mean_rate_mbps": float(rates.mean() / 1e6),
        "mean_finite_peb_m": float(finite_pebs.mean()) if finite_pebs.size else None,
        "joint_service_pass_rate": float(np.mean((rates >= limits["required_rate_bps"]) &
                                                (pebs <= limits["required_peb_m"]))),
        "localization_unavailable_rate": 1 - len(finite_pebs) / len(pebs),
        "longest_peb_outage_s": longest * cycle,
        "mission_time_s": len(rows) * cycle,
        "mean_uav_path_length_m": float(distances.sum(axis=0).mean()),
    }


def _verify_trace(config, result, rows):
    goals = np.array([task["goal_m"] for task in config.tasks])
    clearance = min((row["min_separation_m"] for row in rows if row["min_separation_m"] is not None), default=np.inf)
    if (not rows or not result["all_arrived"] or len(rows) != result["joint_steps"]
            or len(rows) > config["training"]["episode_step_cap"]
            or not rows[-1]["terminated"] or not np.array_equal(rows[-1]["position_m"], goals)
            or clearance < config["motion"]["min_separation_m"]):
        raise ValueError("An archived trajectory does not match task completion or safety")
    active, measured = _trace_metrics(config, rows)
    np.testing.assert_array_equal(active.sum(axis=0), result["uav_active_cycles"])
    for key, value in measured.items():
        if value is None or result[key] is None:
            if value != result[key]:
                raise ValueError(f"Missing finite measurements differ for {key}")
        else:
            np.testing.assert_allclose(value, result[key], rtol=1e-10, atol=1e-10)


def _average(rows):
    values = {key: [row[key] for row in rows if row[key] is not None] for key in FIELDS}
    return {key: float(np.mean(items)) if items else None for key, items in values.items()}


def aggregate(archive, records):
    by_task = {
        task: {group: _average([records[seed, task][group] for seed in archive.seeds]) for group in GROUPS}
        for task in archive.holdout + archive.crossing
    }
    by_layout = {}
    for task in archive.holdout:
        layout = archive.tasks[task]["scene"]["layout_id"]
        by_layout.setdefault(layout, []).append(by_task[task])
    summary = {
        "holdout": {group: _average([_average([row[group] for row in rows]) for rows in by_layout.values()])
                    for group in GROUPS}
    }
    summary.update((task, by_task[task]) for task in archive.crossing)
    return summary, by_task


def replay(archive, output, seeds, tasks, cache):
    from .policies.counterfactual_mappo import CounterfactualMAPPO
    from .study import Study

    output.mkdir(parents=True, exist_ok=False)
    study = Study(archive.config, cache, output, test_only=True)
    records = []
    for seed in seeds:
        for task in tasks:
            config = archive.case(task)
            study.figure = task
            path = output / f"seed-{seed}" / task
            groups = {}
            for group in GROUPS:
                actor = CounterfactualMAPPO(config, seed)
                weights = archive.directory / "checkpoints" / f"seed-{seed}" / group / "final.pt"
                metadata = actor.load(weights)
                features = group == FULL
                if (metadata["seed"] != seed or metadata["candidate_fingerprint"] != features
                        or metadata["joint_steps"] != archive.protocol["joint_training_steps"]):
                    raise ValueError(f"Checkpoint does not match seed {seed}, {group}")
                groups[group] = study.evaluate([(task, config)], actor, path / group,
                                               candidate_fingerprint=features)[task]
            record = {"seed": seed, "task": task, "groups": groups}
            write_json(path / "summary.json", record)
            records.append(record)
    write_json(output / "summary.json", {"runs": records})


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--output", type=Path, required=True, help="New replay directory")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--task", help="Archived task ID")
    parser.add_argument("--cache-dir", type=Path, default=Path(".cache/maps"))
    args = parser.parse_args(argv)
    archive = AblationArchive(args.archive)
    if args.seed is not None and args.seed not in archive.seeds:
        parser.error("The seed is absent from the archive")
    if args.task is not None and args.task not in archive.tasks:
        parser.error("The task is absent from the archive")
    archive.verify_hashes()
    replay(archive, args.output, archive.seeds if args.seed is None else [args.seed],
           archive.holdout + archive.crossing if args.task is None else [args.task], args.cache_dir)


if __name__ == "__main__":
    main()
