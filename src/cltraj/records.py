"""Persist experiment summaries and executed evaluation trajectories."""

import gzip
import json


def write_json(path, record):
    path.write_text(json.dumps(record, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def write_json_line(stream, record):
    stream.write(json.dumps(record, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n")


def record_policy_rollout(config, environment, policy, output, *, prepare=None):
    from .evaluation import evaluate_policy, transition_record

    station_ids = [row["id"] for row in config.stations]
    with gzip.open(output / "evaluation_steps.jsonl.gz", "wt", encoding="utf-8", compresslevel=1) as stream:
        def on_step(step, transition, truncated):
            write_json_line(stream, {"step": step, "truncated": truncated, **transition_record(transition, station_ids)})

        return evaluate_policy(config, environment, policy, on_step=on_step, prepare=prepare)
