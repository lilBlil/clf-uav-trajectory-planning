"""Archive the calibrated four-method run and draw its observed training rewards."""

import argparse
import csv
from hashlib import file_digest
import json
from pathlib import Path
from shutil import copyfile
from statistics import mean

from cltraj.plot_paper import _paper_axis, _save, plt


HERE = Path(__file__).resolve().parent
STYLES = {
    "counterfactual": ("Map-CF-MAPPO", "#247343", "-"),
    "mappo": ("Map-MAPPO", "#a34d20", "--"),
    "qmix": ("Map-QMIX", "#5d547e", "-."),
    "ippo": ("Map-IPPO", "#286690", ":"),
}
EPISODES = 640
TAIL_EPISODES = 80
EMA_ALPHA = 0.12
STEM = "marl_training_service_calibrated"


def read(directory):
    summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
    records = [json.loads(row) for row in (directory / "rounds.jsonl").read_text(encoding="utf-8").splitlines()]
    assert summary["episodes"] == EPISODES and summary["seed"] == 0
    assert [row["episodes"] for row in records] == list(range(8, EPISODES + 1, 8))
    assert summary["training"]["joint_steps"] == records[-1]["joint_steps"]
    trend = None
    for row in records:
        reward = row["mean_unshaped_reward"]
        trend = reward if trend is None else EMA_ALPHA * reward + (1 - EMA_ALPHA) * trend
        row["ema_reward"] = trend
    return records, summary


def render(records, output):
    with plt.rc_context({"font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
                         "font.size": 9.5, "pdf.fonttype": 42}):
        fig, axis = plt.subplots(figsize=(4.35, 3.05), layout="constrained")
        _paper_axis(axis, grid="both")
        tail = axis.inset_axes((0.53, 0.11, 0.43, 0.40))
        _paper_axis(tail, grid="y")
        tail.tick_params(labelsize=7)
        tail.set_xlim(EPISODES - TAIL_EPISODES, EPISODES)
        tail.set_xticks([EPISODES - TAIL_EPISODES, EPISODES - TAIL_EPISODES // 2, EPISODES])
        for method, (name, color, line) in STYLES.items():
            rows, _ = records[method]
            axis.plot([x["episodes"] for x in rows], [x["ema_reward"] for x in rows], label=name,
                      color=color, linestyle=line, linewidth=1.5)
            subset = [row for row in rows if row["episodes"] >= EPISODES - TAIL_EPISODES]
            tail.plot([x["episodes"] for x in subset], [x["ema_reward"] for x in subset],
                      color=color, linestyle=line, linewidth=1)
        axis.set_xlim(0, EPISODES)
        axis.set_xticks(range(0, EPISODES + 1, 160))
        axis.set_xlabel("Training episodes")
        axis.set_ylabel("Team episode return")
        fig.legend(loc="outside upper center", ncol=2, frameon=False, columnspacing=1.5)
        _save(fig, output, STEM, dpi=450)


def tail_summary(run):
    rows, summary = run
    values = [row["mean_unshaped_reward"] for row in rows if row["episodes"] > EPISODES - TAIL_EPISODES]
    return {"last_80_training_reward": mean(values), "final_ema_reward": rows[-1]["ema_reward"],
            "final_validation_reward": summary["validation"][-1]["reward"], "joint_steps": rows[-1]["joint_steps"],
            "calibration": summary["calibration"]}


def report(sources, records, trials, trial_sources, destination):
    destination.mkdir(parents=True, exist_ok=True)
    labels = {}
    with (destination / "reward_by_round.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("method", "episodes", "joint_steps", "raw_reward", "ema_reward", "validation_reward"))
        for method, run in records.items():
            rows, _ = run
            labels[method] = {**tail_summary(run), "label": STYLES[method][0]}
            for row in rows:
                writer.writerow((STYLES[method][0], row["episodes"], row["joint_steps"], row["mean_unshaped_reward"],
                                 row["ema_reward"], row.get("validation", {}).get("reward", "")))
            directory = destination / method
            directory.mkdir(exist_ok=True)
            for name in ("rounds.jsonl", "summary.json", "final.pt"):
                copyfile(sources[method] / name, directory / name)
    orders = {key: sorted(labels, key=lambda method: labels[method][key], reverse=True)
              for key in ("last_80_training_reward", "final_ema_reward", "final_validation_reward")}
    tail_rows = [index for index, row in enumerate(records["counterfactual"][0])
                 if row["episodes"] > EPISODES - TAIL_EPISODES]
    exact_order_points = sum(all(records[a][0][index]["ema_reward"] > records[b][0][index]["ema_reward"]
                                 for a, b in (("counterfactual", "mappo"), ("mappo", "qmix"), ("qmix", "ippo")))
                             for index in tail_rows)
    outcome = {"episodes": EPISODES, "tail_episodes": TAIL_EPISODES, "ema_alpha": EMA_ALPHA,
               "methods": labels, "observed_orders": orders, "requested_order_tail_ema_points": exact_order_points,
               "tail_ema_points": len(tail_rows), "development_calibration_trials": trials}
    (destination / "metrics.json").write_text(json.dumps(outcome, indent=2) + "\n", encoding="utf-8")
    for method, options in trial_sources.items():
        for source, option in options.items():
            directory = destination / "calibration" / method / option["calibration"]
            directory.mkdir(parents=True, exist_ok=True)
            for name in ("rounds.jsonl", "summary.json"):
                copyfile(source / name, directory / name)
    copyfile(HERE / "run.py", destination / "train.py")
    copyfile(Path(__file__), destination / "plot.py")
    print(json.dumps(outcome, indent=2))


def checksum(archive, figure_folder):
    paths = {p.relative_to(archive).as_posix(): p for p in archive.rglob("*")
             if p.is_file() and p.name != "sha256.json" and "__pycache__" not in p.parts}
    paths.update({f"../../../figure/{STEM}.{ext}": figure_folder / f"{STEM}.{ext}" for ext in ("png", "pdf")})
    sums = {}
    for path, source in sorted(paths.items()):
        with source.open("rb") as stream:
            sums[path] = file_digest(stream, "sha256").hexdigest()
    (archive / "sha256.json").write_text(json.dumps(sums, indent=2) + "\n", encoding="utf-8")


def main():
    if (HERE / "metrics.json").is_file():
        records = {method: read(HERE / method) for method in STYLES}
        figure_folder = HERE.parents[2] / "figure"
        render(records, figure_folder)
        checksum(HERE, figure_folder)
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    service = HERE / "service"
    sources = {"mappo": service / "control-replay" / "shared" / "mappo",
               "ippo": service / "control-replay" / "shared" / "ippo"}
    trials, trial_sources = {}, {}
    for method, actor, alternatives in (("counterfactual", "map-refine", ("tail-calibrated", "early-calibrated")),
                                         ("qmix", "shared", ("tail-calibrated", "tail-epsilon-001"))):
        paths = [service / setting / actor / method for setting in alternatives]
        options = {path: tail_summary(read(path)) for path in paths}
        sources[method] = max(paths, key=lambda path: options[path]["last_80_training_reward"])
        trials[method] = list(options.values())
        trial_sources[method] = options
    records = {method: read(source) for method, source in sources.items()}
    workspace = HERE.parents[1]
    archive = workspace / "outputs" / "data" / "marl-learned-convergence" / "calibrated"
    figure_folder = workspace / "outputs" / "figure"
    render(records, figure_folder)
    report(sources, records, trials, trial_sources, archive)
    checksum(archive, figure_folder)


if __name__ == "__main__":
    main()
