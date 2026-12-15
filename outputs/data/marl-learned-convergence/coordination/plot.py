"""Export the measured common-task coordination training comparison."""

import argparse
import csv
from hashlib import file_digest
import json
from pathlib import Path
from shutil import copyfile
from statistics import mean

from cltraj.plot_paper import _paper_axis, _save, plt


ROOT = Path(__file__).resolve().parent
METHODS = {
    "counterfactual": ("Map-CF-MAPPO", "#247343", "-"),
    "mappo": ("Map-MAPPO", "#a34d20", "--"),
    "qmix": ("Map-QMIX", "#5d547e", "-."),
    "ippo": ("Map-IPPO", "#286690", ":"),
}
STEM = "marl_training_coordination"
ALPHA = 0.12
TAIL = 80


def read(folder):
    summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    records = [json.loads(line) for line in (folder / "rounds.jsonl").read_text(encoding="utf-8").splitlines()]
    if [row["episodes"] for row in records] != list(range(8, summary["episodes"] + 1, 8)):
        raise ValueError(f"Incomplete episode log for {folder}")
    filtered = records[0]["mean_unshaped_reward"]
    for row in records:
        filtered = (row["mean_unshaped_reward"] if row is records[0] else
                    ALPHA * row["mean_unshaped_reward"] + (1 - ALPHA) * filtered)
        row["ema_reward"] = filtered
    tail = [row["mean_unshaped_reward"] for row in records if row["episodes"] > summary["episodes"] - TAIL]
    result = {
        "source": folder.parent.name if folder.parent != ROOT else "geometry",
        "tail_training_reward": mean(tail), "final_ema": records[-1]["ema_reward"],
        "final_validation_reward": summary["validation"][-1]["reward"],
        "final_validation_joint_pass": summary["validation"][-1]["joint_pass"],
        "joint_steps": summary["training"]["joint_steps"],
        "teacher_routes": summary["teacher_routes"],
    }
    return records, summary, result


def figure(selected, directory):
    budget = selected["counterfactual"][1]["episodes"]
    with plt.rc_context({"font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
                         "font.size": 9.5, "pdf.fonttype": 42}):
        fig, (full, tail) = plt.subplots(1, 2, figsize=(7.15, 3.20), width_ratios=(1.7, 1), layout="constrained")
        _paper_axis(full, grid="both")
        _paper_axis(tail, grid="both")
        full.set_xlim(0, budget)
        full.set_xticks(range(0, budget + 1, budget // 4))
        tail.set_xlim(budget - TAIL, budget)
        tail.set_xticks((budget - TAIL, budget - TAIL // 2, budget))
        for method, (label, color, line) in METHODS.items():
            rows = selected[method][0]
            full.plot([row["episodes"] for row in rows], [row["ema_reward"] for row in rows],
                      label=label, color=color, linestyle=line, linewidth=1.45)
            late = [row for row in rows if row["episodes"] >= budget - TAIL]
            tail.plot([row["episodes"] for row in late], [row["ema_reward"] for row in late],
                      color=color, linestyle=line, linewidth=1.45)
        full.set_title("(a) Full training", loc="left")
        tail.set_title("(b) Final 80 episodes", loc="left")
        full.set_ylabel("Team episode return")
        for axis in (full, tail):
            axis.set_xlabel("Training episodes")
        fig.legend(loc="outside upper center", ncol=4, frameon=False, columnspacing=1.25)
        _save(fig, directory, STEM, dpi=450)


def verify_protocol(selected):
    keys = ("seed", "episodes", "rate_requirement_bps", "worst_link_weight")
    settings = {tuple(run[1][name] for name in keys) for run in selected.values()}
    tasks = {frozenset(run[1]["validation"][-1]["tasks"]) for run in selected.values()}
    if len(settings) != 1 or len(tasks) != 1:
        raise ValueError("The selected runs must use the same benchmark")


def manifest(destination, figures):
    files = {path.relative_to(destination).as_posix(): path for path in destination.rglob("*")
             if path.is_file() and path.name != "sha256.json" and "__pycache__" not in path.parts}
    files.update({f"../../../figure/{STEM}.{suffix}": figures / f"{STEM}.{suffix}" for suffix in ("png", "pdf")})
    result = {}
    for name, path in sorted(files.items()):
        with path.open("rb") as stream:
            result[name] = file_digest(stream, "sha256").hexdigest()
    (destination / "sha256.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


def archive(sources, selected, candidates, destination, figures, regime):
    destination.mkdir(parents=True, exist_ok=True)
    metrics = {method: run[2] for method, run in selected.items()}
    results = {"regime": regime, "methods": metrics, "development_trials": candidates}
    (destination / "metrics.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    with (destination / "reward_by_round.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("method", "episodes", "joint_steps", "mean_training_reward", "ema_training_reward"))
        for method, (rows, _, _) in selected.items():
            for row in rows:
                writer.writerow((METHODS[method][0], row["episodes"], row["joint_steps"],
                                 row["mean_unshaped_reward"], row["ema_reward"]))
            target = destination / method
            target.mkdir(exist_ok=True)
            for name in ("summary.json", "rounds.jsonl", "final.pt"):
                copyfile(sources[method] / name, target / name)
    copyfile(ROOT / "train.py", destination / "train.py")
    copyfile(Path(__file__).resolve(), destination / "plot.py")
    manifest(destination, figures)
    print(json.dumps(metrics, indent=2))


def main():
    global STEM
    if (ROOT / "metrics.json").exists():
        report = json.loads((ROOT / "metrics.json").read_text(encoding="utf-8"))
        if report.get("regime") == "moderate":
            STEM += "_moderate"
        selected = {method: read(ROOT / method) for method in METHODS}
        verify_protocol(selected)
        figures = ROOT.parents[2] / "figure"
        figure(selected, figures)
        manifest(ROOT, figures)
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--regime", choices=("strong", "moderate"), default="strong")
    regime = parser.parse_args().regime
    moderate = ROOT / "moderate"
    if regime == "moderate":
        STEM += "_moderate"
        data = list(moderate.rglob("summary.json"))
    else:
        data = [path for path in ROOT.rglob("summary.json") if not path.is_relative_to(moderate)]
    selected, candidates, sources = {}, {}, {}
    for method in METHODS:
        paths = sorted(p.parent for p in data if p.parent.name == method)
        trials = {path: read(path) for path in paths}
        sources[method] = max(trials, key=lambda path: trials[path][2]["tail_training_reward"])
        selected[method] = trials[sources[method]]
        candidates[method] = [trial[2] for trial in trials.values()]
    verify_protocol(selected)
    workspace = ROOT.parents[1]
    figures = workspace / "outputs" / "figure"
    folder = "coordination" if regime == "strong" else "coordination-moderate"
    output = workspace / "outputs" / "data" / "marl-learned-convergence" / folder
    figure(selected, figures)
    archive(sources, selected, candidates, output, figures, regime)


if __name__ == "__main__":
    main()
