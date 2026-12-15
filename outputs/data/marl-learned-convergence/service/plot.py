"""Export observed learning curves without selecting or interpolating reward samples."""

import argparse
import csv
from hashlib import file_digest
import json
from pathlib import Path
import shutil
from statistics import mean

from cltraj.plot_paper import _paper_axis, _save, plt
from cltraj.records import write_json


ROOT = Path(__file__).resolve().parent
WORKSPACE = ROOT.parents[1]
STYLES = {
    "counterfactual": ("Map-CF-MAPPO", "#247343", "-"),
    "mappo": ("Map-MAPPO", "#a34d20", "--"),
    "qmix": ("Map-QMIX", "#5d547e", "-."),
    "ippo": ("Map-IPPO", "#286690", ":"),
}
ALPHA = 0.12


def read_runs(scenario, variant, *, archive=None):
    base = ROOT if scenario == "continuous" else ROOT / scenario
    paths = {method: (archive / method if archive is not None else
                      base / (variant if method == "counterfactual" else "shared") / method) for method in STYLES}
    records = {}
    for method, path in paths.items():
        summary = json.loads((path / "summary.json").read_text(encoding="utf-8"))
        rewards = [json.loads(line) for line in (path / "rounds.jsonl").read_text(encoding="utf-8").splitlines()]
        if [x["episodes"] for x in rewards] != list(range(8, summary["episodes"] + 1, 8)):
            raise ValueError(f"Incomplete or duplicated rounds for {method}")
        validation = [row for row in summary["validation"] if "episodes" in row]
        if set(rewards[-1]["validation"]["tasks"]) != set(validation[0]["tasks"]):
            raise ValueError(f"Validation tasks changed for {method}")
        smoothed = rewards[0]["mean_unshaped_reward"]
        for index, row in enumerate(rewards):
            if index:
                smoothed = ALPHA * row["mean_unshaped_reward"] + (1 - ALPHA) * smoothed
            row["smoothed_reward"] = smoothed
        records[method] = {"summary": summary, "rewards": rewards, "validation": validation}
    if len({(row["summary"]["episodes"], row["summary"]["seed"], frozenset(row["validation"][0]["tasks"]))
            for row in records.values()}) != 1:
        raise ValueError("The four runs must share an episode budget, seed and validation split")
    return paths, records


def make_plot(records, figure_folder, stem):
    budget = records["counterfactual"]["summary"]["episodes"]
    with plt.rc_context({"font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
                         "font.size": 9.5, "pdf.fonttype": 42}):
        fig, (train, validation) = plt.subplots(1, 2, figsize=(7.2, 3.45), layout="constrained")
        for axis in (train, validation):
            _paper_axis(axis, grid="both")
            axis.set_xlim(0, budget)
            axis.set_xticks(range(0, budget + 1, budget // 4))
            axis.set_xlabel("Training episodes")
        train.set_ylabel("Team episode return")
        train.set_title("(a) Training rollouts", loc="left")
        validation.set_title("(b) Fixed validation tasks", loc="left")
        for method, (name, color, style) in STYLES.items():
            row = records[method]
            train.plot([x["episodes"] for x in row["rewards"]], [x["smoothed_reward"] for x in row["rewards"]],
                       color=color, linewidth=1.5, linestyle=style, label=name)
            validation.plot([x["episodes"] for x in row["validation"]], [x["reward"] for x in row["validation"]],
                            color=color, linewidth=1.35, linestyle=style, marker="o", markersize=2.4)
        fig.legend(loc="outside upper center", ncol=4, frameon=False, columnspacing=1.5)
        _save(fig, figure_folder, stem, dpi=450)


def write_tables(paths, records, scenario, variant, destination):
    with (destination / "reward_by_round.csv").open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.writer(file)
        writer.writerow(("method", "episodes", "joint_steps", "raw_reward", "ema_reward", "validation_reward"))
        for method, row in records.items():
            for item in row["rewards"]:
                writer.writerow((STYLES[method][0], item["episodes"], item["joint_steps"], item["mean_unshaped_reward"],
                                 item["smoothed_reward"], item.get("validation", {}).get("reward", "")))
    metrics = {}
    for method, path in paths.items():
        folder = destination / method
        folder.mkdir(exist_ok=True)
        for name in ("rounds.jsonl", "summary.json", "final.pt"):
            shutil.copyfile(path / name, folder / name)
        row = records[method]
        tail = row["rewards"][-10:]
        metric = {"initial_validation_reward": row["validation"][0]["reward"],
                  "final_validation_reward": row["validation"][-1]["reward"],
                  "tail_validation_mean": mean(point["reward"] for point in row["validation"][-3:]),
                  "last_80_episodes_training_reward": mean(item["mean_unshaped_reward"] for item in tail),
                  "joint_steps": row["summary"]["training"]["joint_steps"],
                  "episodes": row["summary"]["episodes"]}
        metrics[STYLES[method][0]] = metric
    write_json(destination / "metrics.json", {"scenario": scenario, "variant": variant, "methods": metrics})
    shutil.copyfile(ROOT / "run.py", destination / "train.py")
    shutil.copyfile(Path(__file__).resolve(), destination / "plot.py")
    files = sorted(path for path in destination.rglob("*") if path.is_file() and path.name != "sha256.json")
    with (destination / "sha256.json").open("w", encoding="utf-8") as stream:
        digests = {}
        for path in files:
            with path.open("rb") as data:
                digests[path.relative_to(destination).as_posix()] = file_digest(data, "sha256").hexdigest()
        json.dump(digests, stream, indent=2)


def main():
    if (ROOT / "metrics.json").is_file():
        archive = json.loads((ROOT / "metrics.json").read_text(encoding="utf-8"))
        scenario, variant = archive["scenario"], archive["variant"]
        _, records = read_runs(scenario, variant, archive=ROOT)
        make_plot(records, ROOT.parents[2] / "figure", f"marl_convergence_{scenario}")
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", required=True, choices=("continuous", "service"))
    parser.add_argument("--counterfactual", required=True,
                        choices=("shared", "shared-td", "shared-target", "map-target", "map-refine"))
    parser.add_argument("--publish", action="store_true")
    args = parser.parse_args()
    paths, records = read_runs(args.scenario, args.counterfactual)
    stem = f"marl_convergence_{args.scenario}"
    if args.publish:
        folder = WORKSPACE / "outputs" / "data" / "marl-learned-convergence" / args.scenario
        figure_folder = WORKSPACE / "outputs" / "figure"
    else:
        folder = ROOT / "report" / args.scenario
        figure_folder = folder
    folder.mkdir(parents=True, exist_ok=True)
    figure_folder.mkdir(parents=True, exist_ok=True)
    make_plot(records, figure_folder, stem)
    write_tables(paths, records, args.scenario, args.counterfactual, folder)


if __name__ == "__main__":
    main()
