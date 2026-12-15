"""Verify the weight sweep and export its matched-rollout comparisons."""

import argparse
import csv
import gzip
import json
from pathlib import Path

import numpy as np

from cltraj.plot_paper import _paper_axis, _save, plt
from cltraj.records import write_json
from cltraj.study import summarize
from cltraj.tasks import task_splits
from run_weights import ROOT, config_from, read, sha


FIGURES = ROOT.parents[1] / "figure"
FIGURE = "service_weight_sensitivity"
FIELDS = ("mean_rate_mbps", "mean_finite_peb_m", "joint_service_pass_rate", "mission_time_s", "mean_uav_path_length_m",
          "completed_reference_cost")


def verify_trace(path, case, stats):
    with gzip.open(path, "rt", encoding="utf-8") as file:
        rows = [json.loads(line) for line in file]
    if len(rows) != stats["joint_steps"] or rows[-1]["terminated"] != stats["all_arrived"]:
        raise ValueError(f"Unexpected completion status in {path}")
    active = np.array([row["active_before"] for row in rows], dtype=bool)
    rates = np.array([row["rate_bps"] for row in rows])[active]
    peb = np.array([row["peb_m"] for row in rows], dtype=float)[active]
    finite = peb[np.isfinite(peb)]
    mean_peb = float(finite.mean()) if finite.size else None
    limits = case["fingerprint"]
    steps = np.asarray([[task["start_m"] for task in case.tasks], *[row["position_m"] for row in rows]])
    path_length = np.linalg.norm(np.diff(steps, axis=0), axis=-1).sum(axis=0).mean()
    joint = np.mean((rates >= limits["required_rate_bps"]) & (peb <= limits["required_peb_m"]))
    if stats["all_arrived"]:
        np.testing.assert_array_equal(steps[-1], [task["goal_m"] for task in case.tasks])
    scores = np.asarray([row["fingerprint"] for row in rows])
    reference_weights = [limits["communication_weight"], limits["localization_weight"]]
    reference_cost = (active * (1 + limits["time_service_lambda"] * (1 - scores @ reference_weights))).mean(axis=-1).sum()
    np.testing.assert_allclose(rates.mean() / 1e6, stats["mean_rate_mbps"])
    if mean_peb is None:
        if stats["mean_finite_peb_m"] is not None:
            raise ValueError(f"Expected no finite PEB samples in {path}")
    else:
        np.testing.assert_allclose(mean_peb, stats["mean_finite_peb_m"])
    np.testing.assert_allclose(path_length, stats["mean_uav_path_length_m"])
    np.testing.assert_allclose(joint, stats["joint_service_pass_rate"])
    np.testing.assert_allclose(reference_cost, stats["reference_model_cost_observed"])
    return mean_peb


def save_manifest(figures, trajectories, checkpoints):
    provenance_path = ROOT / "input_provenance.json"
    if provenance_path.exists():
        provenance = read(provenance_path)
        write_json(provenance_path, {**provenance, "unique_trajectories": trajectories, "checkpoints": checkpoints})
    paths = [path for path in ROOT.rglob("*") if path.is_file() and path.name != "sha256.json"
             and "__pycache__" not in path.parts]
    files = {path.relative_to(ROOT).as_posix(): sha(path) for path in sorted(paths)}
    files.update({f"../../figure/{path.name}": sha(path) for path in figures})
    write_json(ROOT / "sha256.json", files)


def main(output=ROOT):
    output = output.resolve()
    protocol = read(ROOT / "protocol.json")
    frozen = read(ROOT / "preflight.json")
    if sha(ROOT / "task_suite.json") != frozen["task_suite_sha256"]:
        raise ValueError("The frozen tasks changed")
    base = config_from(ROOT)
    _, _, cases, representative = task_splits(base, test_only=True)
    settings = []
    task_rows = []
    ordered_settings = sorted(enumerate(protocol["weights"], 1), key=lambda setting: setting[1][0])
    for index, weights in ordered_settings:
        directory = ROOT / f"setting-{index}"
        snapshot = read(directory / "effective_config.json")
        parameters = snapshot["parameters"]
        fingerprint = parameters["fingerprint"]
        keys = ("communication_weight", "localization_weight")
        if [fingerprint[key] for key in keys] != weights:
            raise ValueError(f"Incorrect weights in setting {index}")
        if {**parameters, "fingerprint": {**fingerprint, **{key: base["fingerprint"][key] for key in keys}}} != base.parameters:
            raise ValueError(f"Non-weight configuration changed for setting {index}")
        experiment = snapshot["experiment"]
        task_suite = (directory / experiment["task_suite"]).resolve()
        if (task_suite != (ROOT / base.experiment["task_suite"]).resolve()
                or {**experiment, "task_suite": base.experiment["task_suite"]} != base.experiment):
            raise ValueError(f"Experiment protocol changed for setting {index}")
        result = read(directory / "summary.json")
        training = result["training"]
        if (training["seed"], training["joint_steps"]) != (protocol["seed"], protocol["joint_training_steps"]):
            raise ValueError(f"Incorrect seed or training budget in setting {index}")
        replays = result["test_results"]
        if set(replays) != {name for name, _ in cases}:
            raise ValueError(f"Unexpected test missions for setting {index}")
        for name, case in cases:
            trace = directory if name == representative else directory / "tasks" / name
            row = replays[name]
            row["mean_finite_peb_m"] = verify_trace(trace / "evaluation_steps.jsonl.gz", case, row)
            task_rows.append((*weights, case["scene"]["layout_id"], name, row["all_arrived"],
                              row["mean_rate_mbps"], row["mean_finite_peb_m"], row["joint_service_pass_rate"],
                              row["mission_time_s"], row["mean_uav_path_length_m"], row["reference_model_cost_observed"]))
        statistics = summarize(replays, cases)
        averages, by_layout = statistics["equal_map_mean"], statistics["by_map"]
        for row in (averages, *by_layout.values()):
            row.pop("peb_p95_m", None)
        completed = sum(row["all_arrived"] for row in replays.values())
        settings.append({"setting": index, "weights": weights, "completed_tasks": completed, "statistics": averages,
                         "by_layout": by_layout, "training": training, "checkpoint_sha256": sha(directory / "final.pt")})

    output.mkdir(parents=True, exist_ok=True)
    with (output / "per_task.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow(("w_C", "w_L", "layout", "task", "all_arrived", *FIELDS[:-1], "reference_model_cost_observed"))
        writer.writerows(task_rows)
    write_json(output / "summary.json", {**protocol, "settings": settings})
    lines = ["# 通定权重敏感性", "",
             f"{protocol['trained_method']} 的 {len(settings)} 档权重均采用种子 {protocol['seed']} 从头训练 "
             f"{protocol['joint_training_steps']:,} 个联合交互步，在同一批 {protocol['test_layouts']} 张布局、"
             f"{len(cases)} 项三机任务上评估。",
             "两端点仅对目标中的单项服务赋权。各档共用连续通定可行图，保留相同的候选特征和 PEB 航线细化规则。", "",
             "| 通信权重 | 定位权重 | 全员到达 | 平均速率（Mbit/s） | 平均三维 PEB（m） | 联合达标率（%） | 任务时长（s） | 单机航程（m） | 统一权重代价 |",
             "|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for row in settings:
        comm, loc = row["weights"]
        values = [row["statistics"][field] for field in FIELDS]
        values[2] *= 100
        cells = " | ".join("—" if value is None else f"{value:.2f}" for value in values)
        lines.append(f"| {comm:.2f} | {loc:.2f} | {row['completed_tasks']}/{len(cases)} | {cells} |")
    lines += ["", "平均三维 PEB 先用各任务的有限在途样本计算，再按布局内任务等权、布局间等权汇总。"
              "不可定位周期计入联合未达标。"
              "统一权重代价在每条实际轨迹上按通信与定位权重各 0.5 复算。"]
    (output / "weight_comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    figure_output = FIGURES if output == ROOT else output
    figure_output.mkdir(parents=True, exist_ok=True)
    with plt.rc_context({"font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
                         "font.size": 8, "pdf.fonttype": 42}):
        figure, axes = plt.subplots(1, 3, figsize=(7.6, 2.6))
        communication_weights = [row["weights"][0] for row in settings]
        for axis, (field, units, color) in zip(axes, (
                ("mean_rate_mbps", "Mean rate (Mbit/s)", "#1b57a0"),
                ("mean_finite_peb_m", "Mean 3D PEB (m)", "#a84b19"),
                ("mean_uav_path_length_m", "Mean path length (m)", "#576b57")), strict=True):
            _paper_axis(axis)
            axis.plot(communication_weights, [row["statistics"][field] for row in settings],
                      color=color, marker="o", linewidth=1.4, markersize=3.5)
            axis.set_xticks(communication_weights)
            axis.set_ylabel(units)
        figure.supxlabel(r"Communication weight $w_C$ ($w_L=1-w_C$)", y=0.06)
        figure.subplots_adjust(left=0.085, right=0.98, top=0.95, bottom=0.24, wspace=0.55)
        _save(figure, figure_output, FIGURE, dpi=450)
    if output == ROOT:
        figure_paths = [figure_output / f"{FIGURE}.{extension}" for extension in ("pdf", "png")]
        save_manifest(figure_paths, len(task_rows), len(settings))
    print(f"Verified {len(task_rows)} evaluation traces and exported the weight comparison.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT, help="Directory for regenerated tables and figures")
    main(parser.parse_args().output)
