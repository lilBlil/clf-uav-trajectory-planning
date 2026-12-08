"""Verify the saved fleet-size replays and regenerate the tables and comparison figure."""

import argparse
import csv
import gzip
from hashlib import file_digest
import json
from pathlib import Path

import numpy as np

from cltraj.plot_generalization import LABELS, STYLES
from cltraj.plot_paper import _paper_axis, _save, plt
from cltraj.records import write_json


ROOT = Path(__file__).resolve().parent
FIGURES = ROOT.parents[1] / "figure"
AVERAGED = ("mean_rate_mbps", "mean_finite_peb_m", "peb_p95_m", "joint_service_pass_rate", "same_station_share_rate",
            "localization_unavailable_rate", "mission_time_s", "mean_uav_path_length_m", "preflight_planning_s",
            "p95_decision_seconds")
FIELDS = ("uav_count", "layout", "task", "method", "all_arrived", "joint_steps", *AVERAGED,
          "min_separation_m", "safety_violation_cycles", "decision_budget_exceeded_rate",
          "registered_arrival_routes", "search_fallback_steps")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def verify_trajectory(record, task, parameters):
    count = record["uav_count"]
    directory = ROOT / "trajectories" / str(count) / record["task"] / record["method"]
    if record != read_json(directory / "metrics.json"):
        raise ValueError(f"Task metrics disagree for {directory}")
    with gzip.open(directory / "evaluation_steps.jsonl.gz", "rt", encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream]
    if (len(rows) != record["joint_steps"] or [row["step"] for row in rows] != list(range(1, len(rows) + 1))
            or rows[-1]["terminated"] != record["all_arrived"]):
        raise ValueError(f"Unexpected replay length or terminal status for {directory}")
    starts = [uav["start_m"] for uav in task["uavs"]]
    positions = np.asarray([starts, *(row["position_m"] for row in rows)])
    if record["all_arrived"]:
        np.testing.assert_array_equal(positions[-1], [uav["goal_m"] for uav in task["uavs"]])
    first, second = np.triu_indices(count, k=1)
    relative = positions[:, first] - positions[:, second]
    velocity = np.diff(relative, axis=0)
    t = np.clip(-(relative[:-1] * velocity).sum(axis=2) / np.maximum((velocity ** 2).sum(axis=2), 1e-12), 0, 1)
    distance = np.linalg.norm(relative[:-1] + t[..., None] * velocity, axis=2).min(axis=1)
    np.testing.assert_allclose(distance, [row["min_separation_m"] for row in rows])
    np.testing.assert_allclose(distance.min(), record["min_separation_m"])
    if (distance < parameters["motion"]["min_separation_m"] - 1e-9).sum() != record["safety_violation_cycles"]:
        raise ValueError(f"Unmatched safety violation totals for {directory}")

    active = np.asarray([row["active_before"] for row in rows])
    rates = np.asarray([row["rate_bps"] for row in rows])[active]
    peb = np.asarray([row["peb_m"] for row in rows], dtype=float)[active]
    finite = np.isfinite(peb)
    service = parameters["fingerprint"]
    joint_pass = (rates >= service["required_rate_bps"]) & (peb <= service["required_peb_m"])
    np.testing.assert_allclose([rates.mean() / 1e6, joint_pass.mean(), (~finite).mean()],
                               [record["mean_rate_mbps"], record["joint_service_pass_rate"],
                                record["localization_unavailable_rate"]])
    if finite.any():
        np.testing.assert_allclose(np.quantile(peb[finite], 0.95), record["peb_p95_m"])
        np.testing.assert_allclose(peb[finite].mean(), record["mean_finite_peb_m"])


def aggregate(records, counts):
    summaries = []
    for count in counts:
        for method, *_ in STYLES:
            items = [row for row in records if row["uav_count"] == count and row["method"] == method]
            result = {key: float(np.mean(values)) if (values := [r[key] for r in items if r[key] is not None]) else None
                      for key in AVERAGED}
            result.update(uav_count=count, method=method, tasks=len(items), all_arrived=sum(r["all_arrived"] for r in items),
                          min_separation_m=min(r["min_separation_m"] for r in items),
                          safety_violation_cycles=sum(r["safety_violation_cycles"] for r in items),
                          joint_steps=sum(r["joint_steps"] for r in items))
            summaries.append(result)
    return summaries


def figure(summaries, counts, destination):
    panels = (("mean_rate_mbps", "Average downlink rate (Mbit/s)"), ("mean_finite_peb_m", "Average 3D PEB (m)"),
              ("preflight_planning_s", "Preflight planning (s)"), ("min_separation_m", "Worst separation (m)"))
    with plt.rc_context({"font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
                         "font.size": 8, "pdf.fonttype": 42}):
        fig, axes = plt.subplots(2, 2, figsize=(7.16, 3.95), sharex=True)
        for index, (ax, (field, label)) in enumerate(zip(axes.flat, panels, strict=True)):
            _paper_axis(ax, grid="y")
            for method, name, color, linestyle in STYLES:
                series = [row[field] for row in summaries if row["method"] == method]
                ax.plot(counts, series, label=name, color=color, linestyle=linestyle,
                        marker={"counterfactual_mappo": "o", "murm_astar": "s", "geodesic": "^"}[method],
                        linewidth=1.35, markersize=3.8)
            ax.set_title(f"({chr(97 + index)}) {label}", loc="left", pad=6)
            ax.set_xticks(counts)
            if index >= 2:
                ax.set_xlabel("Number of UAVs")
            if field == "min_separation_m":
                ax.axhline(10, color="#687680", alpha=0.8, linewidth=0.85, linestyle="-.")
                ax.annotate("10 m safety limit", (counts[0], 10), xytext=(4, -11), textcoords="offset points",
                            fontsize=7, color="#505b62")
                ax.set(ylim=(9.45, 12.35), yticks=[10, 11, 12])
        fig.legend(*axes.flat[0].get_legend_handles_labels(), ncol=3, loc="upper center", frameon=False)
        fig.subplots_adjust(top=0.83, bottom=0.13, left=0.10, right=0.97, wspace=0.26, hspace=0.46)
        destination.mkdir(parents=True, exist_ok=True)
        _save(fig, destination, "fleet_size_comparison")


def report(summaries, protocol):
    lines = ["# 无人机数量规模对照", "",
             "固定 600×600 m、12 个地面基站和两张留出布局，每张图 2 项任务。"
             "2、3、4 架分别使用成对任务。保留原 3 架任务的起终点，2 架组取前两架，4 架组增加一架。"
             "每张布局下，各档沿用按 3 架名义服务下界筛选的同一可行图。每次回放按实际联合位置和机数重新结算通定服务。"
             "Map-CF-MAPPO 复用种子 0 第 15 次更新的 Actor 和主对比的起飞前细化，三个档位均为冻结推理。", "",
             "| 无人机数 | 方法 | 全员到达 | 平均速率（Mbit/s） | 平均三维 PEB（m） | 三维 PEB P95（m） | 联合达标（%） | "
             "同站共享（%） | 起飞前规划（s） | 在线决策 P95（ms） | 最小连续机间距（m） | 违规周期 |",
             "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for row in summaries:
        lines.append(f"| {row['uav_count']} | {LABELS[row['method']]} | {row['all_arrived']}/{row['tasks']} | "
                     f"{row['mean_rate_mbps']:.2f} | {row['mean_finite_peb_m']:.2f} | {row['peb_p95_m']:.2f} | "
                     f"{100 * row['joint_service_pass_rate']:.2f} | "
                     f"{100 * row['same_station_share_rate']:.2f} | {row['preflight_planning_s']:.2f} | "
                     f"{1000 * row['p95_decision_seconds']:.2f} | {row['min_separation_m']:.2f} | "
                     f"{row['safety_violation_cycles']} |")
    build = "、".join(f"{layout} {seconds:.2f} s" for layout, seconds in protocol["map_build_seconds"].items())
    lines.extend(("", f"首次构造地图及可行图的用时为 {build}。两图分别只建一次，由各规模和各方法复用。", "",
                  "指标先在各任务内计算，再按任务等权汇总。平均 PEB 和 PEB P95 基于有限在途样本，本实验的不可定位比例为 0。"
                  "在线决策耗时包括仿真的观测生成、动作决策和运动安全处理。最小连续机间距是四项任务的最小值。"
                  "起飞前规划耗时分别为本文方法的航线生成与细化、MURM 的初始搜索，几何贪心逐周期决策。", "",
                  "[任务配置](task_suite.json) · [逐任务表](per_task.csv) · [配置与计时环境](protocol.json) · "
                  "[对比图](../../figure/fleet_size_comparison.pdf)"))
    (ROOT / "fleet_comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(figure_output=FIGURES):
    protocol = read_json(ROOT / "protocol.json")
    tasks = {(row["uav_count"], row["task"]): row for row in read_json(ROOT / "task_suite.json")["cases"]}
    parameters = read_json(ROOT / "effective_config.json")["parameters"]
    records = read_json(ROOT / "per_task.json")
    expected = {(count, task, method) for count, task in tasks for method in protocol["methods"]}
    actual = {(row["uav_count"], row["task"], row["method"]) for row in records}
    if len(records) != len(expected) or actual != expected:
        raise ValueError("The fleet-size archive must contain all planned replays exactly once")
    for record in records:
        verify_trajectory(record, tasks[record["uav_count"], record["task"]], parameters)
        record["preflight_planning_s"] = record.get("refinement_seconds", record.get("initial_search_seconds", 0.0))
    summaries = aggregate(records, protocol["counts"])
    with (ROOT / "per_task.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(records)
    write_json(ROOT / "summary.json", summaries)
    report(summaries, protocol)
    figure(summaries, protocol["counts"], figure_output)

    files = [file for file in ROOT.rglob("*") if file.is_file() and file.name != "sha256.json"
             and "__pycache__" not in file.parts]
    files.extend(FIGURES / f"fleet_size_comparison.{extension}" for extension in ("pdf", "png"))
    checksums = {}
    for file in sorted(files):
        with file.open("rb") as stream:
            checksums[file.relative_to(ROOT.parents[1]).as_posix()] = file_digest(stream, "sha256").hexdigest()
    write_json(ROOT / "sha256.json", checksums)
    print(f"Verified {len(records)} replays and {sum(row['joint_steps'] for row in records)} synchronized segments")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--figure-output", type=Path, default=FIGURES)
    main(parser.parse_args().figure_output)
