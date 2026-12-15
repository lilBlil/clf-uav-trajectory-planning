"""Export the frozen map-ablation tables and paper figures from archived traces."""

import argparse
from collections import Counter
import csv
from pathlib import Path

from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np

from .ablation import AblationArchive, FIELDS, FULL, MASKED, aggregate
from .plot_comparison import MAP_POLICY_LABEL
from .plot_paper import DOUBLE_COLUMN, FlightTrace, UAV_STYLES, _draw_city, _paper_axis, _save, plt, trajectory_figure
from .records import write_json


METHODS = (
    (MASKED, "Map features masked", "#a96b48", "--"),
    (FULL, MAP_POLICY_LABEL, "#285b9b", "-"),
)
CASE_LABELS = ("多布局测试集", "交叉任务 A", "交叉任务 B")
GROUP_LABELS = {MASKED: "服务特征置零组", FULL: "完整地图辅助组"}
TABLE_HEADERS = (
    "平均下行速率（Mbit/s）", "平均三维 PEB（m）", "通定联合达标率（%）", "不可定位比例（%）",
    "最长连续定位未达标时长（s）", "任务用时（s）", "平均单机航程（m）",
)
PERCENT_FIELDS = {"joint_service_pass_rate", "localization_unavailable_rate"}
PAPER_STYLE = {
    "font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 7.6, "pdf.fonttype": 42, "axes.labelsize": 8,
    "axes.linewidth": 0.6, "legend.fontsize": 7.5, "xtick.labelsize": 7, "ytick.labelsize": 7,
}


def _values(row):
    return [None if row[key] is None else row[key] * (100 if key in PERCENT_FIELDS else 1) for key in FIELDS]


def export_tables(directory, archive, summary, by_task, records):
    directory.mkdir(parents=True, exist_ok=True)
    seeds = "、".join(map(str, archive.seeds))
    headers = ("测试任务", "组别", *TABLE_HEADERS)
    lines = [
        "# 通定服务地图消融性能",
        "",
        f"结果为种子 {seeds} 的配对均值。多布局测试集先在各布局内汇总任务，再按布局等权。",
        "",
        f"完整地图辅助组使用 {MAP_POLICY_LABEL} 的完整流程。服务特征置零组将候选通定服务特征置零。",
        "",
        "| " + " | ".join(headers) + " |",
        "|---|---|" + "---:|" * len(FIELDS),
    ]
    for label, groups in zip(CASE_LABELS, summary.values(), strict=True):
        for key, *_ in METHODS:
            cells = [f"{value:.2f}" if value is not None else "—" for value in _values(groups[key])]
            lines.append("| " + " | ".join((label, GROUP_LABELS[key], *cells)) + " |")
    limits = archive.config["fingerprint"]
    lines.extend([
        "",
        f"联合达标要求同一在途周期满足下行速率 ≥ {limits['required_rate_bps'] / 1e6:g} Mbit/s"
        f" 和三维 PEB ≤ {limits['required_peb_m']:g} m。",
        "平均 PEB 仅统计可定位样本，不可定位的周期计入联合未达标。"
        "最长连续定位未达标时长先按每次任务中最差无人机统计，再进行相同的汇总。",
    ])
    (directory / "performance_table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    csv_fields = [key.removesuffix("_rate") + "_pct" if key in PERCENT_FIELDS else key for key in FIELDS]
    with (directory / "per_run_metrics.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["seed", "layout", "task", "group", "group_label", *csv_fields, "planning_seconds"])
        for (seed, task), groups in records.items():
            layout = archive.tasks[task]["scene"]["layout_id"]
            for key, *_ in METHODS:
                row = groups[key]
                cells = [None if value is None else f"{value:.6f}" for value in _values(row)]
                writer.writerow([seed, layout, task, key, GROUP_LABELS[key], *cells, row.get("refinement_seconds", 0)])
    write_json(directory / "summary.json", {"seeds": list(archive.seeds), "groups": summary, "per_task": by_task})


def service_figure(summary, output):
    names = ("Held-out\nlayouts", "Crossing A", "Crossing B")
    panels = (("(a) Communication", "Mean rate (Mbit/s)", "mean_rate_mbps", 1),
              ("(b) Positioning", "Mean 3-D PEB (m)", "mean_finite_peb_m", 1),
              ("(c) Joint service", "Compliance (%)", "joint_service_pass_rate", 100))
    figure, axes = plt.subplots(1, 3, figsize=(DOUBLE_COLUMN, 2.58))
    ticks = np.arange(len(names))
    for ax, (title, ylabel, field, scale) in zip(axes, panels, strict=True):
        _paper_axis(ax, grid="y")
        ax.set(xlim=(-.52, 2.52), title=title, ylabel=ylabel, xticks=ticks, xticklabels=names)
        peak = 0
        for shift, (method, _, color, _) in zip((-.19, .19), METHODS, strict=True):
            elements = [groups[method][field] for groups in summary.values()]
            values = [value * scale if value is not None else 0 for value in elements]
            peak = max(peak, *values)
            bars = ax.bar(ticks + shift, values, .30, color=color, zorder=3)
            ax.bar_label(bars, labels=[f"{value:.2f}" if raw is not None else "–"
                                      for raw, value in zip(elements, values, strict=True)], padding=2, fontsize=6.1)
        ax.set_ylim(0, 114 if scale == 100 else max(1.23 * peak, 1))
    figure.legend(handles=[Patch(facecolor=color, label=label) for _, label, color, _ in METHODS],
                  loc="upper center", bbox_to_anchor=(.52, .989), ncol=2, frameon=False)
    figure.subplots_adjust(left=.09, right=.982, top=.755, bottom=.206, wspace=.43)
    _save(figure, output, "ablation_service_metrics")


def heldout_trajectories(archive, traces, output):
    count = len(archive.holdout)
    figure, axes = plt.subplots(count, 2, figsize=(DOUBLE_COLUMN, 2.16 * count),
                               subplot_kw={"projection": "3d", "computed_zorder": False}, squeeze=False)
    layouts, per_layout = {}, Counter()
    for task, row in zip(archive.holdout, axes, strict=True):
        config = archive.tasks[task]
        layout = config["scene"]["layout_id"]
        index = layouts.setdefault(layout, len(layouts) + 1)
        per_layout[layout] += 1
        for ax, (group, label, _, _) in zip(row, METHODS, strict=True):
            _draw_city(ax, config["scene"])
            ax.set(xlabel="$x$ (m)", ylabel="$y$ (m)", zlabel="$z$ (m)",
                   xticks=[0, 300, 600], yticks=[0, 300, 600], zticks=[0, 75, 150])
            ax.set_title(f"Layout {index}, task {per_layout[layout]} | {label}", y=.98, fontsize=7.7)
            ax.view_init(elev=30, azim=-58)
            ax.tick_params(labelsize=6, pad=-1)
            for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
                axis.labelpad = -1
                axis.label.set_fontsize(7)
            trace = traces[task][group]
            for agent, (uav, (color, _)) in enumerate(zip(config.tasks, UAV_STYLES, strict=True)):
                path = np.vstack((uav["start_m"], trace.position[trace.active[:, agent], agent]))
                ax.plot(*path.T, color=color, lw=1.25, zorder=5)
                ax.scatter(*path[0], marker="o", s=10, facecolor="white", edgecolor=color, zorder=6)
                ax.scatter(*path[-1], marker="*", s=20, facecolor=color, edgecolor="white", zorder=7)
    legend = [Line2D([], [], color=color, lw=1.25, label=f"UAV {i}") for i, (color, _) in enumerate(UAV_STYLES)]
    legend.extend([Line2D([], [], ls="none", color="#687680", marker="o", markerfacecolor="white", label="Start"),
                   Line2D([], [], ls="none", color="#687680", marker="*", label="Goal")])
    figure.legend(handles=legend, loc="upper center", bbox_to_anchor=(.52, .994), ncol=len(legend), frameon=False)
    figure.subplots_adjust(left=.028, right=.972, top=.966, bottom=.025, wspace=.04, hspace=.14)
    _save(figure, output, "ablation_heldout_trajectories", dpi=350)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--output", type=Path, default=Path("outputs/figure"))
    parser.add_argument("--tables", type=Path, help="Defaults to the archive directory")
    parser.add_argument("--seed", type=int, help="Trajectory illustration seed. Tables use all archived seeds.")
    args = parser.parse_args(argv)
    archive = AblationArchive(args.archive)
    figure_seed = archive.protocol["trajectory_figure_seed"] if args.seed is None else args.seed
    if figure_seed not in archive.seeds:
        parser.error("The requested trajectory seed is absent from the archive")
    archive.verify_hashes()
    records, traces = {}, {}
    for seed in archive.seeds:
        for task in archive.holdout + archive.crossing:
            records[seed, task], rows = archive.read_pair(seed, task)
            if seed == figure_seed:
                traces[task] = {group: FlightTrace.from_records(items) for group, items in rows.items()}
    summary, by_task = aggregate(archive, records)
    export_tables(args.tables or args.archive, archive, summary, by_task, records)
    args.output.mkdir(parents=True, exist_ok=True)
    with plt.rc_context(PAPER_STYLE):
        primary = archive.protocol["primary_trajectory_task"]
        trajectory_figure(archive.tasks[primary].parameters, METHODS, traces[primary], args.output,
                          name="ablation_crossing_a")
        for task in archive.crossing:
            if task != primary:
                trajectory_figure(archive.tasks[task].parameters, METHODS, traces[task], args.output,
                                  name="ablation_crossing_b")
        service_figure(summary, args.output)
        heldout_trajectories(archive, traces, args.output)
    print(f"Verified {len(records) * len(METHODS)} rollouts and exported paired ablation figures and tables.")


if __name__ == "__main__":
    main()
