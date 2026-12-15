"""Render city paths, service histories or map quality from a CL experiment."""

import argparse
import gzip
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib import font_manager, pyplot as plt, ticker
from matplotlib.lines import Line2D
import numpy as np


MAP_POLICY_LABEL = "Map-CF-MAPPO"
METHODS = (
    ("counterfactual_mappo", MAP_POLICY_LABEL, "#174fba", "-"),
    ("murm_astar", "MURM-A*（通定代价适配）", "#a34513", (0, (5, 2))),
    ("geodesic", "几何贪心", "#557561", ":"),
)
UAV_COLORS = ("#1d64b7", "#c04928", "#067b65")
INK = "#152b40"
MUTED = "#536776"


def _comparison_methods(names, *, refined_murm=False):
    return [(key, "MURM-A*（加强对照）" if refined_murm and key == "murm_astar" else name, color, style)
            for key, name, color, style in METHODS if key in names]


def read_comparison(directory):
    config_path = directory / "representative_config.json"
    if not config_path.is_file():
        config_path = directory / "effective_config.json"
    record = json.loads(config_path.read_text(encoding="utf-8"))
    summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
    if "representative_task" not in summary and "task" in summary:
        summary["representative_task"] = summary["task"]
    trace_dirs = summary.get("method_trace_dirs") or summary["trace_dirs"]
    method_keys = set(summary["methods"])
    if not {"counterfactual_mappo", "murm_astar"} <= method_keys or method_keys - {name for name, *_ in METHODS}:
        raise ValueError("Comparison plots require counterfactual MAPPO and MURM-A* results")
    logs = {}
    for key, *_ in _comparison_methods(method_keys):
        trace_dir = trace_dirs[key]
        with gzip.open(directory / trace_dir / "evaluation_steps.jsonl.gz", "rt", encoding="utf-8") as stream:
            rows = [json.loads(line) for line in stream]
        if len(rows) != summary["methods"][key]["joint_steps"]:
            raise ValueError(f"Incomplete evaluation trace for {key}")
        logs[key] = rows
    return record["parameters"], summary, logs


def _font():
    installed = {entry.name for entry in font_manager.fontManager.ttflist}
    for name in ("Microsoft YaHei", "Noto Sans CJK SC", "DengXian", "SimHei"):
        if name in installed:
            plt.rcParams["font.family"] = name
            plt.rcParams["axes.unicode_minus"] = False
            return
    raise RuntimeError("A Chinese font is required. Install Noto Sans CJK SC or Microsoft YaHei.")


def _draw_city(ax, scene, bounds=None):
    lo = np.asarray(scene["grid_origin_m"])
    hi = lo + scene["area_m"]
    if bounds is not None:
        lo, hi = bounds
    rows = scene["buildings"]
    if rows:
        size = np.array([row["size_m"] for row in rows])
        corner = np.array([row["center_m"] for row in rows]) - size / 2
        upper = np.minimum(corner + size, hi)
        corner = np.maximum(corner, lo)
        size = upper - corner
        visible = (size > 0).all(axis=1)
        if visible.any():
            ax.bar3d(*corner[visible].T, *size[visible].T, shade=True, color="#acbcc9", alpha=0.50,
                     edgecolor="#8fa5b7", linewidth=0.25, zorder=2)
    ax.set(xlim=(lo[0], hi[0]), ylim=(lo[1], hi[1]), zlim=(lo[2], hi[2]),
           xlabel="x (m)", ylabel="y (m)", zlabel="高度 (m)")
    ax.xaxis.set_major_locator(ticker.MaxNLocator(4))
    ax.yaxis.set_major_locator(ticker.MaxNLocator(4))
    ax.zaxis.set_major_locator(ticker.MaxNLocator(3))
    ax.set_box_aspect((1.0, 1.0, 0.32), zoom=0.95)
    ax.view_init(elev=28, azim=-61)
    ax.tick_params(labelsize=8, colors=MUTED, pad=0)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.label.set_color(INK)
        axis.pane.set_facecolor("#f3f7fa")
        axis.pane.set_edgecolor("#d1dce5")
        axis._axinfo["grid"]["color"] = "#e2eaf1"


def trajectory_plot(parameters, summary, logs, output):
    methods = _comparison_methods(logs, refined_murm=summary.get("murm_tail_selected", False))
    scene = parameters["scene"]
    tasks = sorted(scene["tasks"], key=lambda row: row["uav_id"])
    start = np.array([task["start_m"] for task in tasks])
    goals = np.array([task["goal_m"] for task in tasks])
    fig = plt.figure(figsize=(12.5, 5.5), facecolor="white")
    fig.suptitle("规划方法的三维城市轨迹", x=0.065, y=0.969, ha="left", color=INK, fontsize=23,
                 fontweight="bold")
    context = f"留出任务 {summary['representative_task']} · 种子 {summary['seed']} · 冻结策略确定性评估"
    fig.text(0.065, 0.910, context, color=MUTED, fontsize=11)
    for index, (key, name, _, _) in enumerate(methods):
        ax = fig.add_subplot(1, len(methods), index + 1, projection="3d", computed_zorder=False)
        _draw_city(ax, scene)
        rows = logs[key]
        result = summary["methods"][key]
        positions = np.array([start.tolist(), *[row["position_m"] for row in rows]])
        num_arrived = 0
        for agent, (goal, arrival) in enumerate(zip(goals, result["uav_completion_time_s"], strict=True)):
            color = UAV_COLORS[agent % len(UAV_COLORS)]
            if arrival is None:
                path = positions[:, agent]
            else:
                num_arrived += 1
                arrival_step = round(arrival / parameters["timing"]["cycle_s"])
                path = positions[:arrival_step + 1, agent]
            ax.plot(*path.T, color=color, lw=2.15, solid_capstyle="round", zorder=5)
            ax.scatter(*start[agent], marker="o", s=29, facecolor="white", edgecolor=color, linewidth=1.4,
                       depthshade=False, zorder=6)
            ax.scatter(*goal, marker="*", s=77, facecolor=color, edgecolor="white", linewidth=0.7,
                       depthshade=False, zorder=8)
            if arrival is None:
                ax.scatter(*path[-1], marker="X", s=40, facecolor=color, edgecolor="white", linewidth=0.55,
                           depthshade=False, zorder=7)
        status = f"{num_arrived}/{len(tasks)} 架到达 · {result['joint_steps']} 周期"
        if result["truncated"]:
            status += "（截断）"
        ax.set_title(f"{name}\n{status}", y=0.99, pad=2, fontsize=12, color=INK, linespacing=1.35)
    legend = [Line2D([], [], color=UAV_COLORS[i % len(UAV_COLORS)], lw=2.7, label=f"无人机 {i + 1}")
              for i in range(len(tasks))]
    legend += [
        Line2D([], [], color=MUTED, marker="o", markerfacecolor="white", linestyle="None", label="起点"),
        Line2D([], [], color=MUTED, marker="*", markersize=10, linestyle="None", label="目标"),
    ]
    if any(item["truncated"] for item in summary["methods"].values()):
        legend.append(Line2D([], [], color=MUTED, marker="X", linestyle="None", label="未到达时的实际终点"))
    fig.subplots_adjust(left=0.04, right=0.97, bottom=0.085, top=0.87, wspace=0.04, hspace=0.10)
    fig.legend(handles=legend, loc="lower center", bbox_to_anchor=(0.5, 0.029), ncol=len(legend),
               frameon=False, fontsize=10)
    fig.savefig(output, dpi=280)
    plt.close(fig)


def trajectory_detail(parameters, logs, output, *, refined_murm=False):
    methods = _comparison_methods(logs, refined_murm=refined_murm)
    scene = parameters["scene"]
    tasks = sorted(scene["tasks"], key=lambda item: item["uav_id"])
    count = len(tasks)
    fig = plt.figure(figsize=(4.4 * count, 5.4), facecolor="white")
    fig.suptitle("各无人机的局部轨迹对照", x=0.05, y=0.96, ha="left", color=INK, fontsize=22,
                 fontweight="bold")
    fig.text(0.05, 0.863, "每个子图叠加各方法的轨迹，线段重合表示经过相同位置。", fontsize=10, color=MUTED)
    for agent, task in enumerate(tasks):
        ax = fig.add_subplot(1, count, agent + 1, projection="3d", computed_zorder=False)
        start = np.asarray(task["start_m"])
        goal = np.asarray(task["goal_m"])
        paths = [np.array([start, *[row["position_m"][agent] for row in logs[key]
                                    if row["active_before"][agent]]]) for key, *_ in methods]
        points = np.vstack([*paths, goal])
        origin = np.asarray(scene["grid_origin_m"])
        end = origin + scene["area_m"]
        lo = np.maximum(origin, points.min(axis=0) - [12, 12, 25])
        hi = np.minimum(end, points.max(axis=0) + [12, 12, 13])
        _draw_city(ax, scene, (lo, hi))
        if agent:
            ax.set_zlabel("")
        ax.set_box_aspect((1.0, 1.0, 0.50), zoom=0.90)
        for rank, ((_, _, color, style), path) in enumerate(zip(methods, paths, strict=True)):
            ax.plot(*path.T, color=color, linestyle=style, linewidth=2.8 - 0.43 * rank, zorder=5 + rank)
        ax.scatter(*start, facecolor="white", edgecolor=INK, s=35, linewidth=1.2, depthshade=False, zorder=10)
        ax.scatter(*goal, color=INK, marker="*", edgecolor="white", s=75, linewidth=0.7,
                   depthshade=False, zorder=10)
        ax.set_title(f"无人机 {agent + 1}", y=0.93, color=INK, fontsize=12)
    handles = [Line2D([], [], color=color, ls=style, lw=2, label=name) for _, name, color, style in methods]
    handles += [Line2D([], [], color=INK, marker="o", markerfacecolor="white", ls="None", label="起点"),
                Line2D([], [], color=INK, marker="*", ls="None", label="目标")]
    fig.subplots_adjust(left=0.02, right=0.98, bottom=0.10, top=0.82, wspace=0.17)
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.024),
               ncol=len(handles), frameon=False, fontsize=9)
    fig.savefig(output, dpi=280)
    plt.close(fig)


def _style_axis(axis):
    axis.grid(color="#e2e9ef", linewidth=0.65)
    axis.set_axisbelow(True)
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    for side in ("left", "bottom"):
        axis.spines[side].set_color("#a8b8c2")
    axis.tick_params(axis="both", colors=MUTED, labelsize=8, length=3)


def _outage_bands(axis, time, unavailable, line, color, cycle):
    edges = np.flatnonzero(np.diff(np.r_[False, unavailable, False]))
    if edges.size:
        left = time[edges[::2]] - cycle
        right = time[edges[1::2] - 1]
        axis.hlines(np.full(len(left), line), left, right, colors=color, linewidth=2.8)


def service_plot(parameters, summary, logs, output):
    methods = _comparison_methods(logs, refined_murm=summary.get("murm_tail_selected", False))
    cycle = parameters["timing"]["cycle_s"]
    agent_count = parameters["scene"]["uav_count"]
    max_time = max(item["observed_time_s"] for item in summary["methods"].values())
    limits = parameters["fingerprint"]
    fig, axes = plt.subplots(3, agent_count, sharex=True, sharey="row", squeeze=False, figsize=(14.4, 7.4),
                             gridspec_kw={"height_ratios": (1, 1, 0.29)}, facecolor="white")
    fig.suptitle("规划方法的沿途通信与定位服务", x=0.062, y=0.97, ha="left", color=INK, fontsize=23,
                 fontweight="bold")
    legend = [Line2D([], [], color=color, ls=style, lw=2, label=name)
              for _, name, color, style in methods]
    fig.legend(handles=legend, loc="upper left", bbox_to_anchor=(0.058, 0.919), ncol=len(legend),
               frameon=False, handlelength=2.9, columnspacing=2.3, fontsize=10)
    for agent, column in enumerate(axes.T):
        rate_ax, peb_ax, outage_ax = column
        rate_ax.set_title(f"无人机 {agent + 1}", color=INK, fontsize=12, pad=8)
        for axis in column:
            _style_axis(axis)
        rate_ax.axhline(limits["required_rate_bps"] / 1e6, color="#8794a0", lw=0.9, ls=":")
        peb_ax.axhline(limits["required_peb_m"], color="#8794a0", lw=0.9, ls=":")
        peb_ax.set_yscale("log")
        has_peb = False
        all_cycles_pass = True
        for method_index, (key, _, color, style) in enumerate(methods):
            rows = [row for row in logs[key] if row["active_before"][agent]]
            time = np.array([row["step"] * cycle for row in rows])
            rate = np.array([row["rate_bps"][agent] / 1e6 for row in rows])
            peb = np.array([row["peb_m"][agent] for row in rows], dtype=float)
            rate_ax.plot(time, rate, color=color, ls=style, lw=1.25, alpha=0.93)
            peb_ax.plot(time, peb, color=color, ls=style, lw=1.22, alpha=0.92)
            if len(peb):
                finite = np.isfinite(peb)
                has_peb |= bool(finite.any())
                all_cycles_pass &= bool(np.all(finite & (peb <= limits["required_peb_m"])
                                               & (rate >= limits["required_rate_bps"] / 1e6)))
                isolated = finite & ~np.r_[False, finite[:-1]] & ~np.r_[finite[1:], False]
                peb_ax.scatter(time[isolated], peb[isolated], color=color, s=7, zorder=4)
            _outage_bands(outage_ax, time, np.isnan(peb), len(methods) - 1 - method_index, color, cycle)
            arrival = summary["methods"][key]["uav_completion_time_s"][agent]
            if arrival is not None:
                rate_ax.axvline(arrival, color=color, lw=0.8, ls=":", alpha=0.65)
                peb_ax.axvline(arrival, color=color, lw=0.8, ls=":", alpha=0.65)
            elif rows:
                rate_ax.plot(time[-1], rate[-1], color=color, marker="x", markersize=5, linestyle="None")
                if np.isfinite(peb[-1]):
                    peb_ax.plot(time[-1], peb[-1], color=color, marker="x", markersize=5, linestyle="None")
        if not has_peb:
            peb_ax.text(0.5, 0.54, "全程定位不可用", transform=peb_ax.transAxes,
                        ha="center", color=MUTED, fontsize=9)
        elif all_cycles_pass:
            outage_ax.text(0.5, 0.50, "各方法全程通定达标", transform=outage_ax.transAxes,
                           ha="center", va="center", color=MUTED, fontsize=9)
        outage_ax.set(yticks=[], ylim=(-0.65, len(methods) - 0.35), xlim=(0, max_time * 1.025),
                      xlabel="任务时间 (s)")
        outage_ax.xaxis.set_major_locator(ticker.MaxNLocator(5))
    axes[0, 0].set_ylim(bottom=0)
    axes[0, 0].set_ylabel("周期平均速率 (Mbit/s)", color=INK)
    axes[1, 0].set_ylabel("位置误差下界 (m)", color=INK)
    axes[2, 0].set_ylabel("定位不可用", color=INK)
    fig.subplots_adjust(left=0.071, right=0.983, bottom=0.155, top=0.821, wspace=0.11, hspace=0.22)
    fig.text(0.071, 0.061, "灰色点线为服务门限。定位不可用时曲线留空，底部色带对应图例顺序。× 标记未到达时的评估终点。",
             color=MUTED, fontsize=9.5)
    fig.savefig(output, dpi=280)
    plt.close(fig)


def paper_comparison(parameters, summary, logs, output):
    methods = _comparison_methods(logs, refined_murm=summary.get("murm_tail_selected", False))
    tasks = sorted(parameters["scene"]["tasks"], key=lambda row: row["uav_id"])
    cycle = parameters["timing"]["cycle_s"]
    limits = parameters["fingerprint"]
    fig = plt.figure(figsize=(14, 6), facecolor="white", layout="constrained")
    grid = fig.add_gridspec(2, 2, width_ratios=(1, 1.25))
    city = fig.add_subplot(grid[:, 0], projection="3d", computed_zorder=False)
    rate_axis = fig.add_subplot(grid[0, 1])
    peb_axis = fig.add_subplot(grid[1, 1], sharex=rate_axis)
    _draw_city(city, parameters["scene"])
    for method, _, _, style in methods:
        for agent, task in enumerate(tasks):
            color = UAV_COLORS[agent % len(UAV_COLORS)]
            rows = [row for row in logs[method] if row["active_before"][agent]]
            path = np.asarray([task["start_m"], *[row["position_m"][agent] for row in rows]])
            city.plot(*path.T, color=color, ls=style, lw=1.6, zorder=4)
            city.scatter(*task["start_m"], color=color, marker="o", s=18, zorder=5)
            city.scatter(*task["goal_m"], color=color, marker="*", s=40, zorder=5)
            times = [row["step"] * cycle for row in rows]
            rate = np.asarray([row["rate_bps"][agent] for row in rows]) / 1e6
            peb = np.asarray([row["peb_m"][agent] for row in rows], dtype=float)
            rate_axis.plot(times, rate, color=color, ls=style, lw=1.3)
            peb_axis.plot(times, peb, color=color, ls=style, lw=1.3)
            if rows and summary["methods"][method]["uav_completion_time_s"][agent] is not None:
                rate_axis.scatter(times[-1], rate[-1], color=color, marker="o", s=14)
                if np.isfinite(peb[-1]):
                    peb_axis.scatter(times[-1], peb[-1], color=color, marker="o", s=14)
    for axis, limit in ((rate_axis, limits["required_rate_bps"] / 1e6), (peb_axis, limits["required_peb_m"])):
        _style_axis(axis)
        axis.axhline(limit, color=MUTED, lw=0.9, ls=":")
    city.set_title("(a) 三维轨迹")
    rate_axis.set(title="(b) 通信速率", ylabel="周期平均速率 (Mbit/s)")
    peb_axis.set(title="(c) 定位性能", ylabel="PEB (m)", xlabel="任务时间 (s)", yscale="log")
    handles = [Line2D([], [], color=INK, ls=style, label=name) for _, name, _, style in methods]
    handles.extend(Line2D([], [], color=UAV_COLORS[i % len(UAV_COLORS)], label=f"无人机 {i + 1}")
                   for i in range(len(tasks)))
    rate_axis.legend(handles=handles, fontsize=8, ncol=2, loc="best", frameon=False)
    fig.savefig(output, dpi=280)
    plt.close(fig)


def quality_plot(reports, output):
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3), layout="constrained")
    spatial_ax, preview_ax = axes
    peb_axis = spatial_ax.twinx()
    open_groups = ("open", "shadow_boundary")
    load_groups = ("others_unchanged", "association_join", "association_leave", "association_switch")

    def map_mean(kind, group, metric):
        values = [result[kind][group].get(metric) for result in reports.values()]
        valid = [value for value in values if value is not None]
        return float(np.mean(valid)) if valid else np.nan

    for offset, metric, axis, color, label in (
        (-0.17, "rate_mae_mbps", spatial_ax, "#174fba", "通信速率"),
        (0.17, "peb_mae_on_jointly_finite_samples_m", peb_axis, "#a34513", "PEB"),
    ):
        axis.bar(np.arange(2) + offset, [map_mean("voxel_representation", g, metric) for g in open_groups],
                 width=0.34, color=color, label=label)
    for offset, metric, color, label in (
        (-0.17, "static_rate_mae_mbps", "#a34513", "固定负载"),
        (0.17, "online_rate_mae_mbps", "#174fba", "当前负载"),
    ):
        preview_ax.bar(np.arange(4) + offset, [map_mean("load_aware_preview", g, metric) for g in load_groups],
                       width=0.34, color=color, label=label)
    spatial_ax.set(xticks=range(2), xticklabels=("开阔区", "遮挡边界"), ylabel="速率 MAE (Mbit/s)",
                   title="(a) 体素空间表征误差")
    peb_axis.set_ylabel("PEB MAE (m)", color="#a34513")
    preview_ax.set(xticks=range(4), xticklabels=("关联不变", "接入", "退出", "换站"), ylabel="速率 MAE (Mbit/s)",
                   title="(b) 负载预览误差")
    preview_ax.legend(frameon=False)
    fig.savefig(output, dpi=280)
    plt.close(fig)


def resolution_plot(report, output):
    edges = report["voxel_edges_m"]
    data = [report["pooled_resolutions"][str(edge)] for edge in edges]
    x = np.arange(len(edges))
    fig, axes = plt.subplots(1, 3, figsize=(max(11.5, 2.25 * len(edges)), 3.8), layout="constrained")
    for axis, metric, title in zip(axes[:2], ("false_pass_rate", "missed_pass_rate"),
                                   ("(a) 通定误判达标率", "(b) 通定漏判达标率"), strict=True):
        for offset, region, label, color in (
            (-0.17, "open", "开阔区", "#174fba"), (0.17, "shadow_boundary", "遮挡边界", "#a34513"),
        ):
            values = np.asarray([row["regions"][region]["joint"][metric] for row in data], dtype=float) * 100
            bars = axis.bar(x + offset, values, width=0.32, color=color, label=label)
            axis.bar_label(bars, labels=[f"{value:.1f}" if np.isfinite(value) else "–" for value in values],
                           padding=3, fontsize=8)
        axis.set(title=title, ylabel="比例 (%)")
    rate_axis_max = max(1, *(axis.get_ylim()[1] * 1.18 for axis in axes[:2]))
    for axis in axes[:2]:
        axis.set_ylim(0, rate_axis_max)
    axes[0].legend(frameon=False)
    times = [row["mean_build_seconds"] for row in data]
    axes[2].plot(x, times, "o-", color="#067b65")
    for position, elapsed in zip(x, times, strict=True):
        axes[2].annotate(f"{elapsed:.2f}", (position, elapsed), xytext=(0, 7), textcoords="offset points",
                         ha="center", fontsize=9)
    axes[2].set(title="(c) 平均离线建图耗时", ylabel="耗时 (s，对数刻度)", yscale="log")
    axes[2].margins(y=0.20)
    for axis in axes:
        _style_axis(axis)
        axis.set(xticks=x, xticklabels=[f"{edge:g}" for edge in edges], xlabel="体素边长 (m)")
    fig.savefig(output, dpi=280)
    plt.close(fig)


def metrics_plot(summary, output):
    methods = _comparison_methods(summary["methods"], refined_murm=summary.get("murm_tail_selected", False))
    fields = (("mean_rate_mbps", "平均下行吞吐率（Mbit/s）"), ("peb_p95_m", "PEB P95（m）"),
              ("mean_finite_peb_m", "平均 PEB（m）"), ("mean_uav_path_length_m", "单机平均航程（m）"))
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 6.7), layout="constrained")
    fig.suptitle("跨城任务性能对比", color=INK, fontsize=20, fontweight="bold")
    for axis, (field, title) in zip(axes.flat, fields, strict=True):
        values = [summary["methods"][key][field] for key, *_ in methods]
        colors = [color for _, _, color, _ in methods]
        bars = axis.barh([name for _, name, _, _ in methods],
                         [value if value is not None else 0 for value in values], color=colors, height=0.52)
        axis.bar_label(bars, labels=[f"{value:.2f}" if value is not None else "–" for value in values], padding=3)
        axis.invert_yaxis()
        axis.margins(x=0.18)
        axis.set_title(title, loc="left", color=INK)
        _style_axis(axis)
        axis.grid(False, axis="y")
    fig.savefig(output, dpi=280)
    plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="Output directory of a CL experiment")
    parser.add_argument("--output", type=Path, help="Optional directory for the generated figures")
    args = parser.parse_args(argv)
    _font()
    report = json.loads((args.run / "summary.json").read_text(encoding="utf-8"))
    output = args.output or args.run
    output.mkdir(parents=True, exist_ok=True)
    if report.get("phase") == "fingerprint-quality":
        quality_plot(report["maps"], output / "fingerprint-quality.png")
        return
    if report.get("phase") == "fingerprint-resolution":
        resolution_plot(report, output / "fingerprint-resolution.png")
        return
    parameters, summary, logs = read_comparison(args.run)
    trajectory_plot(parameters, summary, logs, output / "trajectory-comparison-3d.png")
    trajectory_detail(parameters, logs, output / "trajectory-detail.png",
                      refined_murm=summary.get("murm_tail_selected", False))
    service_plot(parameters, summary, logs, output / "service-comparison.png")
    paper_comparison(parameters, summary, logs, output / "paper-comparison.png")
    if report.get("phase") == "city-crossing":
        metrics_plot(summary, output / "metrics-comparison.png")


if __name__ == "__main__":
    main()
