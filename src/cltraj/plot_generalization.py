"""Verify the frozen cross-layout comparison and regenerate its tables and figures."""

import argparse
import csv
import gzip
from hashlib import file_digest
import json
from pathlib import Path

import numpy as np

from .ablation import _verify_trace
from .config import Config
from .plot_comparison import MAP_POLICY_LABEL
from .plot_paper import FlightTrace, _paper_axis, _save, plt, trajectory_figure
from .study import summarize
from .tasks import task_splits


STYLES = (("counterfactual_mappo", MAP_POLICY_LABEL, "#1b57a0", "-"),
          ("murm_astar", "MURM", "#a84b19", "--"),
          ("geodesic", "Geometric greedy", "#576b57", ":"))
LABELS = {"counterfactual_mappo": MAP_POLICY_LABEL, "murm_astar": "MURM", "geodesic": "几何贪心"}
FIELDS = ("mean_rate_mbps", "peb_p95_m", "joint_service_pass_rate", "mean_uav_path_length_m")
CSV_FIELDS = ("all_arrived", "joint_steps", "mean_rate_mbps", "rate_p05_mbps", "peb_p95_m", "joint_service_pass_rate",
              "mean_uav_path_length_m", "min_separation_m", "p95_decision_seconds", "initial_search_success",
              "search_fallback_steps")


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def _read_verified_trace(path, config, result):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream]
    _verify_trace(config, result, rows)
    trace = FlightTrace.from_records(rows)
    finite = trace.finite_peb
    np.testing.assert_allclose(np.quantile(trace.rate[trace.active], 0.05), result["rate_p05_mbps"])
    if finite.size:
        np.testing.assert_allclose(np.quantile(finite, 0.95), result["peb_p95_m"])
    np.testing.assert_allclose(min(row["min_separation_m"] for row in rows), result["min_separation_m"])
    return trace


def _format(value):
    return "—" if value is None else f"{value:.2f}"


def _table(path, stats, groups, layout_count, task_count, seed, update):
    lines = ["# 跨布局主对比", "", f"{layout_count} 张布局，{task_count} 项三机任务，种子 {seed} 的第 {update} 次更新检查点。",
             "", "| 布局 | 方法 | 全员到达 | 平均下行速率（Mbit/s） | 三维 PEB 任务 P95 均值（m） | 联合达标率（%） | 平均单机航程（m） | 最小连续机间距（m） |",
             "|---|---|---:|---:|---:|---:|---:|---:|"]
    for name, layouts in groups.items():
        for method, label in LABELS.items():
            rows = [stats[method]["by_map"][layout] for layout in layouts]
            total = sum(row["tasks"] for row in rows)
            arrived = total - sum(row["failed_tasks"] for row in rows)
            minimum = min(row["worst_min_separation_m"] for row in rows)
            values = {}
            for field in FIELDS:
                valid = [row[field] for row in rows if row[field] is not None]
                values[field] = float(np.mean(valid)) if valid else None
            lines.append(f"| {name} | {label} | {arrived}/{total} | {_format(values['mean_rate_mbps'])} | "
                         f"{_format(values['peb_p95_m'])} | {_format(100 * values['joint_service_pass_rate'])} | "
                         f"{_format(values['mean_uav_path_length_m'])} | {_format(minimum)} |")
    lines += ["", "任务内按在途机时采样，同一布局内等权平均任务，再按布局等权汇总。"
              "PEB P95 使用各任务的有限样本单独计算，再进行汇总。最小连续机间距使用组内最差值。",
              "", "各方法共用连续通定可行图、任务期限、服务模型和安全规则。联合达标条件为速率 ≥ 1 Mbit/s，三维 PEB ≤ 50 m。",
              "", f"已从 {task_count * len(LABELS)} 条原始逐周期轨迹复核到达、速率、定位及安全统计。"]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _performance_figure(output, stem, stats, layouts):
    figure, axes = plt.subplots(1, 3, figsize=(7.5, 2.45))
    spots = np.arange(len(layouts))
    spacing = 0.75 / len(STYLES)
    for axis, (field, label) in zip(axes, (("mean_rate_mbps", "Mean rate (Mbit/s)"),
                                         ("peb_p95_m", "Mean task PEB P95 (m)"),
                                         ("mean_uav_path_length_m", "Mean path length (m)")), strict=True):
        _paper_axis(axis, grid="y")
        for index, (method, name, color, _) in enumerate(STYLES):
            values = [stats[method]["by_map"][layout][field] for layout in layouts]
            offset = (index - (len(STYLES) - 1) / 2) * spacing
            axis.bar(spots + offset, values, width=spacing * 0.9, color=color, label=name)
        axis.set_xticks(spots, [layout.rsplit("-", 1)[1] for layout in layouts])
        axis.set_xlabel("Test layout")
        axis.set_ylabel(label)
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="upper center", ncol=len(STYLES), frameon=False)
    figure.subplots_adjust(left=0.11, right=0.988, top=0.82, bottom=0.20, wspace=0.55)
    _save(figure, output, stem + "_layout_performance", dpi=450)


def export_stage(directory, output, tables):
    saved = _read(directory / "effective_config.json")
    summary = _read(directory / "summary.json")
    config = Config(saved["parameters"], saved["experiment"], directory / "effective_config.json")
    _, _, cases, representative = task_splits(config, test_only=True)
    source = summary["all_tasks"]
    fresh = _read(directory / "preflight.json").get("new_layouts", [])
    if set(source) != set(LABELS) or summary["representative_task"] != representative:
        raise ValueError(f"The methods or tasks in {directory.name} differ from the archived protocol")
    example = next((name for name, case in cases if fresh and case["scene"]["layout_id"] == fresh[0]), representative)
    layouts = sorted({case["scene"]["layout_id"] for _, case in cases})
    traces = {}
    records = []
    for name, case in cases:
        for method, label in LABELS.items():
            result = source[method]["test_results"][name]
            trace_dir = directory / summary["method_trace_dirs"][method]
            if name != representative:
                trace_dir = trace_dir / "tasks" / name
            trace = _read_verified_trace(trace_dir / "evaluation_steps.jsonl.gz", case, result)
            if name == example:
                traces[method] = trace
            records.append((case["scene"]["layout_id"], name, label, *(result.get(key) for key in CSV_FIELDS)))
    stats = {method: summarize(data["test_results"], cases) for method, data in source.items()}
    for method, results in stats.items():
        if results != source[method]["test_statistics"]:
            raise ValueError(f"Unexpected aggregate values for {method} in {directory.name}")
    tables.mkdir(parents=True, exist_ok=True)
    with (tables / "per_task.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow(("layout", "task", "method", *CSV_FIELDS))
        writer.writerows(records)
    groups = {layout: [layout] for layout in layouts}
    groups["总体（布局等权）"] = layouts
    if fresh:
        groups["新增布局（布局等权）"] = fresh
    _table(tables / "layout_comparison.md", stats, groups, len(layouts), len(cases), summary["seed"],
           summary["checkpoint_training"]["update"])
    stem = f"generalization_{directory.name}"
    with plt.rc_context({"font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
                         "font.size": 8, "pdf.fonttype": 42}):
        _performance_figure(output, stem, stats, layouts)
        trajectory_figure(dict(cases)[example].parameters, STYLES, traces, output, name=stem + "_trajectories")
    print(f"Verified {len(records)} rollouts for {directory.name} and regenerated the tables and figures.")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="Cross-layout archive directory")
    parser.add_argument("--output", type=Path, required=True, help="Directory for regenerated figures")
    parser.add_argument("--tables-output", type=Path, help="Optional separate directory for regenerated tables")
    args = parser.parse_args(argv)
    manifest = _read(args.archive / "sha256.json")
    for name, expected in manifest.items():
        if _digest(args.archive / name) != expected:
            raise ValueError(f"Archived file failed checksum verification: {name}")
    protocol = _read(args.archive / "protocol.json")
    checkpoint = protocol["checkpoint"]
    if _digest(args.archive / checkpoint["path"]) != checkpoint["sha256"]:
        raise ValueError("The archived comparison checkpoint failed checksum verification")
    args.output.mkdir(parents=True, exist_ok=True)
    for stage in protocol["stages"]:
        directory = args.archive / stage
        tables = args.tables_output / stage if args.tables_output else directory
        export_stage(directory, args.output, tables)


if __name__ == "__main__":
    main()
