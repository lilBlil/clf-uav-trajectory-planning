"""Export the fixed-trajectory synchronization residual sensitivity analysis."""

import argparse
import csv
import json
from pathlib import Path
from statistics import mean

from .plot_generalization import LABELS, STYLES
from .plot_paper import _paper_axis, _save, plt
from .records import write_json


FIELDS = ("peb_p95_m", "peb_service_pass_rate", "joint_service_pass_rate", "longest_peb_outage_s")


def _mean_field(rows, field):
    values = [row[field] for row in rows if row[field] is not None]
    return mean(values) if values else None


def summarize(scan):
    task_layouts = scan["layouts"]
    layouts = sorted(set(task_layouts.values()))
    by_rms_ns = {}
    for value, methods in scan["by_rms_ns"].items():
        summaries = {}
        for method, missions in methods.items():
            by_layout = {}
            for layout in layouts:
                rows = [row for name, row in missions.items() if task_layouts[name] == layout]
                by_layout[layout] = {field: _mean_field(rows, field) for field in FIELDS}
                by_layout[layout]["worst_peb_outage_s"] = max(row["longest_peb_outage_s"] for row in rows)
                by_layout[layout]["samples"] = sum(row["samples"] for row in rows)
            rows = list(by_layout.values())
            overall = {field: _mean_field(rows, field) for field in FIELDS}
            overall.update(worst_peb_outage_s=max(row["worst_peb_outage_s"] for row in rows),
                           samples=sum(row["samples"] for row in rows))
            summaries[method] = {"by_layout": by_layout, "equal_layout_mean": overall}
        by_rms_ns[value] = summaries
    return by_rms_ns


def _csv(path, header, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(rows)


def _table(directory, scan, summary):
    lines = ["# 固定轨迹同步残差敏感性", "",
             f"在 {len(set(scan['layouts'].values()))} 张城市布局的 {len(scan['layouts'])} 项任务上复算三种方法。"
             f"定位达标条件为三维 PEB ≤ {scan['positioning_threshold_m']:g} m。", "",
             "| 单站同步残差 RMS（ns） | 方法 | 三维 PEB 任务 P95 均值（m） | 定位达标率（%） | 平均任务最长连续定位中断（s） | 最坏单机连续定位中断（s） |",
             "|---:|---|---:|---:|---:|---:|"]
    for value, methods in summary.items():
        for method, label in LABELS.items():
            row = methods[method]["equal_layout_mean"]
            lines.append(f"| {value} | {label} | {row['peb_p95_m']:.2f} | {100 * row['peb_service_pass_rate']:.2f} | "
                         f"{row['longest_peb_outage_s']:.2f} | {row['worst_peb_outage_s']:.0f} |")
    lines += ["", "每项任务用在途机时样本计算 P95 和定位达标率，同一布局内任务等权，各布局再等权。"
              "任务最长连续定位中断取该任务三架无人机的最大值。轨迹和通信保持固定，连续通定可行图沿用原名义工况。",
              "", f"{scan['nominal_rms_ns']:g} ns 工况逐点复核归档 PEB，最大绝对差为 "
              f"{scan['nominal_max_abs_difference_m']:g} m。"]
    (directory / "sync_residual_comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _figure(directory, summary, threshold):
    settings = [int(value) for value in summary]
    with plt.rc_context({"font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
                         "font.size": 8, "pdf.fonttype": 42}):
        fig, axes = plt.subplots(1, 3, figsize=(7.6, 2.6))
        axes_spec = (("peb_p95_m", "Mean task PEB P95 (m)", 1),
                     ("peb_service_pass_rate", "Positioning compliance (%)", 100),
                     ("longest_peb_outage_s", "Mean longest outage (s)", 1))
        for axis, (field, units, scale) in zip(axes, axes_spec, strict=True):
            _paper_axis(axis)
            for (method, name, color, line), marker in zip(STYLES, ("o", "s", "^"), strict=True):
                values = [summary[str(value)][method]["equal_layout_mean"][field] * scale for value in settings]
                axis.plot(settings, values, color=color, ls=line, marker=marker, ms=3.2, lw=1.2, label=name)
            axis.set_xticks(settings)
            axis.set_xlabel("Synchronization residual RMS (ns)")
            axis.set_ylabel(units)
        axes[0].axhline(threshold, color="#687680", linewidth=0.7, linestyle=":")
        axes[0].annotate(f"{threshold:g} m threshold", (settings[-1], threshold), xytext=(-3, 3),
                         textcoords="offset points", ha="right", color="#52616e", fontsize=7)
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, ncol=len(STYLES), loc="upper center", frameon=False)
        fig.subplots_adjust(left=0.088, right=0.985, top=0.82, bottom=0.23, wspace=0.49)
        _save(fig, directory, "sync_residual_sensitivity", dpi=450)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="Output directory of the synchronization residual scan")
    parser.add_argument("--output", type=Path, help="Optional directory for the generated figures")
    args = parser.parse_args(argv)
    source = json.loads((args.run / "summary.json").read_text(encoding="utf-8"))
    scan = source["factors"]["sync-residual"]
    if scan["mode"] != "fixed_executed_positions":
        raise ValueError("The report requires the archived three-method fixed-trajectory scan")
    summary = summarize(scan)
    write_json(args.run / "layout_summary.json", summary)
    fields = FIELDS + ("worst_peb_outage_s", "samples")
    _csv(args.run / "per_layout.csv", ("rms_ns", "method", "layout", *fields),
         ((value, LABELS[method], layout, *(row[field] for field in fields))
          for value, methods in summary.items() for method, result in methods.items()
          for layout, row in result["by_layout"].items()))
    fields = FIELDS + ("samples", "finite_peb_samples")
    _csv(args.run / "per_task.csv", ("rms_ns", "method", "layout", "task", *fields),
         ((value, LABELS[method], scan["layouts"][task], task, *(row[field] for field in fields))
          for value, methods in scan["by_rms_ns"].items() for method, missions in methods.items()
          for task, row in missions.items()))
    _table(args.run, scan, summary)
    output = args.output or args.run
    output.mkdir(parents=True, exist_ok=True)
    _figure(output, summary, scan["positioning_threshold_m"])


if __name__ == "__main__":
    main()
