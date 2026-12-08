"""Audit station-count replays and regenerate the frozen case figure."""

import csv
import gzip
import json

import numpy as np

from cltraj.plot_generalization import LABELS, STYLES
from cltraj.plot_paper import _paper_axis, _save, plt
from cltraj.records import write_json
from cltraj.study import Study

from run_case import CACHE, COUNTS, MAPPO, METHOD_IDS, ROOT, archive_config, digest, read


FIGURES = ROOT.parents[1] / "figure"
FIGURE = "station_count_layout4_task3"


def audit(record, case, world, directory):
    trace = directory / "evaluation_steps.jsonl.gz"
    if record != read(directory / "metrics.json"):
        raise ValueError(f"Mismatch between task archive and metrics: {directory}")
    with gzip.open(trace, "rt", encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream]
    if (len(rows) != record["joint_steps"] or rows[-1]["terminated"] != record["all_arrived"]
            or [row["step"] for row in rows] != list(range(1, len(rows) + 1))):
        raise ValueError(f"Trace length or end state mismatch: {trace}")
    positions = np.array([[uav["start_m"] for uav in case.tasks], *(row["position_m"] for row in rows)])
    if record["all_arrived"]:
        np.testing.assert_array_equal(positions[-1], [uav["goal_m"] for uav in case.tasks])

    i, j = np.triu_indices(len(case.tasks), k=1)
    relative = positions[:, i] - positions[:, j]
    movement = np.diff(relative, axis=0)
    fraction = np.clip(-(relative[:-1] * movement).sum(axis=2) / np.maximum((movement ** 2).sum(axis=2), 1e-12), 0, 1)
    distance = np.linalg.norm(relative[:-1] + fraction[..., None] * movement, axis=2).min(axis=1)
    np.testing.assert_allclose(distance, [row["min_separation_m"] for row in rows])
    np.testing.assert_allclose(distance.min(), record["min_separation_m"])
    violations = int((distance < case["motion"]["min_separation_m"] - 1e-9).sum())

    active = np.asarray([row["active_before"] for row in rows])
    gains, los = world.radio.link_gains(positions[1:].reshape(-1, 3))
    n_sites = len(case.stations)
    rate_model = world.radio.service(gains.reshape(-1, len(case.tasks), n_sites), active).rate_bps
    peb_model = world.positioning.pebs(positions[1:].reshape(-1, 3), gains, los).reshape(active.shape)
    np.testing.assert_allclose(rate_model[active], np.array([row["rate_bps"] for row in rows])[active])
    np.testing.assert_allclose(np.where(np.isfinite(peb_model), peb_model, np.nan)[active],
                               np.array([row["peb_m"] for row in rows], dtype=float)[active], rtol=1e-8)
    rate_ok = rate_model >= case["fingerprint"]["required_rate_bps"]
    peb_ok = peb_model <= case["fingerprint"]["required_peb_m"]
    finite_peb = peb_model[active & np.isfinite(peb_model)]
    np.testing.assert_allclose([rate_model[active].mean() / 1e6, rate_ok[active].mean(), peb_ok[active].mean(),
                                (rate_ok & peb_ok)[active].mean(), (~np.isfinite(peb_model[active])).mean()],
                               [record["mean_rate_mbps"], record["rate_service_pass_rate"], record["peb_service_pass_rate"],
                                record["joint_service_pass_rate"], record["localization_unavailable_rate"]])
    if len(finite_peb):
        np.testing.assert_allclose([finite_peb.mean(), np.quantile(finite_peb, 0.95)],
                                   [record["mean_finite_peb_m"], record["peb_p95_m"]], rtol=1e-8)
    anchors = (los & (gains * world.radio.tx_w >= world.radio.threshold_w)).sum(axis=1)
    joint_missing = active & ~(rate_ok & peb_ok)
    streak = np.zeros(len(case.tasks), dtype=int)
    longest = 0
    for cycle_missing in joint_missing:
        streak = np.where(cycle_missing, streak + 1, 0)
        longest = max(longest, int(streak.max()))
    return {"safety_violation_cycles": violations, "effective_stations_mean": float(anchors[active.ravel()].mean()),
            "worst_uav_joint_outage_s": longest * case["timing"]["cycle_s"],
            "preflight_planning_s": record.get("refinement_seconds", record.get("initial_search_seconds", 0.0))}, positions


def make_figure(summary, destination):
    panels = (("mean_finite_peb_m", "Mean 3D PEB, finite samples (m)", False),
              ("peb_service_pass_rate", "Positioning compliance (PEB ≤ 50 m, %)", True),
              ("mean_rate_mbps", "Average downlink rate (Mbit/s)", False),
              ("joint_service_pass_rate", "Joint service compliance (%)", True))
    markers = {"counterfactual_mappo": "o", "murm_astar": "s", "geodesic": "^"}
    with plt.rc_context({"font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
                         "font.size": 8, "pdf.fonttype": 42}):
        fig, axes = plt.subplots(2, 2, figsize=(7.16, 4.1), sharex=True)
        for index, (ax, (field, label, percentage)) in enumerate(zip(axes.flat, panels, strict=True)):
            _paper_axis(ax, grid="y")
            for method, name, color, linestyle in STYLES:
                values = [row[field] for row in summary if row["method"] == method]
                if percentage:
                    values = np.asarray(values) * 100
                hollow = method == "murm_astar"
                ax.plot(COUNTS, values, label=name, color=color, linestyle=linestyle, marker=markers[method],
                        linewidth=1.35, markersize=4.8 if hollow else 3.8, markerfacecolor="none" if hollow else color)
            ax.set_title(f"({chr(97 + index)}) {label}", loc="left", pad=6)
            ax.set_xticks(COUNTS)
            ax.set_xlim(8, 16.4)
            ax.tick_params(labelbottom=True)
            if percentage:
                ax.set_ylim(top=100)
            if index >= 2:
                ax.set_xlabel("Number of ground stations")
        fig.legend(*axes.flat[0].get_legend_handles_labels(), ncol=3, loc="upper center", frameon=False)
        fig.subplots_adjust(top=0.83, bottom=0.13, left=0.10, right=0.97, wspace=0.26, hspace=0.46)
        destination.mkdir(parents=True, exist_ok=True)
        _save(fig, destination, FIGURE)


def report(results, figure_output=None):
    protocol = read(ROOT / "protocol.json")
    originals = read(results / "per_replay.json")
    refinement_path = results / "service-refinement"
    choices = read(refinement_path / "selection.json")
    expected_pairs = [(count, method) for count in COUNTS for method in METHOD_IDS]
    if [(row["station_count"], row["method"]) for row in originals] != expected_pairs or set(choices) != set(map(str, COUNTS)):
        raise ValueError("The case requires all nine original replays and three route selections")

    rows, greedy = [], None
    for count in COUNTS:
        config = archive_config(count)
        if len(config.stations) != count or config.continuous_service:
            raise ValueError(f"Expected {count} stations with the common geometry-only flight graph")
        study = Study(config, CACHE, results, test_only=True)
        case = dict(study.test)[protocol["task"]]
        world = study.worlds.get(case)
        for original in (row for row in originals if row["station_count"] == count):
            method = original["method"]
            directory = results / "trajectories" / str(count) / method
            choice = choices[str(count)]["selected"] if method == MAPPO else "original"
            row = original
            if choice != "original":
                directory = refinement_path / str(count) / choice
                row = read(directory / "metrics.json")
            if (row["station_count"], row["method"], row["task"]) != (count, method, protocol["task"]):
                raise ValueError(f"Unexpected station, method, or task for {directory}")
            quality, positions = audit(row, case, world, directory)
            if not row["all_arrived"] or quality["safety_violation_cycles"]:
                raise ValueError(f"The archived route did not arrive safely: {directory}")
            if method == "geodesic":
                if greedy is not None:
                    np.testing.assert_array_equal(positions, greedy)
                greedy = positions
            rows.append({**row, **quality, "planning_route": choice})

    output = figure_output or (FIGURES if results == ROOT else results)
    make_figure(rows, output)
    fields = ("station_count", "method", "mean_finite_peb_m", "peb_service_pass_rate", "mean_rate_mbps",
              "joint_service_pass_rate", "localization_availability", "all_arrived", "min_separation_m",
              "safety_violation_cycles", "planning_route")
    with (results / "per_station.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

    lines = ["# 布局 4 · 任务 3 的基站数量对比", "",
             "固定三机交叉任务、建筑布局、起终点和安全规则。采用 9、12、16 站嵌套布设。"
             "各档分别以种子 0 训练 8,192 个联合步，使用各档最后一次更新的检查点。"
             "该任务经探索性回放筛选，用于展示单个任务下的基站规模影响。", "",
             "Map-CF-MAPPO 在三档均用同一规则筛选原航线、服务代价细化航线和进一步做局部航点细化的航线。"
             "候选须通过安全、到达、任务时限、航程、速率及总代价检查，保持或提高定位可用率和定位达标率，并改善联合达标率。"
             "合格候选优先选联合达标率较高者，达标率持平时选平均 PEB 较低者。", "",
             "| 基站数 | 方法 | 平均 PEB（m） | 定位达标率（%） | 平均下行速率（Mbit/s） | 通定联合达标率（%） |",
             "|---:|---|---:|---:|---:|---:|"]
    for row in rows:
        lines.append(f"| {row['station_count']} | {LABELS[row['method']]} | {row['mean_finite_peb_m']:.2f} | "
                     f"{row['peb_service_pass_rate'] * 100:.2f} | {row['mean_rate_mbps']:.2f} | "
                     f"{row['joint_service_pass_rate'] * 100:.2f} |")
    lines.extend(("", "[逐档数据](per_station.csv) · [任务配置](task_suite.json) · [检查点与训练配置](protocol.json) · "
                       "[候选航线筛选记录](service-refinement/selection.json) · [原始航线指标](per_replay.json)"))
    if results == ROOT:
        lines.append(f"[四宫格对比图](../../figure/{FIGURE}.pdf)")
    (results / "comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    if results == ROOT:
        paths = [path for path in ROOT.rglob("*") if path.is_file() and path.name != "sha256.json"
                 and "__pycache__" not in path.parts]
        paths.extend(FIGURES / f"{FIGURE}.{extension}" for extension in ("pdf", "png"))
        write_json(ROOT / "sha256.json", {path.relative_to(ROOT.parents[1]).as_posix(): digest(path) for path in sorted(paths)})
    print(f"Audited all {len(rows)} replays", flush=True)
