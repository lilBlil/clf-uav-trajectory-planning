"""Export paper figures from a saved three-method city-crossing comparison."""

import argparse
from dataclasses import dataclass
from pathlib import Path

from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np

from .plot_comparison import MAP_POLICY_LABEL, _draw_city, plt, read_comparison


METHODS = (
    ("geodesic", "Geometric greedy", "#576b57", ":"),
    ("murm_astar", "MURM-A*", "#a84b19", "--"),
    ("counterfactual_mappo", MAP_POLICY_LABEL, "#1b57a0", "-"),
)
UAV_STYLES = (("#1b57a0", "-"), ("#a84b19", "--"), ("#087963", "-."))
LIMIT = "#687680"
DOUBLE_COLUMN = 7.16
SINGLE_COLUMN = 3.46


@dataclass(frozen=True)
class FlightTrace:
    step: np.ndarray
    active: np.ndarray
    position: np.ndarray
    rate: np.ndarray
    peb: np.ndarray

    @classmethod
    def from_records(cls, rows):
        return cls(np.asarray([row["step"] for row in rows]),
                   np.asarray([row["active_before"] for row in rows], dtype=bool),
                   np.asarray([row["position_m"] for row in rows], dtype=float),
                   np.asarray([row["rate_bps"] for row in rows], dtype=float) / 1e6,
                   np.asarray([row["peb_m"] for row in rows], dtype=float))

    @property
    def finite_peb(self):
        return self.peb[self.active & np.isfinite(self.peb)]


def _paper_axis(axis, *, grid="both"):
    axis.spines[["right", "top"]].set_visible(False)
    axis.spines[["left", "bottom"]].set_linewidth(0.55)
    axis.tick_params(direction="out", length=2.5, width=0.55)
    axis.set_axisbelow(True)
    axis.grid(axis=grid, color="#dfe3e6", linewidth=0.45)


def _save(fig, output, name, *, dpi=600):
    fig.savefig(output / f"{name}.pdf", facecolor="white", metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(output / f"{name}.png", dpi=dpi, facecolor="white")
    plt.close(fig)


def trajectory_figure(parameters, methods, traces, output, *, name="fig1_trajectories"):
    tasks = sorted(parameters["scene"]["tasks"], key=lambda task: task["uav_id"])
    horizon = max(trace.step[-1] for trace in traces.values())
    height_min = parameters["scene"]["flight_height_min_m"]
    height_max = parameters["scene"]["flight_height_max_m"]
    fig = plt.figure(figsize=(DOUBLE_COLUMN, 3.82))
    grid = fig.add_gridspec(2, len(methods), height_ratios=(2.05, 1.0),
                           left=0.084, right=0.966, bottom=0.205, top=0.925, hspace=0.22, wspace=0.30)
    reference_axis = None
    for column, (key, label, _, _) in enumerate(methods):
        city = fig.add_subplot(grid[0, column], projection="3d", computed_zorder=False)
        height = fig.add_subplot(grid[1, column], sharey=reference_axis)
        reference_axis = height if reference_axis is None else reference_axis
        _draw_city(city, parameters["scene"])
        city.set_title(f"({chr(97 + column)}) {label}", y=1.03, pad=0, fontsize=7.4)
        city.set(xlabel=r"$x$ (m)", ylabel=r"$y$ (m)", zlabel=r"$z$ (m)" if column == 0 else "")
        city.set_xticks([0, 300, 600])
        city.set_yticks([0, 300, 600])
        city.set_zticks([0, 75, 150])
        city.view_init(elev=33, azim=-58)
        city.set_box_aspect((1, 1, 0.39), zoom=0.90)
        city.tick_params(labelsize=6.1, pad=-1)
        for axis in (city.xaxis, city.yaxis, city.zaxis):
            axis.labelpad = -1
            axis.label.set_fontsize(7)
            axis.pane.set_facecolor("#f6f7f8")
        _paper_axis(height)
        height.axhline(height_max, color=LIMIT, ls="--", lw=0.55)
        height.set(xlim=(0, horizon + 2), ylim=(height_min, height_max + 3),
                   xticks=(0, 40, 80, 120), yticks=(60, 80, 100, 120))
        if column == 0:
            height.set_ylabel("Altitude (m)")
        else:
            height.tick_params(labelleft=False)
        trace = traces[key]
        for agent, task in enumerate(tasks):
            active = trace.active[:, agent]
            path = np.vstack((task["start_m"], trace.position[active, agent]))
            color, style = UAV_STYLES[agent]
            city.plot(*path.T, color=color, lw=1.25, zorder=5)
            city.scatter(*task["start_m"], marker="o", s=12, facecolor="white", edgecolor=color,
                         linewidth=0.7, depthshade=False, zorder=6)
            city.scatter(*task["goal_m"], marker="*", s=28, facecolor=color, edgecolor="white",
                         linewidth=0.45, depthshade=False, zorder=7)
            height.plot(np.r_[0, trace.step[active]], path[:, 2], color=color, ls=style, lw=0.85)
    legend = [Line2D([], [], color=color, ls=style, lw=1.25, label=f"UAV {task['uav_id']}")
              for task, (color, style) in zip(tasks, UAV_STYLES, strict=True)]
    legend += [Line2D([], [], color=LIMIT, marker="o", markerfacecolor="white", ms=4, ls="none", label="Start"),
               Line2D([], [], color=LIMIT, marker="*", ms=6, ls="none", label="Goal"),
               Line2D([], [], color=LIMIT, ls="--", lw=0.55, label="Altitude limit")]
    fig.supxlabel("Decision cycle", y=0.106, fontsize=8)
    fig.legend(handles=legend, loc="lower center", bbox_to_anchor=(0.50, 0.032),
               ncol=len(legend), frameon=False, handlelength=2.0, columnspacing=1.5)
    _save(fig, output, name)


def service_figure(parameters, methods, traces, output):
    tasks = sorted(parameters["scene"]["tasks"], key=lambda task: task["uav_id"])
    cycle = parameters["timing"]["cycle_s"]
    rate_limit = parameters["fingerprint"]["required_rate_bps"] / 1e6
    peb_limit = parameters["fingerprint"]["required_peb_m"]
    duration = max(trace.step[-1] for trace in traces.values()) * cycle
    max_rate = max(trace.rate[trace.active].max() for trace in traces.values())
    max_peb = max(trace.finite_peb.max() for trace in traces.values())
    fig, axes = plt.subplots(2, len(tasks), sharex=True, sharey="row", figsize=(DOUBLE_COLUMN, 3.10))
    for agent, (rate_ax, peb_ax) in enumerate(axes.T):
        rate_ax.set_title(f"({chr(97 + agent)}) UAV {tasks[agent]['uav_id']}", fontsize=8)
        for axis, threshold in ((rate_ax, rate_limit), (peb_ax, peb_limit)):
            _paper_axis(axis)
            axis.axhline(threshold, color=LIMIT, lw=0.65, ls=(0, (4, 2)))
            axis.set_xlim(0, duration * 1.025)
        for key, _, color, style in methods:
            trace = traces[key]
            active = trace.active[:, agent]
            time = trace.step[active] * cycle
            rate_ax.plot(time, trace.rate[active, agent], color=color, ls=style, lw=0.85)
            peb_ax.plot(time, trace.peb[active, agent], color=color, ls=style, lw=0.85)
    axes[0, 0].set(ylabel="Throughput (Mbit/s)", ylim=(0, max(max_rate, rate_limit) * 1.06))
    axes[1, 0].set(ylabel="3-D PEB (m)", ylim=(0, max(max_peb, peb_limit) * 1.06))
    axes[1, 1].set_xlabel("Mission time (s)")
    handles = [Line2D([], [], color=color, ls=style, lw=1.1, label=label) for _, label, color, style in methods]
    handles.append(Line2D([], [], color=LIMIT, lw=0.65, ls=(0, (4, 2)), label="Service threshold"))
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.51, 0.987),
               ncol=len(handles), frameon=False, columnspacing=1.2, handlelength=2.0)
    fig.subplots_adjust(left=0.105, right=0.986, top=0.82, bottom=0.152, wspace=0.18, hspace=0.20)
    _save(fig, output, "fig2_along_route_service")


def peb_cdf_figure(methods, traces, metrics, output):
    fig, axis = plt.subplots(figsize=(SINGLE_COLUMN, 2.35))
    _paper_axis(axis)
    axis.axhline(0.95, color=LIMIT, lw=0.55, ls=(0, (4, 2)))
    last = max(traces[key].finite_peb.max() for key, *_ in methods)
    first = min(traces[key].finite_peb.min() for key, *_ in methods)
    left, right = max(0, np.floor(first / 5) * 5), np.ceil(last / 5) * 5 + 1
    lines, p95_labels = [], []
    for key, name, color, style in methods:
        values = np.sort(traces[key].finite_peb)
        probability = np.arange(1, len(values) + 1) / len(values)
        p95 = np.quantile(values, 0.95)
        if not np.isclose(p95, metrics[key]["peb_p95_m"]):
            raise ValueError(f"PEB P95 does not match the saved statistics for {key}")
        line, = axis.step(np.r_[left, values, right], np.r_[0, probability, 1], where="post",
                          label=name, color=color, ls=style, lw=1.05)
        lines.append(line)
        p95_labels.append(f"{p95:.2f}")
        axis.scatter(p95, 0.95, s=14, marker="o", facecolor="white", edgecolor=color,
                     linewidth=0.75, zorder=4)
    axis.text(left + 0.6, 0.97, "95%", color=LIMIT, fontsize=7)
    axis.set(xlim=(left, right), ylim=(0, 1.035), xlabel="3-D PEB (m)", ylabel="Empirical CDF",
             yticks=(0, 0.25, 0.5, 0.75, 1), yticklabels=("0", "0.25", "0.5", "0.75", "1"))
    blank = Line2D([], [], visible=False)
    axis.legend([blank, *lines, *([blank] * (len(lines) + 1))],
                ["", *(line.get_label() for line in lines), "P95 (m)", *p95_labels],
                loc="lower right", ncol=2, frameon=False, fontsize=6.7, borderpad=0.25,
                handlelength=2.1, columnspacing=0.55)
    fig.subplots_adjust(left=0.167, right=0.978, top=0.953, bottom=0.185)
    _save(fig, output, "fig3_peb_cdf")


def service_metrics_figure(methods, metrics, output):
    panels = (
        ("(a) Communication", "Throughput (Mbit/s)",
         (("mean_rate_mbps", "Mean"), ("rate_p05_mbps", "P5"))),
        ("(b) Positioning", "3-D PEB (m)",
         (("mean_finite_peb_m", "Mean"), ("peb_p95_m", "P95"))),
    )
    fig, axes = plt.subplots(1, 2, figsize=(DOUBLE_COLUMN, 2.30))
    positions = np.arange(2)
    width = 0.22
    for axis, (title, ylabel, fields) in zip(axes, panels, strict=True):
        names = [label for _, label in fields]
        _paper_axis(axis, grid="y")
        axis.set(title=title, ylabel=ylabel, xticks=positions, xticklabels=names, xlim=(-0.55, 1.55))
        maximum = 0
        for offset, (key, _, color, _) in zip((-width, 0, width), methods, strict=True):
            values = [metrics[key][field] for field, _ in fields]
            maximum = max(maximum, *values)
            bars = axis.bar(positions + offset, values, width=width * 0.9, color=color, zorder=3)
            axis.bar_label(bars, labels=[f"{value:.2f}" for value in values], padding=2.2, fontsize=7)
        axis.set_ylim(0, 1.20 * maximum)
    handles = [Patch(facecolor=color, label=name) for _, name, color, _ in methods]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.53, 0.993),
               ncol=len(handles), frameon=False, handlelength=1.4)
    fig.subplots_adjust(left=0.095, right=0.981, top=0.765, bottom=0.165, wspace=0.33)
    _save(fig, output, "fig4_service_metrics")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="Saved three-method comparison directory")
    parser.add_argument("--output", type=Path, help="Destination for PDF and PNG figures")
    args = parser.parse_args(argv)
    parameters, summary, records = read_comparison(args.run)
    methods = [method for method in METHODS if method[0] in summary["methods"]]
    if len(methods) != 3 or parameters["scene"]["uav_count"] != 3 or any(not rows for rows in records.values()):
        parser.error("These figures require a completed three-method, three-UAV comparison")
    traces = {key: FlightTrace.from_records(rows) for key, rows in records.items()}
    if any(not trace.finite_peb.size for trace in traces.values()):
        parser.error("Each method needs finite PEB samples for a PEB CDF")
    output = args.output or args.run / "paper-figures"
    output.mkdir(parents=True, exist_ok=True)
    with plt.rc_context({"font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif",
                         "DejaVu Serif"], "mathtext.fontset": "stix", "font.size": 7.6,
                         "pdf.fonttype": 42, "axes.labelsize": 8, "axes.linewidth": 0.6,
                         "legend.fontsize": 7.5, "xtick.labelsize": 7, "ytick.labelsize": 7}):
        trajectory_figure(parameters, methods, traces, output)
        service_figure(parameters, methods, traces, output)
        peb_cdf_figure(methods, traces, summary["methods"], output)
        service_metrics_figure(methods, summary["methods"], output)


if __name__ == "__main__":
    main()
