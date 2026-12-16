"""Rebuild manuscript figures from archived experiments: python -m cltraj.plot_manuscript."""
import csv
import gzip
import json
from pathlib import Path

import numpy as np
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D

from .plot_comparison import _draw_city

from .config import Config
from .plot_paper import (FlightTrace, METHODS, UAV_STYLES, _paper_axis, _save,
                         plt, read_comparison)
from .tasks import task_splits

# Final IEEEtran journal widths in inches (PDF points / 72).
SINGLE, DOUBLE = 251.06 / 72, 514.07 / 72
ROOT = Path(__file__).resolve().parents[2] / "outputs"
DATA = ROOT / "data"
OUT = ROOT / "figure"
ORDER = [(key, "MURM" if key == "murm_astar" else label, color, ls)
         for key, label, color, ls in METHODS]
FIELDS = ("mean_rate_mbps", "mean_finite_peb_m")
LABELS = ("Mean rate (Mbit/s)", "Mean 3D PEB (m)")


def read_csv(path):
    with (DATA / path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def means(rows, expected):
    if len(rows) != expected:
        raise ValueError(f"Expected {expected} missions, found {len(rows)}")
    return np.mean([[float(r[k]) for k in FIELDS] for r in rows], axis=0)


def crossing():
    config, summary, logs = read_comparison(DATA / "city-crossing")
    traces = {k: FlightTrace.from_records(v) for k, v in logs.items()}
    for key, trace in traces.items():
        result = summary["methods"][key]
        np.testing.assert_allclose([trace.rate[trace.active].mean(), trace.finite_peb.mean()],
                                   [result[k] for k in FIELDS])
    scene = config["scene"]
    tasks = sorted(scene["tasks"], key=lambda a: a["uav_id"])
    cycle = config["timing"]["cycle_s"]
    limits = [config["fingerprint"]["required_rate_bps"]/1e6, config["fingerprint"]["required_peb_m"]]
    fig = plt.figure(figsize=(DOUBLE * .91, 4.38))
    cities = fig.add_gridspec(1, 3, left=.045, right=.957, bottom=.517, top=.943, wspace=.10)
    curves = fig.add_gridspec(2, 3, left=.077, right=.963, bottom=.103, top=.406,
                              wspace=.15, hspace=.14)
    for col, (key, label, _, _) in enumerate(ORDER):
        ax = fig.add_subplot(cities[0, col], projection="3d", computed_zorder=False)
        _draw_city(ax, scene)
        ax.set_title(label, y=.98, pad=0, fontsize=8)
        ax.set(xlabel="$x$ (m)", ylabel="$y$ (m)", zlabel="",
               xticks=[0,300,600], yticks=[0,300,600], zticks=[0,75,150])
        fig.text(.361 + col * .314, .758, "$z$ (m)", rotation=90, va="center", ha="center")
        ax.view_init(elev=33, azim=-58)
        ax.set_box_aspect((1,1,.39),zoom=.945)
        ax.tick_params(labelsize=8, pad=-1)
        for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
            axis.labelpad=1
            axis.label.set_fontsize(8)
        trace = traces[key]
        for agent, task in enumerate(tasks):
            color = UAV_STYLES[agent][0]
            path = np.vstack([task["start_m"],trace.position[trace.active[:,agent],agent]])
            ax.plot(*path.T,color=color,lw=1.2,zorder=5)
            ax.scatter(*path[0],s=10,facecolor="white",edgecolor=color,depthshade=False,zorder=6)
            ax.scatter(*path[-1],s=24,marker="*",color=color,depthshade=False,zorder=7)
    handles = [Line2D([],[],color=c,lw=1.3,label=f"UAV {t['uav_id']}")
               for t,(c,_) in zip(tasks,UAV_STYLES,strict=True)]
    handles += [Line2D([],[],marker=m,ls="none",color="#606b75",ms=5,
                       markerfacecolor=fill,label=name)
                for m,fill,name in [("o","white","Start"),("*","#606b75","Goal")]]
    fig.legend(handles=handles,loc="upper center",bbox_to_anchor=(.5,1.01),ncol=5,frameon=False)
    for agent, task in enumerate(tasks):
        for row, (ylabel,limit) in enumerate(zip(["Rate (Mbit/s)", "3D PEB (m)"],limits)):
            ax=fig.add_subplot(curves[row,agent])
            _paper_axis(ax)
            ax.axhline(limit,color="#788591",lw=.6,ls="--",label="Service threshold")
            for key,label,color,style in ORDER:
                trace=traces[key]
                mask=trace.active[:,agent]
                y=(trace.rate if row==0 else trace.peb)[mask,agent]
                ax.plot(trace.step[mask]*cycle,y,color=color,ls=style,lw=.8,label=label)
            ax.set(xlim=(0,410),xticks=[0,100,200,300,400],ylim=(0,10.7 if row==0 else 54))
            ax.set_yticks([0, 5, 10] if row == 0 else [0, 25, 50])
            ax.tick_params(labelleft=agent==0,labelbottom=row==1)
            if agent==0:
                ax.set_ylabel(ylabel,fontsize=8)
            if row==0:
                ax.set_title(f"UAV {task['uav_id']}",fontsize=8,pad=2)
    fig.supxlabel("Mission time (s)",y=.004,fontsize=8)
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles[1:]+handles[:1],labels[1:]+labels[:1],loc="center",
               bbox_to_anchor=(.53,.49),frameon=False,ncol=4)
    _save(fig,OUT,"crossing_comparison")


def generalization():
    base = DATA / "generalization" / "6x4"
    info = json.loads((base / "effective_config.json").read_text(encoding="utf8"))
    cfg = Config(info["parameters"], info["experiment"], base / "effective_config.json")
    _, _, cases, representative = task_splits(cfg, test_only=True)
    def folder(key, name):
        return base / key if name == representative else base / key / "tasks" / name
    by_task = dict(cases)
    fig = plt.figure(figsize=(DOUBLE * .91, 2.30))
    tiles = fig.add_gridspec(2, 3, left=.012, right=.486, top=.904, bottom=.098,
                             wspace=.042, hspace=.055)
    charts = fig.add_gridspec(2, 1, left=.581, right=.987, top=.875, bottom=.21, hspace=.24)
    axes = [fig.add_subplot(grid) for grid in charts]
    values = np.empty((3, 6, 2))
    for layout in range(1, 7):
        names = sorted(n for n,c in cases if c["scene"]["layout_id"] == f"test-map-{layout}")
        for j, (key, *_) in enumerate(ORDER):
            rows = [json.loads((folder(key, n) / "task_metrics.json").read_text(encoding="utf8"))
                    for n in names]
            values[j, layout-1] = means(rows, 4)
        name = names[0]
        scene = by_task[name]["scene"]
        ax = fig.add_subplot(tiles[layout-1])
        for building in scene["buildings"]:
            size = np.array(building["size_m"])
            corner = np.array(building["center_m"]) - size/2
            ax.add_patch(Rectangle(corner[:2], *size[:2], facecolor="#becad4",
                                   alpha=min(.98, .42+size[2]/175), lw=0))
        with gzip.open(folder("counterfactual_mappo", name)/"evaluation_steps.jsonl.gz",
                       "rt", encoding="utf8") as stream:
            trace = FlightTrace.from_records([json.loads(line) for line in stream])
        for i, task in enumerate(sorted(scene["tasks"], key=lambda t:t["uav_id"])):
            path = np.vstack([task["start_m"], trace.position[trace.active[:,i], i]])
            color = UAV_STYLES[i][0]
            ax.plot(*path[:,:2].T, lw=1.05, color=color)
            ax.scatter(*path[0,:2], s=9, facecolor="white", edgecolor=color, lw=.8, zorder=4)
            ax.scatter(*path[-1,:2], s=20, color=color, marker="*", lw=.25, zorder=4)
        x,y = scene["grid_origin_m"][:2]
        ax.set(xlim=(x,x+600), ylim=(y,y+600), aspect="equal", xticks=[], yticks=[])
        for spine in ax.spines.values():
            spine.set_color("#acbac5")
        ax.text(.025,.97,str(layout),va="top",transform=ax.transAxes,fontsize=8,
                bbox=dict(fc="white",ec="none",pad=.4))
    for k,ax in enumerate(axes):
        _paper_axis(ax,grid="y")
        for j,(_,label,color,_) in enumerate(ORDER):
            ax.bar(np.arange(1,7)+(j-1)*.26,values[j,:,k],.24,color=color,label=label)
        ax.set(xticks=range(1,7),xlim=(.45,6.55),ylim=(0,values[:,:,k].max()*1.12))
        ax.set_ylabel(("Rate (Mbit/s)", "3D PEB (m)")[k])
        ax.tick_params(labelbottom=k==1)
    axes[0].legend(loc="lower center",bbox_to_anchor=(.5,1.02),frameon=False,ncol=3,
                   handlelength=.9,handletextpad=.3,columnspacing=.6,fontsize=8)
    fig.text(.25,.946,"Map-CF-MAPPO",ha="center",fontsize=8)
    fig.text(.25,.023,"(a) Flight paths in six urban layouts",ha="center",fontsize=8)
    fig.text(.78,.023,"(b) Mean service metrics by layout",ha="center",fontsize=8)
    print("Layout means",values.mean(axis=1))
    _save(fig, OUT, "layout_transfer")


def weights():
    rows = read_csv("service-weights/per_task.csv")
    x = [.25,.5,.75]
    vals = np.array([means([r for r in rows if float(r["w_C"])==w],6) for w in x])
    fig, left = plt.subplots(figsize=(SINGLE * .90, 1.62))
    right = left.twinx()
    lines = []
    for k,(ax,color,style,side) in enumerate([(left,"#1b57a0","o-","left"),
                                                (right,"#a84b19","s--","right")]):
        lines += ax.plot(x,vals[:,k],style,color=color,lw=1.3,ms=4,label=("Rate","3D PEB")[k])
        ax.set_ylabel(LABELS[k],color=color)
        ax.tick_params(axis="y",colors=color)
        ax.spines["top"].set_visible(False)
        ax.spines[side].set_color(color)
    left.set(xticks=x,xlim=(.21,.79),ylim=(7.6,8.4),xlabel="Communication weight")
    right.set(ylim=(17,19),yticks=[17,17.5,18,18.5,19])
    left.set_yticks([7.6, 7.8, 8.0, 8.2, 8.4])
    left.grid(axis="y",color="#dfe3e6",lw=.5)
    fig.legend(handles=lines,loc="upper center",ncol=2,frameon=False)
    fig.subplots_adjust(left=.17,right=.806,bottom=.28,top=.80)
    print("Weights",vals)
    _save(fig, OUT, "weight_tradeoff")


def scale():
    for file, field, levels, xlabel, num, name in [
            ("fleet-scale/per_task.csv", "uav_count", [2, 3, 4], "Number of UAVs", 4, "uav_scale"),
            ("station-layout4-task3/per_station.csv", "station_count", [9, 12, 16],
             "Number of BSs", 1, "bs_scale")]:
        fig, axes = plt.subplots(1, 2, figsize=(SINGLE, 1.56))
        rows = read_csv(file)
        for j,(key,label,color,ls) in enumerate(ORDER[::-1]):
            vals = np.array([means([r for r in rows if r["method"]==key and int(r[field])==x],num)
                             for x in levels])
            print(field,key,vals.tolist())
            for k,ax in enumerate(axes):
                ax.plot(levels,vals[:,k],marker="os^"[j],ls=ls,color=color,ms=3.1,
                        markerfacecolor="none" if j==1 else color,lw=.95,label=label,zorder=5-j)
        for k,ax in enumerate(axes):
            _paper_axis(ax,grid="y")
            ax.set_xticks(levels)
            ax.set_xlabel(xlabel,labelpad=1)
            ax.set_ylabel(("Rate (Mbit/s)","3D PEB (m)")[k],labelpad=2)
            ax.margins(x=.1,y=.14)
        axes[0].set_yticks(range(6 if num == 4 else 7, 11))
        axes[1].set_yticks([19, 20, 21, 22, 23] if num == 4 else [20, 25, 30, 35, 40])
        fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=3,
                   handlelength=1.6, columnspacing=.85, handletextpad=.35, frameon=False)
        fig.subplots_adjust(left=.125, right=.98, top=.772, bottom=.256, wspace=.48)
        _save(fig, OUT, name)


def training():
    rows = read_csv("marl-learned-convergence/calibrated/reward_by_round.csv")
    fig, ax = plt.subplots(figsize=(SINGLE * .91, 1.85))
    fig.subplots_adjust(left=.185, right=.94, bottom=.245, top=.735)
    _paper_axis(ax)
    tail = ax.inset_axes((.56, .20, .39, .43))
    _paper_axis(tail, grid="y")
    for label, color, style in [
        ("Map-CF-MAPPO", "#247343", "-"), ("Map-MAPPO", "#a34d20", "--"),
        ("Map-QMIX", "#5d547e", "-."), ("Map-IPPO", "#286690", ":"),
    ]:
        x, y = np.array([(int(r["episodes"]), float(r["ema_reward"]))
                         for r in rows if r["method"] == label]).T
        np.testing.assert_array_equal(x, np.arange(8, 641, 8))
        ax.plot(x, y, ls=style, color=color, label=label, lw=1.1)
        tail.plot(x[x>=560], y[x>=560], ls=style, color=color, lw=.9)
    ax.set(xlim=(0,640), xticks=range(0,641,160), xlabel="Training episodes",
           ylabel="Team episode return", yticks=range(-500,0,100))
    tail.set(xlim=(560,640), xticks=[560,600,640], yticks=[-100,-95,-90])
    tail.tick_params(pad=1, length=1.6)
    fig.legend(loc="upper center", ncol=2, frameon=False, labelspacing=.25)
    _save(fig, OUT, "training_curve")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    with plt.rc_context({"font.family": "Times New Roman", "font.size": 8,
                         "mathtext.fontset": "custom", "mathtext.rm": "Times New Roman",
                         "mathtext.it": "Times New Roman:italic", "pdf.fonttype": 42,
                         "axes.linewidth": .6, "axes.titlesize": 8, "axes.labelsize": 8,
                         "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8}):
        crossing()
        training()
        generalization()
        weights()
        scale()
