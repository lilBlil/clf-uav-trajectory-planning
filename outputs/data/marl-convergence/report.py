"""Render the measured four-policy reward curves from the frozen validation logs."""

import csv
from hashlib import file_digest
import json
from pathlib import Path
from statistics import mean

import numpy as np

from cltraj.plot_paper import _paper_axis, _save, plt
from cltraj.records import write_json


ROOT = Path(__file__).resolve().parent
FIGURES = ROOT.parents[1] / "figure"
FIGURE = "marl_training_convergence"
STYLES = {
    "counterfactual": ("#1b57a0", "-", "o"),
    "mappo": ("#a84b19", "--", "s"),
    "qmix": ("#576b57", "-.", "^"),
    "ippo": ("#76518c", ":", "D"),
}
FINAL_WINDOW = 3


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_curves(protocol):
    curves = {}
    expected = list(range(protocol["rounds"] + 1))
    for method in protocol["methods"]:
        directory = ROOT / method
        rows = [json.loads(line) for line in (directory / "rounds.jsonl").read_text(encoding="utf-8").splitlines()]
        if [row["round"] for row in rows] != expected:
            raise ValueError(f"Missing or duplicated rounds for {method}")
        if read(directory / "training.json")["joint_steps"] != expected[-1] * protocol["joint_steps_per_round"]:
            raise ValueError(f"Incorrect final budget for {method}")
        for row in rows:
            if row["joint_steps"] != row["round"] * protocol["joint_steps_per_round"]:
                raise ValueError(f"Incorrect interaction count for {method}")
            if set(row["validation"]) != set(protocol["validation_tasks"]):
                raise ValueError(f"Validation tasks differ for {method}")
            rewards = [task["reward"] for task in row["validation"].values()]
            np.testing.assert_allclose(row["mean_validation_reward"], mean(rewards))
        curves[method] = rows
    return curves


def make_figure(protocol, curves):
    FIGURES.mkdir(parents=True, exist_ok=True)
    with plt.rc_context({"font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
                         "font.size": 9, "pdf.fonttype": 42}):
        fig, ax = plt.subplots(figsize=(6.8, 3.5))
        _paper_axis(ax, grid="y")
        for method, (color, line, marker) in STYLES.items():
            rows = curves[method]
            ax.plot([row["round"] for row in rows], [row["mean_validation_reward"] for row in rows],
                    label=protocol["methods"][method], color=color, linestyle=line, marker=marker,
                    linewidth=1.55, markersize=4.0, markerfacecolor=color if method == "counterfactual" else "white")
        ax.set_xticks(range(protocol["rounds"] + 1))
        ax.set_xlabel("Training round")
        ax.set_ylabel("Mean validation episode reward")
        handles, labels = ax.get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False, columnspacing=1.3)
        fig.subplots_adjust(left=0.16, right=0.97, bottom=0.17, top=0.83)
        _save(fig, FIGURES, FIGURE, dpi=450)


def heldout_statistics(protocol):
    suite = read(ROOT / "task_suite.json")
    results = read(ROOT / "heldout.json")
    groups = {}
    for task in suite["test"]:
        groups.setdefault(task["map"], []).append(task["id"])
    statistics = {}
    for method in protocol["methods"]:
        table = results[method]
        if set(table) != {task["id"] for task in suite["test"]}:
            raise ValueError(f"The held-out tasks differ for {method}")
        by_layout = {name: mean(-table[task]["objective_cost_observed"] for task in tasks)
                     for name, tasks in groups.items()}
        statistics[method] = {"mean_reward": mean(by_layout.values()), "by_layout": by_layout,
                              "all_arrived": sum(row["all_arrived"] for row in table.values()),
                              "tasks": len(table)}
    return statistics


def main():
    protocol = read(ROOT / "protocol.json")
    curves = read_curves(protocol)
    heldout = heldout_statistics(protocol)
    summary = {}
    with (ROOT / "reward_by_round.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow(("method", "round", "joint_steps", "mean_validation_episode_reward", "arrived_tasks"))
        for method, rows in curves.items():
            name = protocol["methods"][method]
            for row in rows:
                writer.writerow((name, row["round"], row["joint_steps"], row["mean_validation_reward"],
                                 sum(task["all_arrived"] for task in row["validation"].values())))
            summary[method] = {"final_validation_reward": rows[-1]["mean_validation_reward"],
                               "last_three_round_mean_reward": mean(row["mean_validation_reward"]
                                                                    for row in rows[-FINAL_WINDOW:]),
                               "heldout": heldout[method]}
    write_json(ROOT / "summary.json", summary)
    lines = ["# 同地图 MARL 训练收敛对比", "",
             f"同一组通定评分、导航先验、团队奖励、动作掩码、安全和到达保护。四组均采用种子 {protocol['seed']} 从头训练，"
             f"每轮 {protocol['joint_steps_per_round']:,} 个实际联合交互步，共 {protocol['rounds']} 轮。"
             "每轮结束后，对固定验证任务分别执行确定性策略并累计实际团队奖励，再对任务取算术平均。"
             "第 0 轮评估随机初始化策略，曲线使用原始记录。", "",
             "Map-CF-MAPPO 使用集中 Critic、逐机反事实优势与排序损失。Map-MAPPO 保留集中 Critic 并使用标准 GAE。"
             "Map-IPPO 使用参数共享的局部 Critic 和 GAE。Map-QMIX 对各机 Q 值进行状态条件单调混合并用回放训练。"
             "预算按实际联合交互步匹配，算法内部更新频次和反事实分支在逐轮日志中记录。", "",
             "| 方法 | 最后一轮验证奖励 | 末三轮平均验证奖励 | 留出任务平均奖励 | 留出任务全员到达 |",
             "|---|---:|---:|---:|---:|"]
    for method in STYLES:
        row = summary[method]
        test = row["heldout"]
        lines.append(f"| {protocol['methods'][method]} | {row['final_validation_reward']:.2f} | "
                     f"{row['last_three_round_mean_reward']:.2f} | {test['mean_reward']:.2f} | "
                     f"{test['all_arrived']}/{test['tasks']} |")
    lines.extend(("", f"[收敛图](../../figure/{FIGURE}.pdf) · [逐轮奖励](reward_by_round.csv) · "
                      "[配置](protocol.json) · [留出任务指标](heldout.json)"))
    (ROOT / "comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    make_figure(protocol, curves)
    files = {path.relative_to(ROOT).as_posix(): path for path in ROOT.rglob("*")
             if path.is_file() and path.name != "sha256.json" and "__pycache__" not in path.parts}
    files.update({f"../../figure/{FIGURE}.{ext}": FIGURES / f"{FIGURE}.{ext}" for ext in ("pdf", "png")})
    signatures = {}
    for name, path in sorted(files.items()):
        with path.open("rb") as stream:
            signatures[name] = file_digest(stream, "sha256").hexdigest()
    write_json(ROOT / "sha256.json", signatures)


if __name__ == "__main__":
    main()
