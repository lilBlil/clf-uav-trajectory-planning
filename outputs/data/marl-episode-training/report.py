"""Verify the complete run and export one four-method convergence figure."""

import csv
from hashlib import file_digest
from importlib.util import find_spec
import json
import os
from pathlib import Path
from statistics import mean
import subprocess
import sys

from cltraj.records import write_json


ROOT = Path(__file__).resolve().parent
FIGURES = ROOT.parents[1] / "figure"
FIGURE = "marl_training_4000_episodes"
STYLES = {"counterfactual": ("#1b57a0", "-"), "mappo": ("#a84b19", "--"),
          "qmix": ("#576b57", "-."), "ippo": ("#76518c", ":")}
TAIL_ROUNDS = 50


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def read_curves(protocol):
    rounds = protocol["episodes"] // protocol["episodes_per_round"]
    data = {}
    for method in protocol["methods"]:
        directory = ROOT / method
        records = read(directory / "training.json")
        rows = [json.loads(line) for line in (directory / "rounds.jsonl").read_text(encoding="utf-8").splitlines()]
        if len(rows) != rounds or records["round_count"] != rounds or records["episodes"] != protocol["episodes"]:
            raise ValueError(f"Incorrect episode budget for {method}")
        smoothed, last_step = rows[0]["mean_training_reward"], 0
        for index, row in enumerate(rows, start=1):
            rewards = row["training"]["episode_rewards"]
            if (row["round"] != index or row["episodes"] != index * protocol["episodes_per_round"]
                    or len(rewards) != protocol["episodes_per_round"]
                    or row["mean_training_reward"] != mean(rewards) or row["joint_steps"] <= last_step):
                raise ValueError(f"Invalid round {index} for {method}")
            if index % protocol["validation_interval_rounds"] == 0:
                if set(row["validation"]) != set(protocol["validation_tasks"]):
                    raise ValueError(f"Validation tasks differ for {method}, round {index}")
            last_step = row["joint_steps"]
            alpha = protocol["ema_alpha"]
            smoothed = row["mean_training_reward"] if index == 1 else alpha * row["mean_training_reward"] + (1 - alpha) * smoothed
            row["ema_training_reward"] = smoothed
        if last_step != records["joint_steps"] or sha(directory / "final.pt") != records["checkpoint_sha256"]:
            raise ValueError(f"Training record and final checkpoint differ for {method}")
        data[method] = (rows, records)
    return data


def make_figure(protocol, data):
    from cltraj.plot_paper import DOUBLE_COLUMN, _paper_axis, _save, plt

    FIGURES.mkdir(parents=True, exist_ok=True)
    with plt.rc_context({"font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
                         "font.size": 10, "pdf.fonttype": 42}):
        fig, ax = plt.subplots(figsize=(DOUBLE_COLUMN, 3.6))
        _paper_axis(ax, grid="y")
        tail_start = protocol["episodes"] - 1000
        inset = ax.inset_axes((0.53, 0.12, 0.45, 0.40))
        _paper_axis(inset, grid="y")
        inset.tick_params(labelsize=7.5)
        inset.set_xlim(tail_start, protocol["episodes"])
        inset.set_xticks(range(tail_start, protocol["episodes"] + 1, 500))
        for method, (color, line) in STYLES.items():
            rows, _ = data[method]
            ax.plot([row["episodes"] for row in rows], [row["ema_training_reward"] for row in rows],
                    label=protocol["methods"][method], color=color, linestyle=line, linewidth=1.4)
            tail = [row for row in rows if row["episodes"] >= tail_start]
            inset.plot([row["episodes"] for row in tail], [row["ema_training_reward"] for row in tail],
                       color=color, linestyle=line, linewidth=1)
        ax.set_xlim(0, protocol["episodes"])
        ax.set_xticks(range(0, protocol["episodes"] + 1, 500))
        ax.set_xlabel("Training episodes")
        ax.set_ylabel("Team episode return")
        handles, labels = ax.get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False, columnspacing=1.4)
        fig.subplots_adjust(left=0.12, right=0.97, bottom=0.15, top=0.86)
        _save(fig, FIGURES, FIGURE)


def summarize(protocol, data):
    task_ids = {task["id"] for task in read(ROOT / "task_suite.json")["test"]}
    heldout = read(ROOT / "heldout.json")
    summary = {}
    with (ROOT / "reward_by_round.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow(("method", "round", "episodes", "joint_steps", "mean_training_reward", "ema_training_reward"))
        for method, (rows, records) in data.items():
            for row in rows:
                writer.writerow((protocol["methods"][method], *(row[name] for name in (
                    "round", "episodes", "joint_steps", "mean_training_reward", "ema_training_reward"))))
            table = heldout[method]
            if set(table) != task_ids:
                raise ValueError(f"Held-out tasks differ for {method}")
            final_validation = rows[-1]["validation"]
            summary[method] = {
                "training_episodes": records["episodes"], "joint_steps": records["joint_steps"],
                "training_wall_seconds": records["training_wall_seconds"],
                "last_400_training_episodes_mean_reward": mean(row["mean_training_reward"] for row in rows[-TAIL_ROUNDS:]),
                "final_validation_mean_reward": mean(task["reward"] for task in final_validation.values()),
                "heldout_mean_reward": mean(-row["objective_cost_observed"] for row in table.values()),
                "heldout_arrived_tasks": sum(row["all_arrived"] for row in table.values()),
                "heldout_tasks": len(table),
            }
    write_json(ROOT / "summary.json", summary)
    caption = ["# 四种多智能体强化学习算法的训练比较", "",
               "四组均使用相同的训练任务、服务地图、导航先验、团队奖励、动作掩码和安全机制，从种子 0 开始独立训练。"
               "每组运行 4,000 个回合，每 8 个完整或达到时限的回合统计一批非折扣团队累计奖励。"
               "按初稿图 4(a) 的口径，曲线对批次平均奖励采用 EMA 平滑，系数为 0.12。", "",
               "PPO 系列每 8 个回合使用一批新轨迹更新，QMIX 使用经验回放并按环境步执行优化。"
               "每组保留实际联合交互步数。末 400 回合平均奖励按原始记录计算，留出测试使用第 4,000 回合结束后的模型。", "",
               "| 方法 | 联合交互步数 | 末 400 回合平均训练奖励 | 最终验证奖励 | 24 项留出任务平均奖励 | 全机到达 |",
               "|---|---:|---:|---:|---:|---:|"]
    for method, row in summary.items():
        caption.append(f"| {protocol['methods'][method]} | {row['joint_steps']:,} | "
                       f"{row['last_400_training_episodes_mean_reward']:.2f} | "
                       f"{row['final_validation_mean_reward']:.2f} | {row['heldout_mean_reward']:.2f} | "
                       f"{row['heldout_arrived_tasks']}/{row['heldout_tasks']} |")
    caption.extend(("", f"[收敛图](../../figure/{FIGURE}.pdf) · [逐轮奖励](reward_by_round.csv) · "
                        "[实验配置](protocol.json) · [留出任务指标](heldout.json)"))
    (ROOT / "comparison.md").write_text("\n".join(caption) + "\n", encoding="utf-8")


def main():
    protocol = read(ROOT / "protocol.json")
    data = read_curves(protocol)
    summarize(protocol, data)
    make_figure(protocol, data)
    excluded = {"sha256.json", "worker.log", "resume.pt"}
    paths = {path.relative_to(ROOT).as_posix(): path for path in ROOT.rglob("*")
             if path.is_file() and path.name not in excluded and path.suffix != ".tmp" and "__pycache__" not in path.parts}
    paths.update({f"../../figure/{FIGURE}.{ext}": FIGURES / f"{FIGURE}.{ext}" for ext in ("pdf", "png")})
    write_json(ROOT / "sha256.json", {name: sha(path) for name, path in sorted(paths.items())})


if __name__ == "__main__":
    if find_spec("matplotlib") is None:
        fallback = ROOT.parents[2] / ".venv" / "Scripts" / "python.exe"
        plot_python = Path(os.environ.get("CLTRAJ_PLOT_PYTHON", fallback))
        if not plot_python.is_file() or Path(sys.executable).resolve() == plot_python.resolve():
            raise RuntimeError("Run report.py in a Python environment with Matplotlib")
        subprocess.run([str(plot_python), __file__], check=True)
    else:
        main()
