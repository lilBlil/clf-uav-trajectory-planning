# 多无人机通信定位轨迹规划

本项目按体素组织城市场景和通信定位服务。离线保存逐站链路增益和定位误差下界（PEB），在线结合站点负载生成候选通定指纹。

正式主对比采用反事实指纹 MAPPO 和通定代价适配的 MURM-A*。两者共享场景、任务、运动安全规则和实际通定结算。地图消融在纯几何可行图上运行同一个反事实 MAPPO，分别保留和置零候选动作的两列指纹。

## 运行

在项目根目录使用 Python 3.12 和 uv。预检和指纹质量检验依赖 NumPy，反事实 MAPPO 训练和策略评估额外依赖 PyTorch。

```powershell
uv sync --locked --extra training
uv run pytest -q
uv run python -m cltraj.cli experiment preflight --output runs/cl-preflight
uv run python -m cltraj.cli experiment fingerprint-quality --output runs/cl-fingerprint-quality
uv run --extra training python -m cltraj.cli experiment main --output runs/cl-main
uv run --extra training python -m cltraj.cli experiment map-ablation --output runs/cl-map-ablation
uv run --extra training python -m cltraj.cli experiment pressure --main-run runs/cl-main --output runs/cl-pressure
uv run python -m cltraj.cli experiment sensitivity --factor sync-residual --main-run runs/cl-main --output runs/cl-sync
uv run --extra training python -m cltraj.cli experiment sensitivity --factor communication-slope --output runs/cl-slope
uv run --extra training python -m cltraj.cli experiment scale --factor uav-count --output runs/cl-fleet-scale
uv run --with matplotlib python -m cltraj.plot_comparison runs/cl-main
uv run --with matplotlib python -m cltraj.plot_comparison runs/cl-fingerprint-quality
```

主对比和消融默认按配置中的种子和交互预算运行。可用 `--seed` 选定单个种子。压力测试读取主对比的冻结策略，同步敏感性在保存的轨迹上重算 PEB。映射斜率、服务权重、无人机和基站数量的扫描取值见实验配置。

运行目录记录生效配置和 `summary.json`。主对比另保存检查点、每轮更新指标和逐周期执行轨迹。无效 PEB 在 JSON 中表示为 `null`。几何选路用于任务预检及共同续飞保护。

## 文档与配置

| 文件 | 用途 |
|---|---|
| [CL 整体理论架构](paper/CL整体理论架构.md) | 模型、目标、执行时序及反事实更新 |
| [CL 仿真设计](paper/CL仿真设计.md) | 实验分组、指标、参数及执行顺序 |
| [公共参数](configs/baseline.json) | 无线、定位、几何和训练取值 |
| [CL 实验协议](configs/experiments/counterfactual_mappo.json) | 主对比、地图消融、质量检验、压力及敏感性设置 |
| [主实验任务](configs/experiments/counterfactual_mappo_tasks.json) | 分地图冻结的训练、验证和测试任务 |
| [压力测试任务](configs/experiments/pressure_tasks.json) | 遮挡压力场景与固定起终点 |
| [IEEE 论文格式参考](<paper/CL_paper_IEEE_English polished.tex>) | 排版、公式、图表和参考文献格式 |

## 关键模块

| 模块 | 职责 |
|---|---|
| [env.py](src/cltraj/env.py) | 候选观测、联合转移试算与提交、通定服务和奖励 |
| [navigation.py](src/cltraj/navigation.py) | 共同续飞保护 |
| [counterfactual_mappo.py](src/cltraj/policies/counterfactual_mappo.py) | 逐机反事实估值与 PPO 更新 |
| [murm_astar.py](src/cltraj/policies/murm_astar.py) | 通定代价下的时空优先级搜索 |
| [study.py](src/cltraj/study.py) | 正式实验流程与配对统计 |
| [evaluation.py](src/cltraj/evaluation.py) | 轨迹指标和指纹质量检验 |
