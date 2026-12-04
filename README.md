# 多无人机通信定位轨迹规划

本项目按体素组织城市场景和通信定位服务。离线保存逐站链路增益和定位误差下界（PEB），在线结合站点负载生成候选通定指纹。

当前结果基准为 600×600 m 跨城交叉任务。反事实指纹 MAPPO、MURM-A* 加强对照和几何贪心共享任务、连续通定可行图、安全条件及服务结算。三种方法均在 133 个周期内完成任务。当前记录来自种子 0 的冻结检查点回放。正式多种子试验和地图消融的执行规则见 [CL 仿真设计](paper/CL仿真设计.md)。

## 当前基准

- [跨城任务配置](configs/experiments/city_crossing_tasks.json)
- [场景与航迹预检](runs/representative-task-design/跨城交叉代表任务.png)
- [性能汇总图](runs/representative-task-design/lightweight-comparison/跨城任务性能对比.png)、[三维航迹与高度剖面](runs/representative-task-design/lightweight-comparison/跨城三维航迹对比.png)、[逐周期通定曲线](runs/representative-task-design/lightweight-comparison/跨城通信定位曲线.png)
- [运行汇总与轨迹目录](runs/representative-task-design/lightweight-comparison/summary.json)、[校验清单](runs/representative-task-design/lightweight-comparison/sha256.json)、[完整归档](runs/representative-task-design/跨城交叉仿真基准.zip)

本地结果目录包含逐周期记录、生效配置，以及 `reproduction/` 下的冻结源代码、任务配置和模型检查点。已有结果可直接查看，复跑输出写入新目录。

```powershell
uv run --extra training python -m cltraj.cli experiment city-crossing --checkpoint runs/representative-task-design/lightweight-comparison/reproduction/seed-0-update-15.pt --output runs/city-crossing-replay
uv run --with matplotlib python -m cltraj.plot_comparison runs/city-crossing-replay
```

## 正式试验入口

在项目根目录使用 Python 3.12 和 uv。预检和指纹质量检验依赖 NumPy，反事实 MAPPO 训练和策略评估额外依赖 PyTorch。正式主对比使用单独的训练、验证和留出任务清单，开跑前按当前物理参数重新验收起终点、连续服务和联合可达性。

```powershell
uv sync --locked --extra training
uv run pytest -q
uv run python -m cltraj.cli experiment preflight --output runs/cl-preflight
uv run python -m cltraj.cli experiment fingerprint-quality --output runs/cl-fingerprint-quality
uv run python -m cltraj.cli experiment fingerprint-resolution --output runs/cl-fingerprint-resolution
uv run --extra training python -m cltraj.cli experiment main --output runs/cl-main
uv run --extra training python -m cltraj.cli experiment map-ablation --output runs/cl-map-ablation
uv run --extra training python -m cltraj.cli experiment pressure --main-run runs/cl-main --output runs/cl-pressure
uv run python -m cltraj.cli experiment sensitivity --factor sync-residual --main-run runs/cl-main --output runs/cl-sync
uv run --extra training python -m cltraj.cli experiment sensitivity --factor communication-slope --output runs/cl-slope
uv run --extra training python -m cltraj.cli experiment scale --factor uav-count --output runs/cl-fleet-scale
uv run --with matplotlib python -m cltraj.plot_comparison runs/cl-main
uv run --with matplotlib python -m cltraj.plot_comparison runs/cl-fingerprint-quality
uv run --with matplotlib python -m cltraj.plot_comparison runs/cl-fingerprint-resolution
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
| [正式试验任务](configs/experiments/counterfactual_mappo_tasks.json) | 分地图准备的训练、验证和测试任务，按当前参数预检后冻结 |
| [压力测试任务](configs/experiments/pressure_tasks.json) | 遮挡压力场景与固定起终点 |
| [IEEE 论文格式参考](<paper/CL_paper_IEEE_English polished.tex>) | 排版、公式、图表和参考文献格式 |

## 关键模块

| 模块 | 职责 |
|---|---|
| [env.py](src/cltraj/env.py) | 候选观测、联合转移试算与提交、通定服务和奖励 |
| [navigation.py](src/cltraj/navigation.py) | 共同续飞保护 |
| [counterfactual_mappo.py](src/cltraj/policies/counterfactual_mappo.py) | 逐机反事实估值与 PPO 更新 |
| [murm_astar.py](src/cltraj/policies/murm_astar.py) | 通定代价下的时空优先级搜索 |
| [trajectory_refinement.py](src/cltraj/policies/trajectory_refinement.py) | 时空航迹细化及高 PEB 路段优化 |
| [study.py](src/cltraj/study.py) | 正式实验流程与配对统计 |
| [evaluation.py](src/cltraj/evaluation.py) | 轨迹指标和指纹质量检验 |
