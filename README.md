# 多无人机通信定位轨迹规划

本项目以体素为索引建立通信定位服务地图。地图离线存储逐站链路增益和名义定位误差下界（PEB），在线结合基站关联与负载生成候选通定服务特征。

当前三方法结果涵盖 600×600 m 跨城交叉代表任务和 6 张留出城市布局。通定地图辅助反事实 MAPPO（Map-Aided Counterfactual MAPPO，图表简称 Map-CF-MAPPO）、MURM 和几何贪心共享任务、连续通定可行图、安全条件及服务结算。主对比当前采用种子 0 的冻结检查点。正式多种子试验和地图消融的执行规则见 [CL 仿真设计](paper/CL仿真设计.md)。

## 当前基准

- [跨城任务配置](configs/experiments/city_crossing_tasks.json)
- [场景与航迹预检](outputs/data/city-crossing/design-preflight.json)
- [三维航迹与高度剖面](outputs/figure/fig1_trajectories.pdf)、[逐周期通定曲线](outputs/figure/fig2_along_route_service.pdf)、[PEB 累积分布](outputs/figure/fig3_peb_cdf.pdf)、[通定性能柱状图](outputs/figure/fig4_service_metrics.pdf)
- [运行汇总与轨迹目录](outputs/data/city-crossing/summary.json)、[校验清单](outputs/data/city-crossing/sha256.json)、[完整归档](outputs/data/跨城交叉仿真基准.zip)

`outputs/figure` 保存论文图的 PDF 和 PNG。`outputs/data/city-crossing` 保存逐周期记录、生效配置和模型检查点。完整归档包含原始结果目录及冻结源代码。复跑输出写入新目录。

```powershell
uv run --with matplotlib python -m cltraj.plot_paper outputs/data/city-crossing --output outputs/figure
uv run --extra training python -m cltraj.cli experiment city-crossing --checkpoint outputs/data/city-crossing/seed-0-update-15.pt --output runs/city-crossing-replay
uv run --with matplotlib python -m cltraj.plot_comparison runs/city-crossing-replay
```

## 跨布局三方法归档

轻量组包含 3 张布局、6 项任务，扩展组包含 6 张布局、24 项任务。两组各保存 18 和 72 条逐周期记录，其中 18 条为共用任务的相同回放。归档保留冻结任务、预检、生效配置、轨迹和逐任务指标，并引用 [跨城基准的同一检查点](outputs/data/city-crossing/seed-0-update-15.pt)。扩展组单独报告新增 3 张布局。

- [3 图轻量结果](outputs/data/generalization/3x2/layout_comparison.md) · [6 图扩展结果](outputs/data/generalization/6x4/layout_comparison.md) · [24 项任务指标 CSV](outputs/data/generalization/6x4/per_task.csv)
- [6 图性能对比](outputs/figure/generalization_6x4_layout_performance.pdf) · [新布局轨迹与高度](outputs/figure/generalization_6x4_trajectories.pdf)
- [实验协议与检查点校验](outputs/data/generalization/protocol.json) · [归档校验清单](outputs/data/generalization/sha256.json)

下列命令从归档轨迹核对指标、重算逐布局汇总，并重新生成两个阶段的表格与 PDF、PNG 图件。6 图归档的生效配置和轨迹可用于固定轨迹的同步残差对照。

```powershell
uv run --with matplotlib python -m cltraj.plot_generalization outputs/data/generalization --output outputs/figure
```

## 通定服务地图消融归档

多布局测试集包含 3 张留出布局的 5 项任务，按布局等权汇总。交叉任务 A、B 共用布局 1，分别包含东西向和南北向贯穿航线，单列结果。性能表使用种子 0、1 的配对回放，轨迹图展示种子 0。

- [多布局性能主表](outputs/data/map-ablation/performance_table.md)和[逐次回放指标 CSV](outputs/data/map-ablation/per_run_metrics.csv)
- [交叉任务 A 主轨迹图](outputs/figure/ablation_crossing_a.pdf)、[任务 B 轨迹图](outputs/figure/ablation_crossing_b.pdf)和[多布局轨迹总览](outputs/figure/ablation_heldout_trajectories.pdf)
- [平均下行速率、三维 PEB 与联合达标率对比](outputs/figure/ablation_service_metrics.pdf)
- [消融协议、检查点和逐周期轨迹](outputs/data/map-ablation)

归档保存 28 条逐周期轨迹、4 份冻结检查点、训练日志、任务和生效配置。导出命令先校验原始文件与三项主指标，再生成 PDF、PNG、Markdown、CSV 和汇总 JSON。回放复核写入新目录。

```powershell
uv run --with matplotlib python -m cltraj.plot_ablation outputs/data/map-ablation --output outputs/figure
uv run --extra training python -m cltraj.ablation outputs/data/map-ablation --seed 0 --task test-map-1-cross-service-ablation --output runs/map-ablation-replay
```

## 规模测试归档

- [基站数对比图](outputs/figure/station_count_layout4_task3.pdf)与[逐档数据](outputs/data/station-layout4-task3/per_station.csv)。固定布局 4、任务 3 和三架无人机，对比 9、12、16 站。归档保存各档检查点、任务配置、轨迹和[筛选规则](outputs/data/station-layout4-task3/comparison.md)。
- [无人机数对比图](outputs/figure/fleet_size_comparison.pdf)与[逐任务数据](outputs/data/fleet-scale/per_task.csv)。固定 12 站，在两张布局的四组配对任务中对比 2、3、4 架无人机。[实验协议与指标](outputs/data/fleet-scale/fleet_comparison.md)

在项目根目录从归档回放重绘两张图。

```powershell
uv run --with matplotlib python outputs/data/station-layout4-task3/run_case.py report
uv run --with matplotlib python outputs/data/fleet-scale/report_fleet_scale.py
```

## 正式试验入口

在项目根目录使用 Python 3.12 和 uv。预检和地图表征检验依赖 NumPy，反事实 MAPPO 训练和策略评估额外依赖 PyTorch。正式主对比使用单独的训练、验证和留出任务清单，开跑前按当前物理参数重新验收起终点、连续服务和联合可达性。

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
| [CL 审稿意见回应推进](paper/CL审稿意见回应推进.md) | 逐条回复口径、已有证据及待补实验的阶段安排 |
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
| [evaluation.py](src/cltraj/evaluation.py) | 轨迹指标、地图表征和服务预览检验 |
