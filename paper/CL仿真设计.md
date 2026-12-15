# CL 仿真设计

实验检验通定地图辅助反事实 MAPPO（Map-CF-MAPPO）在多无人机通信定位协同轨迹规划中的表现，并评估通定服务地图的表征精度与候选通定服务特征的规划作用。当前主对比包含代表性跨城任务与六布局扩展评估，见第 6 节。建模与算法定义见 [CL 整体理论架构](CL整体理论架构.md)，公共参数和基础分组见[公共配置](../configs/baseline.json)、[实验协议](../configs/experiments/counterfactual_mappo.json)及[基础任务清单](../configs/experiments/counterfactual_mappo_tasks.json)。

## 1 场景与固定任务

主场景为 **600×600 m 的密集城区**，空域垂直上界 150 m，飞行带 60–120 m，体素边长 5 m。场景包含 108 栋长宽可变的矩形建筑、12 个地面基站和 3 架无人机。建筑覆盖率为 0.50，主体采用普通密集城区的高度分布，局部高楼区为 170×170 m。详细取值见第 4 节。

| 基础任务清单分组 | 地图数 | 三机任务数 | 用途 |
|---|---:|---:|---|
| 训练 | 3 | 6 | 生成交互轨迹及标定通信服务评分映射。两张图含局部高楼区，一张图采用普通密集城区。 |
| 验证 | 1 | 2 | 定期记录训练进展。 |
| 测试 | 3 | 5 | 为地图消融和跨布局任务扩展提供基础清单。各图有 2、1、2 个任务，按整张地图划分。 |

正式训练前，在当前物理配置下复核各任务的几何可达、连续服务和联合安全条件，再冻结建筑种子、高楼区和起终点。共同路线的预检预算为 256 个周期。留出任务要求每架无人机的水平起终点距离至少 200 m，同组起点及终点的机间距均至少 45 m。新增任务另要求至少一架无人机在纯几何图上的最短可行航程比空间直线长至少 20 m。

**跨城交叉代表任务。** 场景采用留出地图 3 的建筑和基站，在西南、东南、北三个方向起飞，分别飞向东北、西北和南部。各机的水平起终点距离为 679.2、657.8 和 475.0 m，起点在东西、南北方向分别跨越 475 和 495 m。三对预检航线的水平投影均在城区中部相交，安全性按同一时刻的连续三维机间距校验。跨布局主对比分别使用归档的 [3 图任务清单](../outputs/data/generalization/3x2/task_suite.json) 和 [6 图任务清单](../outputs/data/generalization/6x4/task_suite.json)。

## 2 实验分组与执行规则

### 2.1 主对比

| 方法 | 设置 |
|---|---|
| **Map-CF-MAPPO（本文方法）** | 结合地图查询和当前负载生成每个动作的候选通定服务特征。训练时逐架替换候选动作，以联合安全执行后的团队服务和回报构造逐机反事实优势。 |
| **MURM-A\*（通定代价适配）**<sup>[20]</sup> | 保留优先级顺序 A\* 和节点、边占用冲突检查。按无人机编号在“体素与周期”构成的图上搜索，保留先规划者的时空占用，并使用共同通定代价接口。搜索阶段使用已保留的轨迹及其他尚未规划无人机的悬停位置预测服务。每架最多扩展 200,000 个节点，记录初始搜索成功率、失败原因和公共续飞方案的调用。 |
| **几何贪心** | 在共同可行图上按剩余几何航程选路，使用相同的安全及到达保护，为代表性跨城任务和跨布局主对比提供几何选路参照。 |

三种方法共用起终点、运动与安全约束、到达保护和通定服务结算。跨城对比统一开启连续通定筛选。枚举其他任务无人机可能形成的同站用户数和异站干扰组合，取候选位置的保守速率下界。可行体素同时满足速率下界 ≥ 1 Mbit/s 和 PEB ≤ 50 m，飞行边按几何与连续安全规则检查。几何贪心据此检验共同约束下的几何选路表现。

正式对比保留可行的悬停与绕行动作。共享到达保护按剩余周期核查安全续飞方案，需要时执行已保留方案的下一步。每周期用实际联合终点和到达当步的活跃状态统一重算服务。反事实 MAPPO 按第 5 节训练，MURM-A\* 在相同测试任务上搜索并执行。

反事实 MAPPO 以策略生成的安全航线为初值开展逐机细化。对均衡细化结果，分别取其有限 PEB 的 P95 的 85%、95% 和 100% 作为候选路线搜索中的误差触发值。每种触发值最多进行两轮逐机更新。只接受实际 PEB 的 P95 降低且安全可达的路线，团队完成周期不增加，每架航程最多增加 5%，平均速率至少达到初值的 98%，公共团队代价最多增加 2%。初值及候选路线均按同一物理模型结算。

跨城任务同时运行 MURM-A\* 加强对照。以其通定代价适配航线为基准，按同样三档触发比例加入高 PEB 惩罚并重新搜索，使用同样的相对周期、航程、吞吐率及公共代价约束。对照图采用合格候选中 PEB P95 最低的方案，各档搜索和取舍保留在运行汇总中。

**同地图 MARL 对照。** 在固定 3 架无人机、12 个基站和均衡通定权重下，比较 Map-CF-MAPPO 与 Map-QMIX。两组共用训练任务、候选通定评分、导航先验、动作掩码、团队奖励和安全执行规则，均采用种子 0 与 8,192 个实际联合交互步的最终检查点。测试沿用六张布局的 24 项留出任务，直接执行各自策略并保留共同安全及到达保护。报告平均速率、平均三维 PEB、到达、联合达标、用时和航程。[同地图算法对比](../outputs/data/marl-comparison/comparison.md)

**四种 MARL 策略的训练曲线。** 对 Map-CF-MAPPO、标准 Map-MAPPO、Map-IPPO 与 Map-QMIX 分别从头训练。前三组共用 PPO 更新框架，Map-MAPPO 使用集中价值函数与标准 GAE，Map-IPPO 的共享价值网络只使用各无人机自身观测。四组共用上一段的地图、安全与服务结算设定，并将每 2,048 个实际联合交互步记为一轮。每轮在同一批验证任务上直接执行当前策略，报告未折扣团队回合奖励的均值。训练固定为 8 轮，并用最终检查点复核 24 项留出任务。[训练协议](../outputs/data/marl-convergence/protocol.json)

### 2.2 通定服务地图消融

| 本文方法的输入设置 | 候选动作观测 |
|---|---|
| 完整地图辅助组 | 使用地图生成候选体素的通信与定位服务特征。 |
| 服务特征置零组 | 两列候选通定服务特征置零，保留动作可行性、导航距离、邻机和当前站点负载。 |

两组均使用反事实 MAPPO，在相同的纯几何可行图上分别从头训练，关闭连续通定筛选。动作掩码、导航距离与公共续飞路线均由几何图产生，避免从可行动作集合泄露通定达标信息。两组共用输入维度、训练与测试任务、随机种子、网络、训练预算、团队奖励和反事实更新。环境为两组使用同一物理模型计算实际服务和训练反馈。

完整流程消融中，完整地图辅助组用候选通定服务特征引导 Actor 生成初始航线，随后按其他无人机的时序航迹重新计算基站关联、时隙共享与站间干扰，进行两轮起飞前联合航线细化。服务特征置零组按几何导航和共同安全规则直接执行 Actor 航线。配对结果衡量候选通定服务特征、地图前视和联合细化的合计收益。若只评估候选通定服务特征及前视引导的作用，两组统一关闭起飞前细化。

当前归档为种子 0、1 的冻结检查点回放，每组每种子已有 4,096 个联合训练步。主表汇总 3 张留出城市场景布局的 5 项任务，按布局等权。两项跨城交叉任务共享布局 1，使用单独的起终点与 120 周期时限。其轨迹单列，主轨迹图展示种子 0 的交叉任务 A。归档保留两组全部逐周期数据，并以平均下行速率、有限样本平均三维 PEB 和联合达标率作为主指标。 [性能主表](../outputs/data/map-ablation/performance_table.md) · [逐次回放记录](../outputs/data/map-ablation)

### 2.3 地图表征与服务预览检验

在完整几何图上，对 3 张留出测试地图分别采样。固定种子为 10000，每图每类 500 个样本。检验在服务模型内独立进行。

| 检验 | 控制与参考值 | 输出 |
|---|---|---|
| 体素空间表征<sup>[24]</sup><sup>[25]</sup> | 在开阔区和 LoS 状态变化的遮挡边界各采一类体素内非中心点。固定队友位置、负载和无线条件，比较体素中心查表与直接在采样坐标重算的速率和 PEB。 | 速率平均绝对误差、双方定位可用时的 PEB 平均绝对误差、定位可用性不一致率、预测达标样本数及其误判达标比例。 |
| 通信负载预览<sup>[25]</sup> | 固定本机候选位置，分别构造队友关联不变、接入、退出、换站四类。用固定参考负载及当前负载预览速率，参考值为移动结束后按真实联合位置和活跃状态重算的速率。 | 按变化类型比较两种预览的速率平均绝对误差、预测达标样本数及其误判达标比例。 |

两种预览均从各自的参考负载扣除本机在该参考状态下的关联，再计入本机候选位置的关联。误判达标指预测满足门限、参考值未达标，比例以预测达标样本数为分母。地图检验比较归一化前的物理量。

### 2.4 城市泛化与中断压力

**城市泛化。** 在各留出布局上独立建图，使用冻结的反事实 MAPPO 在同一批任务上与 MURM-A\*、几何贪心对比。轻量组含 3 张布局，每张 2 项任务。扩展组含 6 张布局，每张 4 项任务，共享的 6 项任务沿用同一条回放记录。新增 3 张布局的任务按共同可行性、安全和航向条件预先冻结，汇总时逐图等权，并单列新增布局结果。MURM-A\* 采用共同通定代价和固定无人机编号优先级。 [跨布局实验协议](../outputs/data/generalization/protocol.json)

**中断压力。** 使用 [压力场景清单](../configs/experiments/pressure_tasks.json)，保持 600×600 m 和共同几何安全约束，局部高楼区扩大到 300×300 m。两种方法统一关闭连续通定筛选，导航距离和续飞由纯几何图计算。反事实 MAPPO 使用主对比的已训练策略，MURM-A\* 按该图重新搜索。报告全员到达率、通定达标率、累计和最长连续中断，以及最差无人机表现。

### 2.5 参数与规模敏感性

| 因素 | 取值 | 对照口径 |
|---|---|---|
| 通信映射斜率 | 主值的 0.5、1、2 倍 | 单独修改斜率并用共同预算比较。统一按基准映射重算累计代价，同时给出物理服务指标。 |
| 通信及定位权重 | $(w_C,w_L)=(0,1),(0.25,0.75),(0.50,0.50),(0.75,0.25),(1,0)$ | 固定候选通定特征、连续通定可行图和 PEB 航线细化规则。以同一训练预算和任务评估两端单项赋权及中间三档，报告平均速率、平均三维 PEB、联合达标率和统一权重代价。 |
| 单站同步残差 RMS<sup>[16][27]</sup> | 20、50、100 ns | 依次为室外 UMi 公开评估名义值、3GPP 退化对照值和本文设定的压力值。各档绝对值上界取 2 倍 RMS，在同一几何轨迹上重算 PEB 及定位达标率。 |
| UAV 数量 | 2、3、4 架 | 固定 12 个站，按同一几何与安全条件复核起终点和联合路径。保持负载规则与 2 个邻机槽位，静态地图可复用。 |
| 基站数量<sup>[1]</sup> | 9、12、16 个 | 固定 3 架 UAV。9 站为 $x=(100,300,500)$、$y=(0,300,600)$ 的组合，中心站朝 $+x$。16 站沿两轴均在 $0,200,400,600$ m 布设。20 ms PRS 阶段和 1 ms 每站窗口固定，总保护余量分别为 11、8、4 ms。各部署重新建图，并按站数设置输入维度。 |

规模变化下报告各自的覆盖率、实际服务、同站共享频次、训练分支数和在线耗时。站数或机数变化可能使主实验任务的连续服务条件失效，按各规模复核公共任务，以完整几何图压力测试记录中断。整图留出测试保持 3 机 12 站，用于衡量固定输入维度下的场景泛化。

## 3 评价指标与结果展示

达标统计按在途无人机和飞行周期汇总，通信以周期平均速率 ≥ 1 Mbit/s 判定，定位以三维 PEB ≤ 50 m 判定。同一无人机在同一周期同时满足两个条件才计为联合达标。不可定位计入未达标，有限 PEB 的分位数同时给出样本数和不可定位比例。定位诊断从同一三维位置协方差下界分别求水平和垂直 PEB，以区分平面几何与高度观测的影响。每架无人机到达当步计入服务统计，之后只保留安全占位。中断时间按未达标周期数乘以 3 s 计算。

| 维度 | 记录与汇总 |
|---|---|
| 任务与轨迹 | 全员到达率、单机到达时刻、任务完成时间、航程和累计团队代价。未完成回合保留观测时长及已到达比例。完成时间与完成轨迹的累计代价按成功回合统计，并同时列出失败数。 |
| 通信与定位 | 周期平均下行吞吐率的均值、P5 和最小值，速率饱和比例，有限 PEB 中位数和 P95，不可定位比例，分别达标率及累计和最长连续中断时间。压力场景标出最差无人机。 |
| 安全与计算 | 最小连续机间距、安全筛选与到达保护干预、建图时间、实际交互数、反事实分支数和训练耗时。搜索记录初始规划耗时、扩展数及重规划次数。单周期控制计算时间累计观测构造、动作决策和安全执行检查，统计超过 50 ms 预算的比例。 |

速率饱和比例是在途且已关联的无人机中达到饱和 SINR 门限的机时样本数，除以全部在途机时样本数。按方法和任务记录饱和比例，与周期平均下行吞吐率的均值和 P5 一并报告。均值反映总体服务水平，P5 反映低速路段，饱和比例说明高 SINR 区间的吞吐率差异受到模型上限的影响。

每项指标先在图内各任务汇总，再对留出地图等权平均。正式多种子主对比在相同任务上计算反事实 MAPPO 各种子相对确定性搜索基线的差值，消融按共同种子配对。基于种子差值报告 95% 自助区间，并列出逐图结果。第 6 节的跨布局结果来自单个训练种子的冻结回放。

| 图表 | 展示内容 |
|---|---|
| 跨城任务论文图 | 图 1 为三维轨迹与高度剖面，图 2 为逐机吞吐率和三维 PEB 曲线，图 3 为三维 PEB 的经验累积分布，图 4 为通信和定位性能的分组柱状图。各机曲线绘至到达当步。表 1 汇总任务与服务指标。 |
| 跨布局汇总表 | 三种方法在 6 张留出布局上的任务、服务、航程和安全指标，另列新增 3 张布局的等权结果。 |
| 地图消融表 | 完整地图辅助组与服务特征置零组的配对差值及正式多种子结果的 95% 区间。 |
| 地图质量双子图 | 开阔区和遮挡边界的空间误差，四类负载变化下两种速率预览的误差。 |

## 4 公共参数与计算口径

表中固定参数位于公共 JSON 的 `parameters` 对象，导航先验及反事实排序的实验取值由实验配置的 `overrides.training` 指定。分组、检验条件及扫描值位于 `protocol`。数值采用 SI 单位，另行标注 dB、dBm 和角度。

### 4.1 场景与空间

| 参数 | 配置键 | 基准值 | 单位 | 取值依据 |
|---|---|---|---|---|
| 空域尺寸<sup>[6]</sup><sup>[20]</sup> | `scene.area_m` | [600, 600, 150] | m | **文献尺度/域设计**。两篇地图辅助规划论文均采用 600×600 m 水平场景。150 m 为本研究的地图垂直上界。 |
| 体素边长 | `scene.voxel_edge_m` | 5 | m | **仿真基准**。满足三维邻接动作的位移约束，精度与建图成本见表后说明。 |
| 建筑物数量<sup>[14]</sup> | `scene.building_count` | 108 | 栋 | **推导**。300栋/km²×0.36 km²=108栋。 |
| 基站数量<sup>[1]</sup> | `scene.bs_count` | 12 | 个 | **部署设计**。3×4独立单扇区站点，200 m矩形站距参考UMi尺度。站数为任务部署输入。 |
| 无人机数量<sup>[7]</sup> | `scene.uav_count` | 3 | 架 | **任务规模**。采用论文三机合作任务的规模作为可控基准。 |
| 基站高度<sup>[1]</sup> | `scene.bs_height_m` | 10 | m | **标准参考值**。TR 36.777表A.1-1的UMi-AV天线高度。 |
| 飞行带下界<sup>[1]</sup> | `scene.flight_height_min_m` | 60 | m | **任务高度约束**。位于 UMi-AV 空中分支适用域，最低体素中心为 62.5 m。 |
| 飞行带上界<sup>[8]</sup> | `scene.flight_height_max_m` | 120 | m | **任务高度约束**。参考论文的高度上限，最高体素中心为 117.5 m。 |
| 体素区域到建筑净空 | `scene.building_clearance_m` | 5 | m | **几何安全设计**。整个体素到建筑的净空要求，须与整段机体包络检查同时满足。 |
| 机体包络半径 | `scene.uav_body_radius_m` | 0.5 | m | **机体包络假设**。等效直径1 m，选定具体机型后应由含旋翼的外形尺寸核定。 |
| 建筑生成方式<sup>[14]</sup><sup>[19]</sup> | `scene.building_generation` | structured_random_urban | — | **文献方法适配**。12×9 矩形地块，每块一栋，建筑为长宽及中心位置可变的矩形。 |
| 普通区建筑高度瑞利尺度<sup>[14]</sup> | `scene.building_height_rayleigh_scale_m` | 20 | m | **文献参考值**。采用 Dense Urban 高度尺度。 |
| 高楼区建筑高度瑞利尺度<sup>[14]</sup> | `map_layouts.*.highrise_height_scale_m` | 50 | m | **文献尺度适配**。局部区域采用 Highrise Urban 高度尺度，全图沿用密集城区建筑总量和覆盖率。 |
| 局部高楼区水平尺寸 | 由 `map_layouts.*.highrise_district_m` 确定 | [170, 170] | m | **场景设计**。约占全图区 8.0%，高楼区位置随地图变化。另保留一张无高楼小区的训练地图。 |
| 高度分布截断上界 | `scene.building_height_upper_m` | 150 | m | **域设计**。在[6,150] m内按截断瑞利逆CDF采样。 |
| 平均单栋建筑占地及面积倍数<sup>[14]</sup><sup>[19]</sup> | 生成时派生 | 1666.67，倍数 [0.6, 1.4] | m²，— | **推导及场景设计**。平均占地为 180,000/108，采用成对面积偏差保留全图总占地。 |
| 最小生成道路间距<sup>[19]</sup> | `map_layouts.*.minimum_street_width_m` | 6 | m | **场景设计**。建筑轮廓间最小间距，逐体素和逐段判断无人机能否通过。 |
| 建筑轮廓及高度种子 | `map_layouts.*.footprint_seed`、`height_seed` | 见固定任务清单 | — | **复现设计**。生成后随整图冻结，独立于网络训练种子。对照训练地图 `service-map-3` 沿用公共高度种子 20261119。 |
| 网格原点 | `scene.grid_origin_m` | [0, 0, 0] | m | **几何定义**。体素中心=(索引+0.5)×5 m。不作隐藏平移。 |
| 边界规则 | `scene.grid_boundary_rule` | whole_cell_inside | — | **固定协议**。整个体素须位于空域内。 |
| 建筑覆盖率<sup>[14]</sup> | `scene.building_coverage_ratio` | 0.5 | — | **文献参考值**。表I的Dense Urban建筑覆盖率。 |
| 建筑密度<sup>[14]</sup> | `scene.building_density_per_km2` | 300 | 栋/km² | **文献参考值**。表I的Dense Urban建筑密度。 |
| 高度分布截断下界 | `scene.building_height_lower_m` | 6 | m | **域设计**。选择至少两层量级的建筑高度下界，属于本文街区输入。 |
| 建筑网格列数与行数<sup>[14]</sup> | `scene.building_grid_shape` | [12, 9] | 个 | **布局设计**。矩形曼哈顿街区的列数和行数，乘积为108。 |
| 相邻基站间距<sup>[1]</sup> | `scene.bs_spacing_m` | 200 | m | **标准尺度适配**。采用UMi 200 m站距量级，矩形布站属于本文部署。 |

保留全部三维邻接方向时，最大邻接位移 $\sqrt{3}h$ 受单周期 10 m 位移上限约束，体素边长上限约为 5.77 m。借鉴 [25] 的多尺度对照思路，在同一批留出坐标上检验七档分辨率。5 m 和 3 m 在遮挡边界的达标判断错误分别为 53 和 49 个，平均离线建图用时分别为 2.30 和 10.61 s。综合位移约束、表征精度与建图开销，主实验采用 5 m 作为统一基准。轨迹服务达标按各周期实际联合位置和负载复算判定。

600×600 m 的水平面积为 0.36 km²。密集城区参数给出 108 栋建筑和 180,000 m² 建筑占地。12×9 个地块分别为 50 m×66.6667 m。按 [19] 的结构化随机城区方法布置矩形建筑。每栋建筑占地在平均值的 0.6 至 1.4 倍内取样，以成对偏差使总占地保持 180,000 m²。

设第 $i$ 栋建筑占地为 $A_i$，长宽为 $W_i=\sqrt{A_i}\,u_i$ 和 $D_i=A_i/W_i$。形状因子 $u_i$ 在 [0.5,1.5] 与地块可容纳区间的交集内均匀抽样，建筑中心在剩余空间内偏移，相邻地块的建筑间距至少 6 m。按建筑中心是否落入当图的局部高楼区，选取 50 m 或 20 m 的高度瑞利尺度，在 [6,150] m 内条件抽样 [14]。底图种子、高楼区和任务坐标见第 1 节。

### 4.2 时序、运动与安全

#### 4.2.1 四阶段时序

| 参数 | 配置键 | 基准值 | 单位 | 取值依据 |
|---|---|---|---|---|
| 周期总时长 | `timing.cycle_s` | 3 | s | **协议设计**。停走式服务周期，逐阶段累计时长。 |
| 控制与决策 | `timing.control_s` | 0.1 | s | **协议预算**。含控制消息交付与候选查询、安全检查，需计时验收。 |
| 同步移动<sup>[7]</sup> | `timing.move_s` | 2 | s | **运动约束适配**。最长邻接位移8.6603 m，2 s内的速度4.3301 m/s低于5 m/s。 |
| 定位阶段<sup>[15]</sup> | `timing.positioning_s` | 0.02 | s | **时分协议设计**。12站各1 ms测量窗口，加8 ms总保护余量。 |
| 数据传输 | `timing.data_s` | 0.88 | s | **推导**。3−0.1−2−0.02=0.88 s，数据占比29.333%。 |
| 每站PRS发送窗口<sup>[15]</sup> | `timing.prs_per_bs_s` | 0.001 | s | **标准时间尺度适配**。单个正常CP子帧窗口。有效测量能量只累计其中PRS符号。 |
| 全部站切换及保护余量 | `timing.prs_guard_total_s` | 0.008 | s | **推导/设计**。12×1 ms+8 ms=20 ms。8 ms是总余量，不是逐站重复加入。 |
| 控制消息交付上界 | `timing.control_delivery_bound_s` | 0.05 | s | **系统假设**。与计算预算共同落在100 ms控制阶段。 |
| 控制计算预算 | `timing.control_compute_budget_s` | 0.05 | s | **系统设计**。交付50 ms+计算50 ms。需要实现后检查，不预先保证硬件时延。 |
| 独立控制信道覆盖半径 | `timing.control_coverage_radius_m` | 1000 | m | **几何覆盖假设**。控制服务的几何范围。链路可靠交付与时钟校正仍需独立假设或验证。 |

#### 4.2.2 运动与连续安全执行

| 参数 | 配置键 | 基准值 | 单位 | 取值依据 |
|---|---|---|---|---|
| 最大飞行速度<sup>[7]</sup> | `motion.max_speed_m_s` | 5 | m/s | **论文尺度适配**。用论文5 m/s作为规划速度上限，低于具体机型极限的要求需另核定。 |
| 中心最小机间距 | `motion.min_separation_m` | 10 | m | **安全裕量设计**。相对1 m等效机体直径预留9 m，针对准确位置模型的中心间距。 |
| 到达容差半径 | `motion.arrival_radius_m` | 0 | m | **任务定义**。准确到达给定目标体素中心。不设置到达奖励。 |
| 动作数量 | `motion.action_count` | 27 | 个 | **理论定义**。0悬停，其余按(dx,dy,dz)字典序枚举{-1,0,1}³并排除零向量。 |
| 安全接受顺序<sup>[12]</sup> | `motion.shield_order` | uav_id_ascending | — | **固定协议**。全联合动作先检查，失败后从全员悬停起按编号逐机接受。 |
| 到达保护 | `arrival_guard`、`protocol.arrival` | 开启，保留期限内安全续飞方案 | — | **实验控制**。安全筛选后按剩余周期检查联合方案，必要时采用公共续飞方案。使用第 2 节规定的共同可行图。 |
| 到达后处理 | `motion.arrived_behavior` | hover_and_exit_next_load | — | **理论定义**。到达当步参与服务。下一周期退出负载但保持占位。 |
| 运动段建筑膨胀量 | `motion.segment_obstacle_inflation_m` | 5.5 | m | **推导**。净空5+机体半径0.5。采用膨胀AABB与直线段求交作保守检查。 |

每周期先控制、再移动、再定位和通信。12 个站依次各使用 1 ms PRS 窗口，每站后均加入 8/12 ms 保护间隔。20 ms 定位阶段属于本文协议设置。LTE 规范用于定义窗口内的资源映射，3 s 是轨迹决策周期。名义发送时刻存于 `derived.prs_nominal_tx_offsets_in_cycle_s`，TDOA 构造前扣除名义发送偏移。5 m 网格的最远邻接位移为 8.6603 m，2 s 移动窗口对应最大所需速度 4.3301 m/s。飞行带内有效中心高度为 62.5、67.5、…、117.5 m。

### 4.3 通信链路与固定协议

| 参数 | 配置键 | 基准值 | 单位 | 取值依据 |
|---|---|---|---|---|
| 载波频率<sup>[1]</sup> | `radio.carrier_hz` | 2000000000 | Hz | **文献值**。UMi-AV参考载频。路损公式须先换算为2 GHz。 |
| 通信噪声/调度带宽<sup>[1]</sup> | `radio.data_bandwidth_hz` | 10000000 | Hz | **文献值**。固定10 MHz。站内TDMA不是再除以用户数后另算噪声带宽。 |
| 数据频谱效率上限<sup>[26]</sup> | `radio.max_data_spectral_efficiency_bps_hz` | 3.4 | bit/(s·Hz) | **标准参考值**。单流 E-UTRA TDD 下行频谱效率饱和值。 |
| 数据链路实现因子<sup>[26]</sup> | `radio.data_spectral_efficiency_factor` | 0.6 | — | **标准参考值**。乘中间区间的 Shannon 频谱效率。 |
| 数据解码 SINR 门限<sup>[26]</sup> | `radio.data_sinr_min_db` | −4.5 | dB | **标准参考值**。低于门限时数据速率为零。 |
| 数据饱和 SINR 门限<sup>[26]</sup> | `radio.data_sinr_saturation_db` | 16.72 | dB | **标准参考值**。达到门限时频谱效率取饱和值。 |
| PRS接收噪声带宽<sup>[2]</sup> | `radio.prs_noise_bandwidth_hz` | 10000000 | Hz | **文献值/设计**。10 MHz为允许配置。与通信相同接收噪声带宽。 |
| 统一基站总发射功率<sup>[1]</sup> | `radio.bs_total_tx_dbm` | 41 | dBm | **标准尺度适配**。每个独立单扇区站点的等效端口总功率，两阶段相同，阵列权重单位范数。 |
| 热噪声功率谱密度 | `radio.noise_psd_dbm_hz` | -174 | dBm/Hz | **物理推导**。由N0=kBT、T约290 K得到−173.98 dBm/Hz，取−174。 |
| 接收机噪声系数<sup>[1]</sup> | `radio.receiver_noise_figure_db` | 9 | dB | **文献值**。空中UE接收端9 dB，不误用基站接收端5 dB。 |
| 固定接收天线增益<sup>[1]</sup> | `radio.rx_antenna_gain_dbi` | 0 | dBi | **文献假设**。各向同性空中UE接收天线。 |
| 门限对应的无干扰SNR | `radio.minimum_access_snr_db` | 5 | dB | **接入设计**。按宽带接收功率设置初筛，实际数据SINR还取决于活动干扰站。 |
| 总接收功率接入门限 | `radio.access_power_threshold_dbm` | -90 | dBm | **推导**。宽带噪声−95 dBm+5 dB。不是每RE的RSRP。 |
| 条件路损<sup>[1]</sup> | `radio.propagation_model` | 3gpp_tr_36_777_umi_av | — | **文献模型**。使用理论2.2的两处max与GHz单位。 |
| 服务站选择 | `radio.association` | strongest_accessible_power_tie_lowest_id | — | **固定协议**。包含NLoS通信站。并列取最小编号。 |
| 站内调度 | `radio.data_scheduling` | equal_time_tdma_full_bandwidth | — | **固定协议**。跨站同频并发、空站静默，计入所有活跃站干扰。 |
| PRS调度<sup>[15]</sup> | `radio.prs_scheduling` | sequential_bs_broadcast | — | **协议设计**。12站顺序广播，波形资源按LTE PRS结构作系统级标定。 |
| 阴影<sup>[1]</sup> | `radio.shadowing_enabled` | 关闭 | — | **标称图范围**。本基准评估地图条件下的标称服务，空间阴影属于待扩展的环境扰动。 |
| 快衰落<sup>[1]</sup> | `radio.fast_fading_enabled` | 关闭 | — | **标称图范围**。对给定标称链路计算服务，精细时变衰落另行校核。 |
| 额外硬通信距离截断 | `radio.hard_distance_cutoff_enabled` | 关闭 | — | **理论定义**。覆盖由传播与接入门限共同决定。4 km只是模型适用域。 |
| 基站天线模型<sup>[1]</sup><sup>[17]</sup> | `radio.tx_antenna_model` | 3gpp_element_vertical_ula | — | **标准模型适配**。采用标准单阵元方向图和固定垂直ULA，等效单流功率模型。 |
| 阵元最大增益<sup>[17]</sup> | `radio.tx_element_max_gain_dbi` | 8 | dBi | **标准参考值**。TR 38.901表7.3-1。 |
| 阵元水平半功率波束宽度<sup>[17]</sup> | `radio.tx_element_horizontal_3db_deg` | 65 | ° | **标准参考值**。TR 38.901表7.3-1。 |
| 阵元垂直半功率波束宽度<sup>[17]</sup> | `radio.tx_element_vertical_3db_deg` | 65 | ° | **标准参考值**。TR 38.901表7.3-1。 |
| 阵元最大衰减<sup>[17]</sup> | `radio.tx_element_max_attenuation_db` | 30 | dB | **标准参考值**。水平、垂直及合成衰减上限取30 dB。 |
| 垂直阵元数<sup>[1]</sup> | `radio.tx_vertical_elements` | 8 | 个 | **标准参考值**。TR 36.777表A.1-1的非FD-MIMO垂直阵列尺度。 |
| 垂直阵元间距<sup>[1]</sup> | `radio.tx_vertical_spacing_lambda` | 0.8 | 波长 | **标准参考值**。TR 36.777表A.1-1的0.8λ。 |
| 固定电下倾角<sup>[1]</sup> | `radio.tx_electrical_downtilt_deg` | 14 | ° | **标准参考值**。TR 36.777表C.1-1的UMi天顶角104°，即下倾14°。 |
| 固定水平朝向规则 | `radio.tx_azimuth_rule` | toward_scene_center | — | **站点朝向设计**。各站水平朝向街区中心，三维坐标与朝向一并冻结。 |
| 背景地面用户数 | `radio.ground_background_users` | 0 | 个 | **专网业务假设**。该封闭网络只接入任务无人机。空站的数据资源静默，定位按固定时序广播。 |

站址在东西方向取 100、300、500 m，南北方向取 0、200、400、600 m。每个站独立建模，天线高度为 10 m。方位角从 +x 轴朝 +y 轴计，按站点指向街区中心的方位冻结。令 θ 为站点看向 UAV 的天顶角，φ 为相对站点朝向的水平偏角，取值范围为 [−180°,180°)。按 [1][17] 计算总发射增益。

$$
g_m^{\mathrm{tx}}=8-\min\left\{12(\phi/65)^2+12[(\theta-90)/65]^2,30\right\}
+10\log_{10}\left(\frac{1}{8}\left|\sum_{k=0}^{7}e^{j2\pi\,0.8k(\cos\theta-\cos104^\circ)}\right|^2\right).
$$

方向增益按理论式 (2.2g) 计入链路增益。41 dBm 统一指单扇区站的阵列端口合计功率，功率由单位范数的阵列权重分配。排列和朝向为任务部署假设，几何 LoS/NLoS 决定使用哪一路径损耗分支。

10 MHz 带宽、9 dB 噪声系数下，接收噪声为 \(-174+10\log_{10}(10^7)+9=-95\) dBm。按 5 dB 标称无干扰 SNR 作接入初筛，对应总接收功率门限为 −90 dBm。数据 SINR 计入其他活跃站干扰。接入门限用于选择基站，数据解码门限用于结算服务。仿真为只有任务 UAV 接入的封闭网络。

数据链路采用 3GPP TR 36.942 附录 A.4、表 A.5 的 E-UTRA TDD 共存评估下行参考曲线 [26]。SINR 低于 −4.5 dB 时频谱效率为零，中间区间采用实现因子为 0.6 的 Shannon 近似，达到 16.72 dB 后频谱效率饱和为 3.4 bit/(s·Hz)。高 SINR 平台对应参考链路自适应模型的最高调制编码档位。按 10 MHz 带宽、0.88 s 数据阶段和 3 s 周期，若同站有 $N$ 架无人机等时 TDMA，单机的周期平均下行吞吐率饱和值为

$$
\bar R_{\mathrm{sat}}(N) = 3.4 \times 10 \times \frac{0.88}{3} \times \frac{1}{N}
\quad [\mathrm{Mbit/s}].
$$

同站有 1、2、3 架无人机时，饱和值分别为 9.97、4.99、3.32 Mbit/s。图表采用“周期平均下行吞吐率”表述。若采用 5G NR 下行部署假设，需根据 NR 调制编码与目标传输块误块率选用对应的 SINR–吞吐率曲线，并统一复核各方法的速率和饱和比例 [28]。

### 4.4 PRS 与 TDOA 定位

| 参数 | 配置键 | 基准值 | 单位 | 取值依据 |
|---|---|---|---|---|
| 光速 | `positioning.c_m_s` | 299792458 | m/s | **物理常数**。真空光速精确值。 |
| 等效矩形谱占用带宽<sup>[3]</sup><sup>[15]</sup> | `positioning.equivalent_occupied_bandwidth_hz` | 9000000 | Hz | **标准资源跨度**。50 RB×12×15 kHz=9 MHz，RMS带宽按实际PRS频点二阶中心矩标定。 |
| 系数参考子载波间隔<sup>[15]</sup> | `positioning.reference_subcarrier_spacing_hz` | 15000 | Hz | **标准参考值**。LTE PRS的15 kHz子载波间隔。 |
| 固定有效观测时间<sup>[15]</sup> | `positioning.effective_observation_s` | 0.00053333333333 | s | **推导**。正常CP、1或2 PBCH端口结构，共8个PRS符号，每符号有效时长1/15 kHz。 |
| 等效RMS带宽<sup>[2]</sup><sup>[15]</sup> | `positioning.rms_bandwidth_hz` | 2604444.5185 | Hz | **离线标定**。采用50 RB实际PRS频点，扣除DC映射并消去每符号未知常相位，取8符号二阶中心矩均值的平方根。 |
| 固定PRS测距系数<sup>[2]</sup><sup>[15]</sup> | `positioning.kappa_prs_m2` | 0.031464636947 | m² | **条件推导**。由PRS频点与8符号能量计算，全部有效PRS RE的瞬时总功率固定为统一站功率。 |
| 单站同步残差标准差<sup>[27]</sup> | `positioning.sync_residual_std_s` | 2e-08 | s | 采用室外 UMi DL-TDOA 公开评估中的 20 ns RMS 工况，PEB 用二阶矩匹配高斯近似。 |
| 站间同步残差相关系数<sup>[16]</sup> | `positioning.sync_cross_station_correlation` | 0 | — | **统计假设**。各站同步残差相互独立，TDOA差分仍保留公共参考站相关项。 |
| 最少有效定位站数<sup>[4]</sup> | `positioning.min_anchor_count` | 4 | 个 | **三维可辨识必要条件**。还需信息矩阵满列秩。 |
| 定位站集合<sup>[2]</sup><sup>[4]</sup> | `positioning.anchor_selection` | accessible_geometric_los_first_path_resolvable | — | **理论假设**。复用总接收功率门限。LoS首径可分辨为独立假设。 |
| 公共参考站<sup>[2]</sup> | `positioning.reference_anchor` | lowest_original_bs_id | — | **固定协议**。选有效定位集合中原始编号最小者。 |
| NLoS测距<sup>[4]</sup> | `positioning.nlos_ranging_enabled` | 关闭 | — | **理论范围**。NLoS仅保留通信与干扰，不将未知偏差当零均值噪声。 |
| 扣除已知发送时刻差<sup>[2]</sup> | `positioning.subtract_nominal_tx_times` | 开启 | — | **TDOA定义**。顺序PRS不可直接拿接收到达时间相减。 |
| 定位阶段未校正接收钟漂移 | `positioning.receiver_clock_drift_s_per_s` | 0 | s/s | **理想校正假设**。公共接收时钟偏差可未知但阶段内恒定。0漂移不是实测器件规格。 |
| 实际生成测距噪声样本 | `positioning.sample_measurement_noise` | 关闭 | — | **系统层设置**。基准直接计算条件PEB。同步残差仍以非零方差计入R。 |
| PRS资源块数<sup>[3]</sup><sup>[15]</sup> | `positioning.prs_resource_blocks` | 50 | 个 | **标准参考值**。10 MHz LTE的资源块数。 |
| 每站窗口有效PRS符号数<sup>[15]</sup> | `positioning.prs_symbols_per_window` | 8 | 个 | **标准结构适配**。采用正常CP、1或2 PBCH端口，选择无同步/广播信号冲突的定位子帧。 |
| PRS符号索引<sup>[15]</sup> | `positioning.prs_active_symbol_ids` | [3, 5, 6, 8, 9, 10, 12, 13] | — | **标准参考值**。子帧内从0计数的PRS符号索引。 |
| PRS频域间隔<sup>[15]</sup> | `positioning.prs_frequency_reuse` | 6 | 子载波 | **标准参考值**。频域间隔6个子载波，影响占用RE和能量口径。 |
| PCI对6取模 | `positioning.prs_pci_mod6` | 0 | — | **固定协议**。各站PCI为6的倍数，顺序发送保证区分，相同频移便于统一标定系数。 |
| PRS观测模型<sup>[2]</sup> | `positioning.prs_noise_model` | awgn_with_independent_symbol_phase | — | **观测假设**。各PRS符号提供独立AWGN时延信息，按符号求和。 |
| 同步残差绝对值上界<sup>[16]</sup> | `positioning.sync_max_abs_error_s` | 4e-08 | s | 按 TR 38.855 的两倍 RMS 截断规则取 40 ns。 |
| 同步残差参考分布<sup>[16][27]</sup> | `positioning.sync_distribution` | rms_matched_truncated_normal | — | 各站残差独立。按截断后 RMS 为 20 ns、截断区间为 ±40 ns 匹配基础高斯尺度。 |

取 10 MHz LTE 对应的 50 RB，正常 CP、1 或 2 个 PBCH 天线端口，并选用无 PBCH/PSS/SSS 资源冲突的参考子帧。按 TS 36.211 第 6.10.4.2 节离线提取 8 个 PRS 符号的有效子载波。每个有效符号含 100 个等功率 PRS RE，符号内总 PRS 端口功率取 41 dBm，与数据阶段的站功率一致。各站 PCI 取不同的 6 的倍数，采用相同频移。其余时频资源及保护时间不计入定位能量。系统运行时使用标定系数计算条件 PEB。

以各有效符号的未知常相位作为干扰参数，设第 \(l\) 个符号有效频点为 \(f_{l,k}\)，其平均值为 \(\bar f_l\)。用等功率模型求频率二阶中心矩，再按符号求和 [2][15]

$$
\beta_{\mathrm{rms}}^2=\frac{1}{8\cdot100}\sum_{l=1}^{8}\sum_{k=1}^{100}\bigl(f_{l,k}-\bar f_l\bigr)^2,\qquad
T_{\mathrm{eff}}=\frac{8}{15000}\,\mathrm{s}.
$$

以 \(\rho\) 表示 10 MHz 上的接收功率 SNR，则能量 SNR 为 \(\rho B_pT_{\mathrm{eff}}\)，且

$$
\kappa_{\mathrm{PRS}}=\frac{c^2}{8\pi^2\beta_{\mathrm{rms}}^2 B_pT_{\mathrm{eff}}},\qquad
\sigma_{\mathrm{range}}^2=\frac{\kappa_{\mathrm{PRS}}}{\rho}+c^2s_m^2.
$$

按冻结频点得到 βRMS=2.604445 MHz、κPRS=0.03146464 m²。该值对应表中 PRS 资源与功率条件。改变有效资源或 PRS 功率口径时重新标定系数。

单站同步残差在名义工况下取 20 ns RMS。该参数参考室外 UMi DL-TDOA 公开评估，作为协调同步基站的系统级仿真假设 [27]。依据 TR 38.855 的两倍 RMS 截断规则 [16]，截断区间取 ±40 ns，二阶矩匹配所得截断前高斯标准差约 27.5580 ns。系统级 PEB 采用同方差高斯近似，每站同步距离误差标准差约 5.996 m，方差约 35.95 m²。独立站残差经公共参考站作差后，在差分协方差中产生非对角项。

在几何 LoS、接收功率达门限且首径可分辨的模型条件下，至少需要四个有效站，且定位信息矩阵须满秩。几何退化时记 PEB 为正无穷。50 m 是本任务选取的辅助定位需求门限，比较对象为模型计算的 PEB。

### 4.5 服务评分映射与任务代价

| 参数 | 配置键 | 基准值 | 单位 | 取值依据 |
|---|---|---|---|---|
| 最低周期平均通信需求 | `fingerprint.required_rate_bps` | 1000000 | bit/s | **任务服务要求**。定义任务业务的周期平均速率要求，达标率按该预先固定门限统计。 |
| 最大允许PEB | `fingerprint.required_peb_m` | 50 | m | **任务服务要求**。设为粗粒度辅助位置服务的PEB需求，统一用于对比。 |
| 通信映射偏移 | `fingerprint.delta_rate_bps` | 0 | bit/s | **设计**。最小偏移基准，满足0≤δC<Rreq。 |
| 定位映射偏移 | `fingerprint.delta_peb_m` | 0 | m | **设计**。最小偏移基准，满足δL≥0。 |
| 通信Sigmoid斜率 | `fingerprint.alpha_rate_per_bps` | 3.8817938999e-07 | (bit/s)⁻¹ | **训练集标定**。零点校正后令训练几何路线的周期速率第95百分位映射为0.95。 |
| 误差倒数Sigmoid斜率 | `fingerprint.alpha_inverse_peb_m` | 59.09042659 | m | **训练集标定**。将有限 PEB 第 10 百分位 13.4112 m 映射到 0.95。 |
| 运行时自动标定 | `fingerprint.auto_calibration` | 关闭 | — | **实验控制**。主对照及所有留出地图使用同一组冻结门限、偏移、斜率和权重。 |
| 通信偏好权重<sup>[10]</sup> | `fingerprint.communication_weight` | 0.5 | — | **目标设计**。对两类归一化服务采用均衡偏好，和为1。 |
| 定位偏好权重<sup>[10]</sup> | `fingerprint.localization_weight` | 0.5 | — | **目标设计**。对两类归一化服务采用均衡偏好，和为1。 |
| 时间—服务权衡系数 | `fingerprint.time_service_lambda` | 1 | — | **目标设计**。单周期服务欠缺最大成本与单位时间成本同量级。ct∈[活跃比例,2×活跃比例]。 |

通信和定位需求分别取 1 Mbit/s 和 50 m。理论式 (2.5b)–(2.5e) 的两个偏移均取零。以训练任务在纯几何图上的周期速率第 95 百分位 $R_{95}=9.97333333\ \mathrm{Mbit/s}$ 为参考，求解零点校正映射 $\Phi_C(R_{95})=0.95$，得到 $\alpha_C=3.8817938999\times10^{-7}\ (\mathrm{bit/s})^{-1}$。在同批轨迹的 750 个有限 PEB 样本中，取第 10 百分位 13.4112 m，将其误差倒数的零点校正评分设为 0.95，得到 $\alpha_L=59.09042659\ \mathrm{m}$。两类权重各为 0.5，时间与服务权衡系数 $\lambda=1$。验证、测试及方法消融使用同一组参数，逐周期达标按归一化前的速率与 PEB 判定。

## 5 反事实 MAPPO 参数与复现设置

### 5.1 局部观测与集中状态

| 参数 | 配置键 | 基准值 | 单位 | 取值依据 |
|---|---|---|---|---|
| 邻机观测半径 | `observation.neighbor_radius_m` | 100 | m | **安全/观测设计**。大于dsafe+2vmaxτmove=30 m。安全端仍检查全部UAV。 |
| 邻机槽位数 | `observation.neighbor_slots` | 2 | 个 | **推导**。三机任务最多两个其他UAV，远于观测半径则补零。 |
| 导航距离输入尺度 | `observation.navigation_scale_m` | 1000 | m | **数值设计**。候选导航距离除1000，不改物理目标或奖励。 |
| Actor输入维数 | `observation.actor_input_dim` | 138 | 维 | **推导**。自身及目标7+动作槽27×4+邻机2×5+站点负载12+剩余周期1。关闭到达保护时为137维。 |
| Critic输入维数 | `observation.critic_input_dim` | 22 | 维 | **网络输入设计**。位置9+目标9+活跃3+剩余周期1。关闭到达保护时为21维。完整转移快照另外保存安全续飞方案。 |
| 无效槽填充值 | `observation.pad_value` | 0 | — | **数值定义**。每槽保留有效标志，零不冒充有效邻机。 |

Actor 的 27 个动作槽分别包含可行标志、候选位置至目标的剩余导航距离、候选通信服务评分和候选定位服务评分。坐标按地图尺寸归一化，导航距离除以 1000 m，站点负载除以 UAV 数量，剩余周期除以 256。集中 Critic 以 22 维特征近似状态价值。实际与反事实转移使用完整快照，包括已保留的安全续飞方案，并从同一快照分别计算。

### 5.2 网络、采样与反事实更新

| 参数 | 配置键 | 基准值 | 单位 | 取值依据 |
|---|---|---|---|---|
| 每回合人工采样上限<sup>[11]</sup> | `training.episode_step_cap` | 256 | 周期 | **采样截断设计**。回合内最多256周期，地图可行路径预检后核对，截断时价值bootstrap。 |
| 并行环境数 | `training.parallel_envs` | 1 | 个 | **执行设计**。单环境顺序采样，累计4096联合步后更新。 |
| 折扣因子 | `training.gamma` | 1 | — | **目标推导**。与理论未折扣累计成本一致。 |
| GAE参数<sup>[9]</sup> | `training.gae_lambda` | 0.95 | — | **文献实现值**。作者公开实现可执行默认值。 |
| PPO裁剪系数<sup>[9]</sup> | `training.clip_epsilon` | 0.2 | — | **文献实现值**。作者公开实现默认值。 |
| Actor学习率<sup>[7]</sup><sup>[9]</sup> | `training.actor_learning_rate` | 0.0005 | — | **文献实现值**。采用MAPPO公开实现和Gao等的学习率。 |
| Critic学习率<sup>[9]</sup> | `training.critic_learning_rate` | 0.0005 | — | **文献实现值**。按作者实现可执行默认值。 |
| 每次更新轮数<sup>[5]</sup> | `training.ppo_epochs` | 10 | 轮 | **论文建议适配**。按论文第5.3节困难任务的更新轮数建议选10。 |
| 每轮小批次数<sup>[9]</sup> | `training.mini_batches_per_epoch` | 1 | 个 | **文献实现值**。全批更新一次。本基准不另设小批量样本数。 |
| 熵系数<sup>[9]</sup> | `training.entropy_coefficient` | 0.01 | — | **文献实现值**。熵项只属于训练正则，不计入环境任务成本。 |
| 价值损失系数<sup>[9]</sup> | `training.value_loss_coefficient` | 1 | — | **文献实现值**。采用作者发布的可执行默认值。 |
| 全局梯度范数上限<sup>[9]</sup> | `training.max_gradient_norm` | 10 | — | **文献实现值**。采用作者发布的可执行默认值。 |
| Actor/Critic隐藏层宽度<sup>[9]</sup><sup>[18]</sup> | `training.hidden_widths` | [64, 64] | 节点 | **作者实现参考**。hidden_size=64，输入隐藏层加layer_N=1个隐藏层，共两层。 |
| 隐藏层激活<sup>[9]</sup><sup>[18]</sup> | `training.activation` | relu | — | **作者实现参考**。MLP采用ReLU激活。 |
| 共享策略<sup>[5]</sup> | `training.shared_actor` | 开启 | — | **方法设置**。同构UAV共享参数。 |
| 集中价值网络<sup>[5]</sup> | `training.centralized_critic` | 开启 | — | **方法设置**。仅训练使用。 |
| 循环策略网络 | `training.recurrent_policy` | 关闭 | — | **理论设置**。采用无记忆 MLP。 |
| 优化器<sup>[13]</sup> | `training.optimizer` | adam | — | **文献方法**。独立优化actor与critic。 |
| Adam一、二阶矩系数<sup>[13]</sup> | `training.adam_betas` | [0.9, 0.999] | — | **文献值**。Adam原文推荐系数。 |
| Adam数值稳定项<sup>[9]</sup> | `training.adam_epsilon` | 1e-05 | — | **公开实现值**。采用on-policy opti_eps。 |
| 权重衰减<sup>[9]</sup> | `training.weight_decay` | 0 | — | **公开实现值**。固定关闭。 |
| 正交初始化隐藏层gain<sup>[5]</sup><sup>[9]</sup> | `training.hidden_init_gain` | 1.4142135624 | — | **实现设计**。ReLU下采用√2。 |
| Actor输出层初始化gain<sup>[9]</sup> | `training.actor_output_init_gain` | 0.01 | — | **公开实现值**。小初始logits。 |
| Critic输出层初始化gain<sup>[5]</sup> | `training.critic_output_init_gain` | 1 | — | **实现设计**。线性价值输出层。 |
| 网络偏置初值<sup>[9]</sup> | `training.bias_initial_value` | 0 | — | **公开实现设置**。所有层偏置初始化为0。 |
| 优势标准化<sup>[5]</sup> | `training.advantage_normalization` | 开启 | — | **方法设置**。按更新批次有效actor样本标准化。 |
| 价值目标归一化<sup>[5]</sup> | `training.value_normalization` | 开启 | — | **文献建议**。critic内部归一化。bootstrap前反归一化，环境奖励保持原定义。 |
| 裁剪价值损失<sup>[9]</sup> | `training.clipped_value_loss` | 开启 | — | **作者实现参考**。采用作者默认裁剪价值损失，裁剪系数使用clip_epsilon。 |
| 输入LayerNorm<sup>[9]</sup><sup>[18]</sup> | `training.feature_layer_norm` | 开启 | — | **作者实现参考**。作者默认对输入应用LayerNorm，输入前仍按物理尺度规范化。 |
| 线性学习率退火<sup>[9]</sup> | `training.linear_lr_decay` | 关闭 | — | **公开实现值**。两学习率固定。 |
| 人工截断保留末状态价值<sup>[11]</sup> | `training.bootstrap_on_truncation` | 开启 | — | **方法要求**。全员到达价值为0，截断价值不置0。 |
| 剔除到达者Actor无效样本<sup>[5]</sup><sup>[9]</sup> | `training.exclude_inactive_actor_samples` | 开启 | — | **方法适配**。已到达机仅悬停。联合critic样本仍保留。 |
| 到达额外奖励 | `training.arrival_bonus` | 0 | — | **目标定义**。rt=−ct，不额外塑形。 |
| 碰撞额外惩罚<sup>[12]</sup> | `training.collision_penalty` | 0 | — | **安全定义**。由安全筛选保证条件模型内安全。记录干预不奖励惩罚。 |
| 推进能耗奖励权重 | `training.energy_reward_weight` | 0 | — | **研究范围**。当前目标不含推进能耗。 |
| 导航先验权重、剩余航程容差 | `training.navigation_logit_weight`、`training.navigation_slack_m` | 4.0、1.25 | —、m | **策略设置**。用于 Actor 的候选动作分数与可接受动作范围。 |
| 反事实排序损失权重 | `training.counterfactual_ranking_weight` | 0.5 | — | **训练设置**。用反事实分支估值为可接受动作排序。 |
| 课程训练 | `training.curriculum_enabled` | 关闭 | — | **实验控制**。学习策略从指定随机初始化和正式训练任务开始。 |
| 隐藏层LayerNorm<sup>[18]</sup> | `training.hidden_layer_norm` | 开启 | — | **作者实现参考**。每个隐藏层后应用LayerNorm。 |
| 每个种子实际训练联合步数 | `training.total_joint_steps` | 204800 | 步 | **预设对照预算**。4096 步×50 次更新。反事实分支另外计数与计时。 |
| 每次更新联合采样步数<sup>[5]</sup> | `training.rollout_steps_per_update` | 4096 | 步 | **采样设计**。批次可跨多个完成或截断回合，最多含 12288 个有效机时样本。 |
| Huber价值损失<sup>[9]</sup> | `training.use_huber_loss` | 开启 | — | **作者实现参考**。价值回归使用作者默认Huber形式。 |
| Huber转折点<sup>[9]</sup> | `training.huber_delta` | 10 | — | **作者实现参考**。Huber转折点10。 |
| 反事实枚举<sup>[21]</sup><sup>[22]</sup> | `protocol.counterfactual.alternative_rule` | 逐架活跃 UAV 枚举全部允许候选动作 | — | **理论式 (2.7g)**。固定其他 UAV 的原候选动作，使用同一决策前快照回算安全执行、下一状态和团队奖励。 |
| 单步追加分支上限 | 由动作数与活跃机数推导 | 78 | 分支/联合步 | **理论上界**。实际分支复用，合计至多 $1+3(27-1)=79$ 次联合评估。掩码和活跃状态缩小枚举集合。 |
| Actor 与 Critic 训练目标<sup>[21]</sup><sup>[23]</sup> | 见理论式 (2.7g)–(2.7h) | Actor 优势 $\widehat G_t-B_{n,t}$，Critic 拟合 $\widehat G_t$ | — | **方法定义**。使用当轮采样策略的掩码概率和采样价值网络的反归一化输出。PPO 更新期间冻结目标及基准。 |

训练任务按种子洗牌，每轮遍历六项。环境执行安全筛选后的动作，采样缓存保存 Actor 实际抽取的候选动作及其旧策略概率。人工截断使用末状态价值，优势递推在回合重置处断开。反事实分支从同一快照只替换一架活跃 UAV 的候选动作，重新判定实际执行段、负载及整个团队的服务。对真终止分支将后续价值置零，人工截断分支按同一自举口径处理。模型枚举只在集中训练时发生，记录每次更新分支数及总耗时。

### 5.3 数值计算

| 参数 | 配置键 | 基准值 | 单位 | 取值依据 |
|---|---|---|---|---|
| 几何/无线/PEB计算精度 | `numerics.geometry_dtype` | float64 | — | **数值设计**。避免三维定位矩阵病态时float32误判。 |
| 网络计算精度 | `numerics.network_dtype` | float32 | — | **实现选择**。与几何双精度分开。 |
| 几何保守容差 | `numerics.geometry_tolerance_m` | 1e-09 | m | **数值设计**。建筑接触视为相交。机间接受要求dsafe+tol。 |
| 相对位移近零平方阈值 | `numerics.zero_relative_displacement_sq_m2` | 1e-18 | m² | **数值推导**。与1e-9 m容差配套。 |
| 信息矩阵相对最小特征值门限 | `numerics.fim_relative_eigenvalue_threshold` | 1e-10 | — | **数值设计**。λmin/λmax不超过此值则PEB无效，不用伪逆掩盖退化几何。 |
| 标准化分母稳定项 | `numerics.normalization_epsilon` | 1e-08 | — | **数值设置**。仅用于优势/价值统计，不向物理噪声或FIM偷偷加正则。 |
| 价值目标标准差下限 | `numerics.value_std_floor` | 0.0001 | — | **数值设置**。运行统计采用Welford，避免初始常数批次除零。bootstrap必须反归一化。 |
| 非法动作logit | `numerics.masked_logit` | -1000000000 | — | **数值设置**。仅在有效动作集合上计算log_softmax和熵。 |
| 不可定位时的PEB | `numerics.invalid_peb` | inf | m | **理论定义**。JSON用字符串inf，加载时转float正无穷。 |
| 信息矩阵对角正则 | `numerics.fim_diagonal_regularization` | 0 | m⁻² | **理论定义**。不制造虚假的定位信息。 |

### 5.4 随机性与评估

| 参数 | 配置键 | 基准值 | 单位 | 取值依据 |
|---|---|---|---|---|
| 单次基准随机种子 | `reproducibility.baseline_seed` | 0 | — | **复现设计**。固定场景下控制网络初始化与候选动作采样。 |
| 独立重复训练种子 | `reproducibility.training_seeds` | [0, 1, 2, 3, 4, 5, 6, 7] | — | **复现设计**。主方法独立训练 8 次，地图消融的两组使用相同的 8 个种子配对。 |
| 验证独立种子 | `reproducibility.evaluation_seed` | 10000 | — | **复现设计**。验证与训练随机流分离。 |
| 每次固定任务验证回合数 | `reproducibility.evaluation_episodes` | 1 | 回合 | **确定性设置**。确定性环境与argmax下重复同一任务不产生独立样本。 |
| 验证动作规则 | `reproducibility.evaluation_action_rule` | argmax_tie_lowest_action_id | — | **固定协议**。训练采样，验证贪心。安全层规则一致。 |
| 主报告策略选择 | `reproducibility.checkpoint_selection` | final_update_checkpoint | — | **复现设计**。按预设交互预算保存最终一次策略更新后的模型，所有种子采用相同规则。 |
| 随机数发生器 | `reproducibility.rng` | numpy.random.PCG64 | — | **实现固定**。保存版本、种子和运行完整配置。 |
| 每进程BLAS线程 | `reproducibility.blas_threads` | 1 | 个 | **复现设计**。版本与硬件同时记录，不把跨平台位级一致视为保证。 |
| 验证间隔 | `reproducibility.evaluation_interval_updates` | 5 | 次更新 | **实验设计**。在第5、10、…、50次更新后记录留出验证曲线，以最终检查点作测试。 |
| 地图检验采样 | `protocol.map_validation` | 种子 10000，每图每类 500 | 样本 | **第 2.3 节检验设计**。覆盖开阔区、遮挡边界及四类负载变化，记录有效样本数。 |
| 统计重采样 | `protocol.statistics` | 95%，10000 次，种子10001 | — | **成对比较设计**。留出地图等权，按训练种子成对重采样，另列逐图结果。 |

## 6 当前主对比结果与执行顺序

### 6.1 场景预检与轻量回放

跨城任务的六个起终点处于同一连续通定可行分量。三机在该图上的单机最少周期分别为 119、133、95，共同安全航线在 133 周期全程达标，最小连续机间距为 10.25 m。纯几何参考航线用 99 周期，联合达标率为 76.5%，其中通信全程达标，未达标来自定位。该参考航线用于场景预检。 [预检记录](../outputs/data/city-crossing/design-preflight.json)

当前轻量对比采用种子 0 的第 15 次更新检查点回放。几何贪心、MURM-A\* 和 Map-CF-MAPPO 均在 133 个周期（399 s）全员到达且全程通定达标。

**表 1　跨城交叉任务的三方法对比**

| 方法 | 平均吞吐率（Mbit/s） | 吞吐率 P5（Mbit/s） | 平均 PEB（m） | PEB P95（m） | 单机平均航程（m） | 最小连续机间距（m） | 速率饱和比例 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 几何贪心 | 6.09 | 1.95 | 22.27 | 39.11 | 693.3 | 10.25 | 49.3% |
| MURM-A\* | 7.48 | 2.82 | 21.42 | 32.73 | 864.4 | 19.69 | 59.9% |
| Map-CF-MAPPO | 8.08 | 3.51 | 21.09 | 31.75 | 877.6 | 10.25 | 66.1% |

表注　各方法均在 133 个周期内全员到达，联合通定达标率均为 100%。MURM-A\* 采用第 2.1 节的高 PEB 惩罚复核方案。吞吐率统计按在途机时样本汇总。三维位置误差下界 PEB 为位置协方差 CRLB 取迹后开平方，单位为米。

论文图使用同一组逐周期记录。图 1 统一空间坐标和视角。图 2 以任务开始为时间原点，虚线标出 1 Mbit/s 和 50 m 的服务门限。图 3 按各方法的有限在途样本绘制经验累积分布，几何贪心、MURM-A\* 和 Map-CF-MAPPO 分别有 347、347 和 348 个样本。图 4 并列给出吞吐率的均值和 P5，以及三维 PEB 的均值和 P95。 [图 1 三维航迹与高度](../outputs/figure/fig1_trajectories.pdf) · [图 2 沿途通定曲线](../outputs/figure/fig2_along_route_service.pdf) · [图 3 PEB 累积分布](../outputs/figure/fig3_peb_cdf.pdf) · [图 4 通定性能柱状图](../outputs/figure/fig4_service_metrics.pdf)

图 1、图 2 和图 4 按双栏宽度出图，图 3 按单栏宽度出图。[Python 绘图脚本](../src/cltraj/plot_paper.py)同时输出矢量 PDF 和 600 dpi PNG。

共同筛选下的比较衡量达标航线的质量，地图贡献按第 2.2 节独立检验。数据目录保存逐周期记录、生效配置和回放检查点，完整归档附冻结代码。 [运行汇总](../outputs/data/city-crossing/summary.json) · [完整归档](../outputs/data/跨城交叉仿真基准.zip)

### 6.2 跨布局三方法对比

两轮均使用种子 0 第 15 次更新的冻结检查点。轻量组预检时，三个旧终点各就近移动 5 m，并在布局 2 补入一项东西向穿越任务。扩展组保留这 6 项任务，补齐至 6 张布局、每张 4 项。三种方法使用同一套冻结起终点、连续通定可行图和安全规则。 [轻量预检](../outputs/data/generalization/3x2/preflight.json) · [扩展预检](../outputs/data/generalization/6x4/preflight.json)

**表 2　跨布局主对比结果**

| 测试范围 | 方法 | 全员到达任务数 | 平均吞吐率（Mbit/s） | 三维 PEB 任务 P95 均值（m） | 平均单机航程（m） |
|---|---|---:|---:|---:|---:|
| 6 张布局 | 几何贪心 | 24/24 | 6.56 | 38.31 | 484.87 |
| 6 张布局 | MURM | 24/24 | 8.05 | 33.70 | 611.12 |
| 6 张布局 | Map-CF-MAPPO | 24/24 | 8.55 | 31.66 | 612.11 |
| 新增 3 张布局 | 几何贪心 | 12/12 | 6.72 | 39.58 | 460.78 |
| 新增 3 张布局 | MURM | 12/12 | 8.34 | 35.68 | 580.89 |
| 新增 3 张布局 | Map-CF-MAPPO | 12/12 | 8.69 | 33.99 | 583.30 |

三种方法在两组中均全员到达，联合达标率均为 100%。按布局等权，Map-CF-MAPPO 相对 MURM 在扩展组的平均速率提高 6.22%、PEB P95 降低 6.07%、平均单机航程增加 0.16%。新增布局的平均速率提高 4.21%、PEB P95 降低 4.74%。逐任务计算时，24 项任务均保持相同的三方法通信排序，定位 P95 有 21 项保持同样排序。Map-CF-MAPPO 最长一次起飞前航线细化约 274 s。 [轻量结果](../outputs/data/generalization/3x2/layout_comparison.md) · [逐布局结果](../outputs/data/generalization/6x4/layout_comparison.md) · [性能图](../outputs/figure/generalization_6x4_layout_performance.pdf) · [新布局轨迹](../outputs/figure/generalization_6x4_trajectories.pdf)

### 6.3 后续运行顺序

各项实验对应的审稿问题及验收优先级见 [CL 审稿意见回应推进](CL审稿意见回应推进.md)。

1. 使用 6 图归档的固定轨迹，在 20、50、100 ns 下重算定位服务，报告 PEB P95、定位达标率和最长连续定位中断。
2. 正式训练前复核训练、验证及压力任务。按冻结规则训练多个独立种子，在 6 图扩展任务上补齐三方法逐图统计和配对区间。
3. 完成地图表征和负载预览检验，并在纯几何图上补齐候选通定服务特征的独立配对对照。
4. 完成通定权重、映射斜率、中断压力和规模实验。

## 7 参考文献与取值位置

<a id="ref-1"></a>
[1] 3GPP. Study on enhanced LTE support for aerial vehicles: TR 36.777 V15.0.0[S]. 2017. [来源](https://www.3gpp.org/ftp/Specs/archive/36_series/36.777/36777-f00.zip)。附录A.1表A.1-1、表B-2及表C.1-1。

<a id="ref-2"></a>
[2] del Peral-Rosado J A, López-Salcedo J A, Seco-Granados G, et al. Achievable localization accuracy of the positioning reference signal of 3GPP LTE[C]//ICL-GNSS. IEEE, 2012: 1–6. [来源](https://spcomnav.uab.cat/docs/conferences/DelPeral_ICL-GNSS_2012.pdf)。表I、式(2)–(5)：能量、功率SNR与均方带宽。

<a id="ref-3"></a>
[3] 3GPP. E-UTRA; User Equipment radio transmission and reception: TS 36.101 V15.3.0[S]. 2018. [来源](https://www.etsi.org/deliver/etsi_ts/136100_136199/136101/15.03.00_60/ts_136101v150300p.pdf)。5.6节表5.6-1：10 MHz对应50 RB。

<a id="ref-4"></a>
[4] Dureppagari H K, Emenonye D R, Dhillon H S, et al. UAV-aided indoor localization of emergency response personnel[C]//IEEE/ION PLANS. 2023: 1241–1249. [来源](https://par.nsf.gov/servlets/purl/10434015)。同步残差/TDOA模型及表I：纳秒量级同步要求；不移植该文定位结论。

<a id="ref-5"></a>
[5] Yu C, Velu A, Vinitsky E, et al. The surprising effectiveness of PPO in cooperative multi-agent games[C]//NeurIPS 35. 2022: 24611–24624. [来源](https://arxiv.org/html/2103.01955v4)。第3节、第5.1及5.3节、附录A。

<a id="ref-6"></a>
[6] Esrafilian O, Gangula R, Gesbert D. Three-dimensional-map-based trajectory design in UAV-aided wireless localization systems[J]. IEEE Internet of Things Journal, 2021, 8(12): 9894–9904. [来源](https://doi.org/10.1109/JIOT.2020.3021611)。第V节，600×600 m水平场景。

<a id="ref-7"></a>
[7] Gao Q, Zhong R, Shin H, et al. MARL-based UAV trajectory and beamforming optimization for ISAC system[J]. IEEE Internet of Things Journal, 2024, 11(24): 40492–40504. [来源](https://doi.org/10.1109/JIOT.2024.3453195)。表II、III及网络说明：3机、128节点、ReLU、5e-4；原文速度5 m/s。

<a id="ref-8"></a>
[8] Chen J, Mitra U, Gesbert D. 3D urban UAV relay placement: Linear complexity algorithm and analysis[J]. IEEE Transactions on Wireless Communications, 2021, 20(8): 5243–5257. [来源](https://doi.org/10.1109/TWC.2021.3066429)。表II及第V节：45–120 m；本任务仅保留120 m上限。

<a id="ref-9"></a>
[9] MARLBENCHMARK. On-policy: MAPPO author implementation[CP/OL]. [2026-11-19]. [来源](https://github.com/marlbenchmark/on-policy/blob/main/onpolicy/config.py)。config.py可执行默认参数。每项非默认适配均在表中单独标明。

<a id="ref-10"></a>
[10] Jing X, Liu F, Masouros C, et al. ISAC from the sky: UAV trajectory design for joint communication and target localization[J]. IEEE Transactions on Wireless Communications, 2024, 23(10): 12857–12872. [来源](https://discovery.ucl.ac.uk/10192369/1/ISAC_from_the_Sky_UAV_Trajectory_Design_for_Joint_Communication_and_Target_Localization.pdf)。归一化通信、定位指标的加权权衡；不提供本任务1 Mbit/s或0.5的精确值。

<a id="ref-11"></a>
[11] Pardo F, Tavakoli A, Levdik V, et al. Time limits in reinforcement learning[C]//ICML. PMLR, 2018: 4045–4054. [来源](https://proceedings.mlr.press/v80/pardo18a/pardo18a.pdf)。第3节：人工截断使用价值bootstrap。

<a id="ref-12"></a>
[12] ElSayed-Aly I, Bharadwaj S, Amato C, et al. Safe multi-agent reinforcement learning via shielding[C]//AAMAS. 2021: 483–491. [来源](https://ifaamas.csc.liv.ac.uk/Proceedings/aamas2021/pdfs/p483.pdf)。执行安全层结构；10 m间距和固定编号为本任务定义。

<a id="ref-13"></a>
[13] Kingma D P, Ba J. Adam: A method for stochastic optimization[C]//ICLR. 2015. [来源](https://arxiv.org/abs/1412.6980)。算法1，β1=0.9、β2=0.999；本表eps改用MAPPO公开实现值。

<a id="ref-14"></a>
[14] Al-Hourani A, Kandeepan S, Jamalipour A. Modeling air-to-ground path loss for low altitude platforms in urban environments[C]//IEEE GLOBECOM. 2014: 2898–2904. [来源](https://doi.org/10.1109/GLOCOM.2014.7037248)。第III节表I的Dense Urban与Highrise Urban三参数，建筑宽度推导。

<a id="ref-15"></a>
[15] 3GPP. E-UTRA; Physical channels and modulation: TS 36.211 V9.0.0[S]. 2010. [来源](https://www.etsi.org/deliver/etsi_ts/136200_136299/136211/09.00.00_60/ts_136211v090000p.pdf)。第6.10.4.2节及图6.10.4.2-1，正常CP的PRS资源映射。

<a id="ref-16"></a>
[16] 3GPP. Study on NR positioning support: TR 38.855 V16.0.0[S]. 2019. [来源](https://atisorg.s3.amazonaws.com/archive/3gpp-documents/Rel16/ATIS.3GPP.38.855.V1600.pdf)。表 6.1.1-1，50 ns RMS 同步误差参考工况及两倍 RMS 截断规则。

<a id="ref-17"></a>
[17] 3GPP. Study on channel model for frequencies from 0.5 to 100 GHz: TR 38.901 V14.0.0[S]. 2017. [来源](https://www.etsi.org/deliver/etsi_tr/138900_138999/138901/14.00.00_60/tr_138901v140000p.pdf)。表7.3-1及第7.3.1节，阵元方向图与阵列归一化权重。

<a id="ref-18"></a>
[18] MARLBENCHMARK. On-policy MLP implementation[CP/OL]. [2026-11-19]. [来源](https://github.com/marlbenchmark/on-policy/blob/main/onpolicy/algorithms/utils/mlp.py)。MLPLayer和MLPBase，输入隐藏层、layer_N附加隐藏层、ReLU与LayerNorm。

<a id="ref-19"></a>
[19] Saboor A, Vinogradov E. Millimeter-wave UAV channel model with height-dependent path loss and shadowing in urban scenarios[J]. International Journal of Microwave and Wireless Technologies, 2026, 18(3): 532–540. [来源](https://doi.org/10.1017/S1759078726103432)。结构化随机城区的轮廓生成思路。

<a id="ref-20"></a>
[20] Chai Y, et al. MURM-A*: An improved A* within comprehensive path-planning scheme for cellular-connected multi-UAVs based on radio map and complex network[J]. Sensors, 2026, 26(3): 965. [来源](https://doi.org/10.3390/s26030965)。第4节的地图、规划与搜索分工，以及表3的 600×600 m 水平范围。

<a id="ref-21"></a>
[21] Foerster J, Farquhar G, Afouras T, et al. Counterfactual multi-agent policy gradients[C]//AAAI. 2018, 32(1). [来源](https://doi.org/10.1609/aaai.v32i1.11794)。第4节式 (4) 的逐机反事实加权基准。

<a id="ref-22"></a>
[22] Castellini J, Devlin S, Oliehoek F A, et al. Difference rewards policy gradients[J]. Neural Computing and Applications, 2025, 37: 13163–13186. [来源](https://doi.org/10.1007/s00521-022-07960-5)。第3、5节，使用已知奖励函数比较替代动作。

<a id="ref-23"></a>
[23] Schulman J, Wolski F, Dhariwal P, et al. Proximal policy optimization algorithms[EB/OL]. arXiv:1707.06347, 2017. [来源](https://arxiv.org/abs/1707.06347)。第3节，PPO概率比及其裁剪目标。

<a id="ref-24"></a>
[24] Levie R, Yapar Ç, Kutyniok G, et al. RadioUNet: Fast radio map estimation with convolutional neural networks[EB/OL]. arXiv:1911.09002. [来源](https://arxiv.org/html/1911.09002)。第4.4–4.5、6.1节，地图预测与参考值的误差和覆盖图评价。

<a id="ref-25"></a>
[25] Zhang S, Zhang R. Radio map based 3D path planning for cellular-connected UAV[EB/OL]. arXiv:1912.00021. [来源](https://arxiv.org/html/1912.00021)。第 VI-A、VII-A–B 节，网格表征及基于链路和负载的服务图。

<a id="ref-26"></a>
[26] 3GPP. E-UTRA Radio Frequency (RF) system scenarios: TR 36.942 V18.0.0[S]. 2024. [来源](https://www.etsi.org/deliver/etsi_tr/136900_136999/136942/18.00.00_60/tr_136942v180000p.pdf#page=102)。附录 A.4、表 A.5 和图 A.8，E-UTRA TDD 共存评估的下行参考曲线、参数和饱和平台。

<a id="ref-27"></a>
[27] 5G Americas. Cellular Communications in a 5G Era: Appendix[R]. 2022. [来源](https://www.5gamericas.org/wp-content/uploads/2022/01/Cellular-Communications-in-a-5G-Era-APPENDIX-InDesign.pdf)。第 12.4 节图 46，室外 UMi DL-TDOA 的网络同步残差对照，含 20 ns RMS。

<a id="ref-28"></a>
[28] 3GPP. NR; Physical layer procedures for data: TS 38.214 V18.11.0[S]. 2026. [来源](https://www.etsi.org/deliver/etsi_ts/138200_138299/138214/18.11.00_60/ts_138214v181100p.pdf#page=108)。第 5.2.2.1 节，NR 的 CQI 表、调制编码及传输块误块率准则。
