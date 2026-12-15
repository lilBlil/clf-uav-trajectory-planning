# CL 审稿意见与论文理论架构

<a id="part-review"></a>

## 第一部分：编辑决定与审稿意见全文

本节收录稿件 CL2026-2404 的编辑决定和三位审稿人的意见译文。

### 1.1 编辑决定与重投要求

尊敬的 zhuang chen 先生：

关于稿件 CL2026-2404 的审稿现已完成。很遗憾，根据随信附上的审稿意见以及我本人对稿件的阅读，我无法推荐该稿件在《IEEE Communications Letters》发表。

您可以修改稿件后重新向《IEEE Communications Letters》投稿。重新投稿时，请附上一封投稿附信，说明新提交的稿件是对先前稿件的修改版本，并注明原稿件编号。同时，请将针对审稿人和编辑意见的逐条回复作为支持文件一并提交。意见回复文件必须以 PDF 格式上传到 Author Portal 中与论文正文相同的提交区域，而不能放在投稿附信区域。另请注意，向《IEEE Communications Letters》提交的所有稿件都必须完成版权流程。

如果您决定重新投稿，应通过以下投稿网站完成提交：

[编辑来信指定的投稿入口](https://ieee.atyponrex.com/submission/submissionBoard/REX-PROD-2-44824A13-9DDA-4EF7-8CB5-0CDC97AF30B6-28E47C5D-606A-4D40-A50E-E6276E03FC2D-34073/current?idtype=external)

请注意，根据 IEEE COMML 的政策，在收到“拒稿，但允许重新投稿”（Reject—Resubmission Allowed）的决定后，允许重新投稿的次数最多为一次；允许“小修”（Minor Revision）的次数最多为两次。

审稿人总体上都认为这篇稿件写作良好。不过，他们对部分假设提出了一些合理的疑问，也对所选实验假设下的可扩展性提出了担忧。

审稿人的意见附在本邮件末尾。

感谢您向《IEEE Communications Letters》提交您的工作。

此致，

Mustafa Kishk

《IEEE Communications Letters》编辑

### 1.2 审稿人 1

**总体评价**

这篇论文写作良好、内容紧凑，并体现出作者对定位和多智能体强化学习（MARL）相关文献有很深入的理解。作者呈现整个框架的方式，以及在一篇 Letter 中容纳多个实验的能力，都值得充分肯定。不过，我认为还需要进行一些澄清和论文调整：

<a id="r1-1"></a>

**R1.1：简化信道、遮挡与时隙内碰撞**

作者应讨论简化通信信道和遮挡模型的局限性；对于这样的城市多无人机运行场景，我还要求澄清碰撞模型。在当前离散表述下，即使无人机在时隙结束时位于不同的体素，且没有发生沿同一条边相向交换位置的情况，其轨迹仍可能在时隙中途相交。论文第四节虽然简要承认了这一点，但它仍然降低了所提模型的实际适用性。

<a id="r1-2"></a>

**R1.2：通用规划器、目的地信息与合作性**

我认为需要澄清“通用的合作式多无人机轨迹规划器”这一表述。当前给出的局部观测表述似乎意味着，每架无人机既不知道自己的目的地，也不观测其他无人机。这使人质疑，分散式策略如何泛化到不同的起点／目的地（目标）分配。此外，我注意到，合作性在当前模型中的体现比较有限，因此当前表述可能更适合被描述为：针对一组固定任务进行学习的规划器。

<a id="r1-3"></a>

**R1.3：可复现参数**

我建议补充更多用于复现的参数，主要包括无人机推进模型、通信距离和 TDOA 定位模型的相关参数。

<a id="r1-4"></a>

**R1.4：基线选择的充分性**

虽然实验部分比较扎实，但建议作者更清楚地说明，为什么所选择的基线足以验证论文声称的贡献。

### 1.3 审稿人 2

**论文概述与总体评价**

这篇 Letter 面向城市低空环境中的多无人机定位通信一体化（ILAC）系统，提出了一种定位与通信指纹（LCF）辅助的合作式轨迹规划框架。它基于香农容量和 TDOA 的克拉美罗下界（CRLB）建立离线三维地图，对两种服务指标进行归一化，将规划问题表述为分散式部分可观测马尔可夫决策过程（Dec-POMDP），并在集中训练、分散执行（CTDE）框架下训练 MAPPO 策略。仿真将该方法与仅考虑几何信息的贪心方法及使用原始指标的强化学习基线进行比较，随后研究 MAPPO 变体、体素分辨率以及定位与通信权重之间的权衡。

该问题具有现实意义，将离线服务质量地图与多智能体轨迹规划相结合也具有潜力。不过，当前版本尚未证明其服务模型、分散式观测和奖励设计能够支撑论文所作的主张。主要问题概括如下。

<a id="r2-1"></a>

**R2.1：LCF 的含义、创新性与表示消融**

需要澄清 LCF 的含义及其创新性。该地图是根据建筑几何信息和已知基站参数解析计算得到的，因此，它更接近一种基于模型的无线电地图，而不是测量指纹。论文还应更清楚地区分自身贡献与已有的地图辅助方法和原始指标强化学习方法，例如文献 [8]、[10] 和 [11]。目前，主要进展似乎是将速率地图和 TDOA 地图、Sigmoid 归一化及 MAPPO 结合起来。请明确指出具体的新建模原则或算法原则，并增加消融实验，将 LCF 表示相对于原始指标表示的价值单独分离出来。这个问题应在引言和第三节中处理。

<a id="r2-2"></a>

**R2.2：通信服务、共享资源与 TDOA 模型的可信度**

服务模型可能高估了通信和定位质量。公式 (5)–(6) 选择最强的视距（LoS）基站，却忽略了干扰、无人机之间的带宽共享、调度及上行／下行资源分配，尽管在 ILAC 系统中通信和定位本应共享资源。因此，得到的最大速率地图并不代表多无人机团队实际获得的服务。请定义接入方案、信干噪比（SINR）模型以及无线资源如何共享。

类似地，公式 (7)–(10) 中的 TDOA CRLB 假设采用视距测距且 TOA 误差彼此独立，没有考虑同步误差、时钟偏差、非视距（NLoS）偏差、绕射或多径。这些效应在城市遮挡场景中十分关键。如果为了便于分析而将其省略，请明确说明这些假设，并通过敏感性分析、误差界，或者射线追踪／参考文献依据来支持这一简化模型。

<a id="r2-3"></a>

**R2.3：Dec-POMDP、执行时信息与碰撞协调**

需要形式化定义 Dec-POMDP 和分散式观测，因为当前的信息结构似乎不足以支持合作避碰。公式 (12) 仅通过无人机位置及其 LCF 值定义全局状态，缺少目标、时间、到达状态以及邻近无人机或碰撞相关的上下文。公式 (13) 没有观测其他无人机，而动作掩码只保证单架无人机的可行性。因此，执行策略无法知道候选体素是否已被占用，也无法判断联合移动是否会造成沿边相向交换位置的冲突。集中式评论家无法弥补分散执行阶段的这一信息缺失。请提供完整的 Dec-POMDP 元组，论证状态信息是否足以满足马尔可夫性，并加入无人机间的观测或有限通信，或者明确的协调与避碰协议。然后说明学习到的策略如何保持分散执行。

<a id="r2-4"></a>

**R2.4：评估范围、显著性、消融、能耗与安全性**

当前评估范围过窄，无法支撑一般性的性能主张。尚不清楚表 II 和图 4–5 使用的是一张地图还是多个随机城市布局，误差条代表什么，以及差异是否具有统计显著性。所提方法的容量为 20.74 Mbit/s，与原始指标强化学习基线的 20.69 Mbit/s 基本相同，因此，除非证明存在显著效果，否则摘要和结论不应宣称通信性能得到提升。

GeoAgg 风格基线的说明不够充分，也没有通过组件消融——例如仅通信、仅定位或不使用 LCF——来分离核心主张。目标函数包含能耗，但没有报告能耗结果；而对定位权重 $w_L$ 扫描后呈现的单调趋势，部分是加权目标本身的直接结果。请增加未见过的城市布局、不同无人机和基站数量、服务中断情况、置信区间、能耗和运行时间指标，以及最坏情况下的安全结果。

<a id="r2-5"></a>

**R2.5：建议参考 CiUAV 文献**

这里有一篇关于无人机的论文，希望对你们有所帮助：“CiUAV: Scalable device-free indoor UAV localization via a multi-objective optimized network using channel state information”（可译为：“CiUAV：利用信道状态信息、基于多目标优化网络的可扩展无设备室内无人机定位”）。

### 1.4 审稿人 3

**论文概述与总体评价**

本文针对城市低空环境中的多无人机 ILAC 系统，提出了一种 LCF 辅助的合作式轨迹规划框架。在离散化三维空域上构建离线 LCF 地图，将香农容量与基于 TDOA 的 CRLB 结合，并通过 Sigmoid 映射对二者进行归一化。规划问题被表述为 Dec-POMDP，并使用 CTDE 框架下的 MAPPO 求解。仿真结果表明，在通信容量相当的情况下，所提方法相比仅考虑几何信息和原始指标的强化学习基线，取得了更低的定位误差。

论文整体组织良好、易于理解。不过，为改进论文，作者应处理以下几点意见：

<a id="r3-1"></a>

**R3.1：理想化信道与基站间干扰**

信道模型在多个方面过于理想化。只考虑无人机与基站之间的 LoS 链路，完全丢弃 NLoS 链路，也没有阴影衰落或小尺度衰落。SNR 还采用噪声受限假设，忽略了基站间干扰。在 2.4 GHz 下部署 12 个基站时，空中用户通常主要受干扰影响。请说明这些假设的依据，并讨论其影响。

<a id="r3-2"></a>

**R3.2：噪声功率与缺失参数**

在带宽 $B=10$ MHz 时，噪声功率设为 −80 dBm。相对于 −104 dBm 的热噪声底，这对应约 24 dB 的噪声系数。请解释该数值的依据。另外，仍缺少一些用于复现的参数，例如参考增益、通信距离、时隙长度或 Sigmoid 阈值。请认真检查并补全所有参数。

<a id="r3-3"></a>

**R3.3：无碰撞保证与碰撞统计**

公式 (11) 中的碰撞约束在 MAPPO 实现中通过奖励惩罚来处理。请解释如何保证执行过程无碰撞，并报告碰撞统计。

<a id="r3-4"></a>

**R3.4：优化目标与奖励不等价**

公式 (11) 中的目标与公式 (15) 中的奖励并不等价。特别是，问题 (11) 使用指纹函数 $f$，而公式 (15) 使用 $(f-1)$。请解释二者之间的关系，或提供证明。

<a id="r3-5"></a>

**R3.5：可扩展性**

评估只考虑了 3 架无人机、15 栋建筑和单一环境。请讨论这项工作的可扩展性。

<a id="r3-6"></a>

**R3.6：文字与格式**

论文中存在一些拼写错误和格式问题。请认真检查并修改全文。

<a id="part-theory"></a>

## 第二部分：论文理论架构

在已知建筑几何和固定地面基站配置的城市低空任务中，多架无人机需要安全到达各自目标，并在沿途获得通信和定位服务。建筑遮挡决定空间链路条件，多机接入共同决定数据负载和同频干扰。本文优化各架无人机的协同轨迹，功率、带宽、阶段时长、PRS 配置、关联及调度规则由任务预先给定。

第 2.1–2.4 节定义体素空间、运行周期和通定服务。第 2.5 节定义通信定位服务地图及候选通定服务特征。第 2.6 节定义可行图、导航先验及安全转移。第 2.7 节建立统一团队代价，提出通定地图辅助反事实 MAPPO（Map-Aided Counterfactual MAPPO，简称 Map-CF-MAPPO）。起飞前，由冻结的共享 Actor 生成联合初始航迹，并按同一代价逐架细化整段路线。第 2.8 节给出计算开销与适用条件。仿真分组和配置见 [CL 仿真设计](CL仿真设计.md)。

### 2.1 系统与任务

**城市场景与体素空间。** 研究已知三维建筑地图中的城市低空巡检任务。固定地面基站提供下行通信与定位服务，UAV 从任务给定的起点移动至目标区域。建筑既形成飞行障碍，也通过遮挡改变无线服务。

城市形态采用三参数统计描述 [L3]：\(\alpha_o\in(0,1)\) 为建筑占地比例，\(\beta_o\) 为单位面积内的平均建筑数，\(\gamma_o\) 为建筑高度瑞利分布的尺度参数。建筑高度随机变量 \(H\) 的参考密度为

$$
f_H(h)=\frac{h}{\gamma_o^2}\exp\!\left(-\frac{h^2}{2\gamma_o^2}\right),\qquad h\ge0.
\tag{2.1a}
$$

\(\gamma_o\) 不是平均建筑高度；三参数也不能唯一确定建筑位置与排列。具体地图由建筑中心、尺寸与位置共同给出，第 \(j\) 栋建筑的占据区域为

$$
\Omega(b_j)=\prod_{d\in\{x,y,z\}}
\left[c^b_{j,d}-\frac{s_{j,d}}2,\ c^b_{j,d}+\frac{s_{j,d}}2\right],
\qquad \boldsymbol s_j=(l_j,w_j,h_j).
\tag{2.1b}
$$

\(j=1,\ldots,N_b\)，\(N_b\) 为建筑总数；\(c^b_{j,d}\) 为建筑中心在方向 \(d\) 的坐标，\(s_{j,d}\) 为对应尺寸，\(l_j,w_j,h_j\) 为长、宽、高，\(\prod\) 表示区间的笛卡尔积。建筑符号 \(b_j\) 与下文基站坐标 \(b_m\) 按对象及索引区分。

将空域离散为边长 \(\Delta r\) 的立方体素。体素 \(v_i\) 的中心为 \(c_i^v\)，空间区域为

$$
\Omega(v_i)=\prod_{d\in\{x,y,z\}}
\left[c^v_{i,d}-\frac{\Delta r}{2},\ c^v_{i,d}+\frac{\Delta r}{2}\right].
\tag{2.1c}
$$

以整个体素区域与建筑是否相交定义占用标志：

$$
I_{\mathrm{occ}}(v_i)=\mathbf1\!\left\{\exists j:\Omega(v_i)\cap\Omega(b_j)\ne\varnothing\right\}.
\tag{2.1d}
$$

其中 \(\mathbf1\{\cdot\}\) 为指示函数。可行体素集合为

$$
\mathcal V_{\mathrm{feas}}=
\left\{v_i\in\mathcal V:
\begin{array}{l}
I_{\mathrm{occ}}(v_i)=0,\\
d\big(\Omega(v_i),\Omega(b_j)\big)\ge d_{\mathrm{obs}},\quad\forall j,\\
h_{\min}\le c^v_{i,z}\le h_{\max}
\end{array}\right\}.
\tag{2.1e}
$$

\(\mathcal V\) 为全部体素，\(d(\cdot,\cdot)\) 为两区域的最小欧氏距离，\(d_{\mathrm{obs}}\) 为建筑净空要求，\(h_{\min},h_{\max}\) 为体素中心允许高度。UAV 离散位置取可行体素中心。端点可行性与整段运动安全分别检查，后者见第 2.6 节。

**任务与运行时序。** 系统包含 \(U\) 架 UAV 和 \(M\) 个基站，分别以 \(n\) 和 \(m\) 编号。\(q_n(t)\in\mathbb R^3\) 为周期 \(t\) 开始时 UAV 位置，\(b_m\in\mathbb R^3\) 为固定基站坐标，\(g_n\) 为任务目标区域。\(\chi_n(t)=1\) 表示周期开始时任务尚未完成，取 0 表示已到达；到达当步仍参与服务与计分，下一周期退出业务负载，但继续占位并接受安全检查。

起飞前，规划端生成并校验带时间索引的联合航迹，安全端将其登记为全队的执行与续飞方案。开始任务后，每周期依次进行控制与决策、同步移动、PRS 接收和数据传输，总时长为

$$
\Delta t=\tau_{\mathrm{sig}}+\tau_{\mathrm{move}}+\tau_{\mathrm p}+\tau_{\mathrm d}.
\tag{2.1f}
$$

各时长固定，单位均为秒。四阶段的计算对象与顺序如下。

| 阶段 | 本周期的操作与位置 |
|---|---|
| 控制与决策 | UAV 保持在 \(q_n(t)\)，交换位置、活跃标志和当前负载。当前位置与计划匹配时，按已登记的航迹下发当步指令。出现位置偏离时，共享 Actor 基于最新观测提出候选动作，由安全端检查连续机间距和剩余期限。 |
| 同步移动 | 各 UAV 在统一时刻沿通过安全检查的直线段移动至 \(q_n(t+1)\)；等待动作对应原位悬停。 |
| 定位 | 在新位置悬停，按预设站序接收 PRS，扣除已知发送时刻差后构造 TDOA，并计算定位误差下界。 |
| 数据传输 | 在新位置重新关联、统计负载与活跃干扰站，计算当步周期平均通信速率。 |

当步服务在移动终点结算。控制消息经覆盖任务空域的预留低速信道可靠、按时交付，每周期的通信与控制计算在 \(\tau_{\mathrm{sig}}\) 内完成，其可用性独立于数据业务中断。初始航迹生成和整段细化使用起飞前的规划时间。规划器与安全端使用准确体素位置，定位误差界作为服务评价指标。全员到达后终止任务。

### 2.2 城市传播与链路状态

**链路距离与几何视距。** 设 UAV 候选位置为 \(q=(q_x,q_y,q_z)^\top\)，基站坐标为 \(b_m=(b_{m,x},b_{m,y},b_{m,z})^\top\)。以水平地面为高度零点，\(h_{\mathrm{UT}}=q_z\)、\(h_{\mathrm{BS},m}=b_{m,z}\)，水平及三维距离分别为

$$
\begin{aligned}
d_{\mathrm{2D},m}(q)&=\sqrt{(q_x-b_{m,x})^2+(q_y-b_{m,y})^2},\\
d_{\mathrm{3D},m}(q)&=\|q-b_m\|
=\sqrt{d_{\mathrm{2D},m}^2(q)+(h_{\mathrm{UT}}-h_{\mathrm{BS},m})^2}.
\end{aligned}
\tag{2.2a}
$$

令基站至 UAV 的闭线段为 \(\mathcal S_m(q)=\{b_m+\xi(q-b_m):\xi\in[0,1]\}\)，几何 LoS 标志定义为 [L2]

$$
\ell_m(q)=\mathbf1\!\left\{
\mathcal S_m(q)\cap\Omega(b_j)=\varnothing,\quad\forall j=1,\ldots,N_b
\right\}.
\tag{2.2b}
$$

\(\ell_m(q)=1\) 表示未被建筑遮挡，取 0 表示几何 NLoS；与建筑边界接触也按相交处理。\(\xi\) 是线段参数，与第 2.6 节的同步移动进度无关。

**UMi-AV 条件路径损耗。** 采用 3GPP TR 36.777 表 B-2 中 \(22.5<h_{\mathrm{UT}}\le300\) m、\(d_{\mathrm{2D},m}\le4\) km 的空中终端分支 [L1]。下列经验式中距离、高度均取以 m 计的数值，载频 \(f_c\) 取以 GHz 计的数值，路径损耗以 dB 计。先定义自由空间损耗

$$
\begin{aligned}
PL_{\mathrm{FS},m}(q)
&=20\log_{10}\!\left(\frac{4\pi d_{\mathrm{3D},m}(q)\,(10^9f_c)}{c}\right)\\
&\simeq32.4+20\log_{10}d_{\mathrm{3D},m}(q)+20\log_{10}f_c,
\end{aligned}
\tag{2.2c}
$$

其中 \(c\) 为光速（m/s），\(10^9f_c\) 将 GHz 数值转换为 Hz。LoS 与 NLoS 条件损耗分别为

$$
\begin{aligned}
PL_{\mathrm{L},m}(q)=\max\Big\{&PL_{\mathrm{FS},m}(q),\\
&30.9+\big(22.25-0.5\log_{10}h_{\mathrm{UT}}\big)
\log_{10}d_{\mathrm{3D},m}(q)+20\log_{10}f_c\Big\},
\end{aligned}
\tag{2.2d}
$$

$$
\begin{aligned}
PL_{\mathrm{N},m}(q)=\max\Big\{&PL_{\mathrm{L},m}(q),\\
&32.4+\big(43.2-7.6\log_{10}h_{\mathrm{UT}}\big)
\log_{10}d_{\mathrm{3D},m}(q)+20\log_{10}f_c\Big\}.
\end{aligned}
\tag{2.2e}
$$

两处最大值分别保证 LoS 损耗不低于自由空间损耗、NLoS 损耗不低于同位置 LoS 损耗。根据几何状态选择实际标称路径损耗：

$$
PL_m(q)=\ell_m(q)PL_{\mathrm{L},m}(q)
+\big(1-\ell_m(q)\big)PL_{\mathrm{N},m}(q).
\tag{2.2f}
$$

**线性链路增益。** 设 \(g_m^{\mathrm{tx}}(q)\) 为基站朝向位置 \(q\) 的固定发射天线增益，\(g^{\mathrm{rx}}\) 为 UAV 接收天线增益，二者以 dBi 计，则供后续接收功率、SINR 及 PRS SNR 使用的无量纲功率增益为

$$
G_m(q)=10^{\frac{g_m^{\mathrm{tx}}(q)+g^{\mathrm{rx}}-PL_m(q)}{10}}.
\tag{2.2g}
$$

采用各向同性接收天线时 \(g^{\mathrm{rx}}=0\) dBi；发射天线增益由预设天线配置给定。发射功率按射频端口总功率解释，天线增益仅在 \(G_m(q)\) 中计入一次。服务链路、干扰链路及 PRS 链路均使用上述同一增益规则。

逐站增益 \(G_m(q)\) 是基础地图的传播输入。数据链路保留 LoS 和 NLoS 的信号及干扰功率，定位模型使用满足接收条件、首径可分辨的 LoS 测量。传播模型取建筑几何给出的遮挡状态和相应的 UMi-AV 条件损耗，表征标称增益。低仰角反射与绕射可引入附加误差 [L4]，阴影、快衰落和多径可分离性属于该标称模型的适用边界。

### 2.3 共享资源下的通信服务

**固定功率与接入。** 各基站采用同一预先给定的端口总发射功率 \(P_{\mathrm{BS}}\)，数据阶段与 PRS 阶段满足 \(P_m^{\mathrm d}=P_m^{\mathrm p}=P_{\mathrm{BS}}\)。上标 \(\mathrm d\) 和 \(\mathrm p\) 分别表示数据和定位阶段。

位置 \(q\) 的通信可接入基站集合为

$$
\mathcal B(q)=\left\{m:P_m^{\mathrm d}G_m(q)\ge P_{\mathrm{acc}}\right\},
\tag{2.3a}
$$

\(P_m^{\mathrm d}\) 与接收门限 \(P_{\mathrm{acc}}>0\) 均以 W 计。接入范围由传播及接收门限共同决定，不额外设置硬距离截断；该门限是总接收功率口径，不与单资源元素 RSRP 门限混用。

活跃 UAV 按移动后位置选择接收功率最大的服务站：

$$
m_n(t)=\underset{m\in\mathcal B(q_n(t+1))}{\arg\max}\,
P_m^{\mathrm d}G_m(q_n(t+1)).
\tag{2.3b}
$$

并列时取最小编号；可接入集合为空时记为 \(\varnothing\)，直接令速率为零。周期开始时已到达、即 \(\chi_n(t)=0\) 的 UAV，业务速率置零，不再占用站内份额。基站 \(m\) 的本周期活跃用户数为

$$
N_m(t)=\sum_{n:\chi_n(t)=1}\mathbf1\{m_n(t)=m\}.
\tag{2.3c}
$$

**固定调度与站间干扰。** 非空站在数据阶段持续占用全数据带宽 \(B_{\mathrm d}\)，站内按等时间 TDMA 服务其活跃 UAV；空站静默。跨站同频复用，站外干扰不按本机接入门限截断。对 \(m_n(t)\ne\varnothing\) 的活跃 UAV，

$$
\begin{aligned}
\Gamma_n(t)&=\frac{P_{m_n(t)}^{\mathrm d}G_{m_n(t)}(q_n(t+1))}
{N_0F_{\mathrm d}B_{\mathrm d}+I_n^{\mathrm d}(t)},\\
I_n^{\mathrm d}(t)&=\sum_{m\ne m_n(t)}\mathbf1\{N_m(t)>0\}
P_m^{\mathrm d}G_m(q_n(t+1)).
\end{aligned}
\tag{2.3d}
$$

\(N_0\) 为噪声功率谱密度（W/Hz），\(F_{\mathrm d}\) 为线性接收机噪声系数，\(B_{\mathrm d}\) 以 Hz 计，\(I_n^{\mathrm d}\) 为跨站干扰功率（W）。\(\Gamma_n\) 是数据 SINR，按整个决策周期平均的个体速率为

$$
\bar R_n(t)=\frac{\tau_{\mathrm d}}{\Delta t}
\frac{B_{\mathrm d}}{N_{m_n(t)}(t)}
\eta_{\mathrm d}\!\big(\Gamma_n(t)\big).
\tag{2.3e}
$$

\(\bar R_n\) 以 bit/s 计。\(\tau_{\mathrm d}/\Delta t\) 是数据阶段占比，\(1/N_{m_n(t)}\) 是站内时间份额。单流下行频谱效率 \(\eta_{\mathrm d}\) 以 bit/(s·Hz) 计，采用链路性能参考曲线 [L32]。低于最小解码 SINR 时取零，中间区间取 \(\min\{\alpha_{\mathrm d}\log_2(1+\Gamma_n),\eta_{\max}\}\)，达到饱和 SINR 后取 \(\eta_{\max}\)。\(\alpha_{\mathrm d}\) 表征链路实现损失，\(\eta_{\max}\) 为最高频谱效率。两个门限以线性 SINR 代入。各机位置共同改变关联、站内份额与活跃干扰站，通信服务由联合位置决定。

**PRS 的系统级共享规则。** PRS 与数据按固定阶段复用无线资源。定位阶段各站依次广播，同一次广播可供多架 UAV 接收，数据空站仍可发送 PRS。固定单站发送时长与总保护间隔满足

$$
\sum_{m=1}^{M}\tau_m^{\mathrm{PRS}}+\tau_{\mathrm{guard}}\le\tau_{\mathrm p}.
\tag{2.3f}
$$

各站 PRS 发送采用理想时分正交，数据阶段由活跃基站同频并发。单站发送时长 \(\tau_m^{\mathrm{PRS}}\) 和总保护间隔 \(\tau_{\mathrm{guard}}\) 由定位配置给定，因此定位服务可以按固定配置预计算，数据服务则需按联合负载逐周期结算。

### 2.4 PRS/TDOA 定位服务

**固定 PRS 测距模型。** 各站采用相同的固定 PRS 测量配置。基站 \(m\) 至 UAV \(n\) 的等效测距误差方差由 PRS 接收噪声与同步残差共同决定

$$
\begin{aligned}
\sigma_{nm}^2(t)&=\frac{\kappa_{\mathrm{PRS}}}{\rho_{nm}^{\mathrm p}(t)}+c^2s_m^2,\\
\kappa_{\mathrm{PRS}}&=\frac{c^2T_{\mathrm{sym}}^2}
{8\pi^2\sum_j p_j^2j^2},\qquad
\rho_{nm}^{\mathrm p}(t)=\frac{P_m^{\mathrm p}G_m(q_n(t+1))}{N_0F_{\mathrm p}B_{\mathrm p}}.
\end{aligned}
\tag{2.4a}
$$

\(\sigma_{nm}^2\) 的单位为 m\(^2\)，\(\rho_{nm}^{\mathrm p}\) 为 PRS 接收功率 SNR，\(c\) 为光速，\(s_m\) 为基站同步残差标准差（s），\(F_{\mathrm p}\) 为线性噪声系数，\(B_{\mathrm p}\) 为 PRS 接收噪声带宽（Hz）。同一接收链可采用相同的 \(F_{\mathrm p}\) 与 \(F_{\mathrm d}\)，PRS SNR 不复用数据 SINR。

\(\kappa_{\mathrm{PRS}}\) 将固定波形的测距精度关系合并为一个常数，单位为 m\(^2\)：\(T_{\mathrm{sym}}\) 是有效符号时长，\(p_j\) 是固定子载波幅度权重，\(j\) 是按实际频率位置定义的子载波编号。其表达式来自 PRS 时延 CRLB [L5]，须与所用功率归一化、SNR 及有效观测口径配套固定，不能只由标称带宽决定，也不能将稀疏子载波重新连续编号后套用。本文仅保留该系数解释，不把子载波及符号级配置纳入规划变量。

式 (2.4a) 的第一项是固定 PRS 条件下的测距方差近似；第二项由独立同步残差的时间误差乘 \(c\) 转为距离误差后取方差得到 [L7]。采用零均值高斯测量噪声与同步残差，二者相互独立，跨站原始误差独立。共同参考站引起的差分相关性仍须保留，不能据此把 TDOA 各分量当作独立量。

**有效定位集合与发送时刻。** 可用定位站集合 \(\mathcal L(q)\subseteq\mathcal B(q)\) 由达到接收门限、具备几何 LoS 且首径可分辨的基站构成。令 \(K_n(t)=|\mathcal L(q_n(t+1))|\)。按这些基站的原编号排序，重新编号为 1 至 \(K_n(t)\)，选第一站为参考站。NLoS 链路计入第 2.3 节的数据通信及干扰 [L6]。

各站按顺序发送 PRS，因此 TDOA 先扣除已知名义发送时刻。设 \(y_{nm}\) 为接收时刻，\(T_m^{\mathrm{tx}}\) 为名义发送时刻。在定位阶段公共接收机时钟偏差近似恒定的条件下，参考站 1 与站 \(m\) 的距离差观测为

$$
c\big[(y_{n1}-T_1^{\mathrm{tx}})-(y_{nm}-T_m^{\mathrm{tx}})\big]
=d_1(q)-d_m(q)+\varepsilon_{n1}-\varepsilon_{nm}.
\tag{2.4b}
$$

\(q=q_n(t+1)\)，\(d_m(q)=\|q-b_m\|\)，\(\varepsilon_{nm}\) 为方差 \(\sigma_{nm}^2\) 的原始距离误差。公共接收时钟偏差在作差后消失，已知发送时刻差不被误当作传播时延；未校准的时钟漂移不由该消除步骤覆盖。

**TDOA 几何与协方差。** 按上述参考站及站序构造距离差雅可比矩阵 \(D_n(t)\in\mathbb R^{(K_n-1)\times3}\)，第 \(k\) 行为

$$
[D_n(t)]_{k,:}=
\left[\frac{q-b_1}{d_1(q)}-\frac{q-b_{k+1}}{d_{k+1}(q)}\right]^{\!\top},
\quad k=1,\ldots,K_n(t)-1.
\tag{2.4c}
$$

对角项与非对角项统一写成

$$
[R_n(t)]_{kk'}=\sigma_{n1}^2(t)
+\sigma_{n,k+1}^2(t)\delta_{kk'},
\quad k,k'=1,\ldots,K_n(t)-1,
\tag{2.4d}
$$

\(\delta_{kk'}\) 为克罗内克符号。对角元素为两站测距方差之和，非对角元素为公共参考站方差；\(R_n\) 的单位为 m\(^2\)。这与原始误差独立但差分观测相关相一致 [L5、L7]。

位置误差平方下界及位置误差下界分别为

$$
\operatorname{CRLB}_n(t)=\operatorname{tr}
\left[(D_n(t)^\top R_n(t)^{-1}D_n(t))^{-1}\right],
\qquad L_n(t)=\sqrt{\operatorname{CRLB}_n(t)}.
\tag{2.4e}
$$

\(\operatorname{tr}\) 表示迹，\(\operatorname{CRLB}_n\) 以 m\(^2\) 计，\(L_n\) 以 m 计，越小越好。可用站少于四个、\(R_n\) 不可逆或 \(D_n\) 列秩不足时取 \(L_n(t)=+\infty\)。它是在给定位置冻结测量协方差后的条件 PEB；AWGN、有效首径、校准后独立同步残差是适用假设，PEB 不等于实际接收机 RMSE。跨站相关同步误差和未知系统偏差不由式 (2.4d) 自动覆盖。

### 2.5 通定服务地图与候选服务特征

**通定服务地图。** 以第 2.1 节的体素为索引，组织建筑占据、各体素至各基站的遮挡状态和第 2.2 节定义的标称链路增益，并保存第 2.4 节在固定 PRS 配置下的名义 PEB。建筑、站址或无线配置变化时，根据受影响的输入更新对应地图层。这是基于场景和无线模型生成的服务地图 [L9, L24]。

**地图、规划模型与求解器。** 通定服务地图提供空间属性。规划模型结合任务目标、运动规则和联合状态，生成动作掩码，并给出候选动作的安全转移和通定代价。求解器通过该接口获取观测、动作与代价。体素邻接图和按目标计算的导航表属于规划模型，后者在目标及可行图确定后计算并缓存。反事实训练、初始航迹生成和整段细化共享这一接口。该职责划分借鉴 MURM-A* [L27]。

**候选通定服务特征。** 对 UAV \(n\) 的候选体素中心 \(v\)，规划模型结合地图查询、当前站点关联与负载，生成两维服务特征

$$
\widehat{\boldsymbol F}_n(v)=
\left[\widehat f_{C,n}(v),\ \widehat f_{L,n}(v)\right]^\top.
\tag{2.5a}
$$

两分量分别表示归一化的通信和定位服务，帽号表示移动前的候选预览，周期下标从略。候选通信量按式 (2.3a)–(2.3e) 计算，候选 PEB 由式 (2.4a)–(2.4e) 对应的地图层查询。这两类信息共同构成第 2.6 节的候选动作观测。

**通信分量的负载条件。** 控制阶段，根据 \(q_n(t)\) 确定当前关联 \(m_n^0(t)\) 与负载 \(N_m^0(t)\)。活跃 UAV 查询候选 \(v\) 时，保持其他 UAV 的位置与关联不变，仅撤销自身原关联并计入候选关联 \(\widehat m_n(v)\)：

$$
\widehat N_m^{\,n,v}(t)=N_m^0(t)
-\mathbf1\{m_n^0(t)=m\}+\mathbf1\{\widehat m_n(v)=m\}.
\tag{2.5b}
$$

以该负载更新站内份额和活跃干扰站，按式 (2.3e) 得到 \(\widehat{\bar R}_n(v)\)；无接入站时取零。即使本机停在同一体素，其他 UAV 的接入或切换也可能改变本站的时间份额和跨站干扰，因此候选速率须按周期更新。

**定位分量。** 固定 PRS 配置下，在候选体素按式 (2.4e) 查询 \(\widehat L_n(v)\)，定位不可用时取正无穷。定位阶段与数据阶段分开，因此 \(\widehat L_n(v)\) 仅随体素位置和定位配置变化。实际服务按安全筛选后的联合终点结算，供共同奖励和训练使用。第 2.7 节的反事实评估采用同一联合结算规则。

**零点校正归一化。** 通信和定位分别使用独立的斜率与过渡位置

$$
\Phi(x;\tau,\alpha)=
\frac{S(\alpha(x-\tau))-S(-\alpha\tau)}{1-S(-\alpha\tau)},
\qquad S(x)=\frac1{1+e^{-x}},\quad x\ge0,\ \alpha>0.
\tag{2.5c}
$$

\(\tau\) 控制过渡位置，\(\alpha\) 控制斜率；\(\Phi(0)=0\)，输入增大时趋于 1。通信服务评分为

$$
\widehat f_{C,n}(v)=
\begin{cases}
\Phi\!\left(\widehat{\bar R}_n(v);R_{\mathrm{req}}-\delta_C,\alpha_C\right),
&\mathcal B(v)\ne\varnothing,\\
0,&\text{其他情形},
\end{cases}
\tag{2.5d}
$$

定位服务评分为

$$
\widehat f_{L,n}(v)=
\begin{cases}
\Phi\!\left(\dfrac1{\widehat L_n(v)};
\dfrac1{L_{\mathrm{req}}+\delta_L},\alpha_L\right),
&\widehat L_n(v)<+\infty,\\
0,&\text{其他情形}.
\end{cases}
\tag{2.5e}
$$

\(R_{\mathrm{req}}>0\) 为最低通信速率（bit/s），\(L_{\mathrm{req}}>0\) 为最大允许 PEB（m）；\(0\le\delta_C<R_{\mathrm{req}}\)，\(\delta_L\ge0\)，两类偏移分别与相应物理量同单位。\(\alpha_C\) 与速率的单位互为倒数，\(\alpha_L\) 以 m 计，使两个 Sigmoid 的自变量均无量纲。定位误差先取倒数，故映射过渡位置为 \(1/(L_{\mathrm{req}}+\delta_L)\)。

式 (2.5e) 采用有限 PEB 作为定位有效条件，对应至少四个有效定位站及满秩信息矩阵。正常定位时 \(\widehat L_n(v)>0\)，其趋零极限的定位服务评分取 1。第 2.7 节使用相同映射处理实际联合动作的 \(\bar R_n(t)\) 和 \(L_n(t)\)。连续评分用于比较服务质量，逐周期达标由物理量与门限的比较判定。

**通定服务地图的有效性检验。** 在 MAPPO 训练之外，分别检验体素对空间服务条件的表征精度，以及负载变化时的通信预览精度。比较归一化前的周期平均速率与 PEB，便于用物理单位解释偏差。

| 检验 | 测试与参考值 | 评价指标 |
|---|---|---|
| 体素表征精度 [L23, L24] | 在开阔区域与遮挡边界附近选取可飞体素内的非中心点。固定其他 UAV 的位置、活跃状态及无线配置，在同一服务模型下比较体素中心查表后得到的服务值与测试坐标直接重算的服务值。 | 速率平均绝对误差（Mbit/s）、双方 PEB 均有限时的 PEB 平均绝对误差（m）、定位可用性不一致率。 |
| 负载变化下的通信预览 [L24] | 对同一候选体素，分别以固定参考负载和决策时负载生成速率预览，以按执行后的联合位置和活跃状态重算的速率为参考。覆盖其他 UAV 关联不变、接入、退出或换站的情形。三种速率均采用式 (2.3e) 的周期平均口径。 | 速率平均绝对误差（Mbit/s），按负载变化情形报告。 |

按 \(\bar R\ge R_{\mathrm{req}}\) 和 \(L\le L_{\mathrm{req}}\) 分别判定通信、定位达标。定位不可用计为未达标。在预测达标的样本中，统计参考值未达标的比例，并同时报告预测达标样本数。上述检验量化体素近似和候选服务预览误差。规划与训练收益的验证口径见第 3.5 节。

### 2.6 规划模型、局部观测与安全执行

**可行图与连续安全。** 规划模型从第 2.1 节的可行体素构造单机邻接图 \(G=(\mathcal V_G,\mathcal E_G)\)。启用连续通定约束时，节点还需满足保守通信速率下界不低于 \(R_{\mathrm{req}}\)、PEB 不超过 \(L_{\mathrm{req}}\)。速率下界对其他活跃 UAV 可能形成的同站用户数及异站干扰取保守值。动作编码 0 表示悬停，其余 26 个编码对应相邻体素中心。实际执行位移及速度约束为

$$
\Delta q_n(t)=q_n(t+1)-q_n(t),\qquad
\|\Delta q_n(t)\|\le v_{\max}\tau_{\mathrm{move}}.
\tag{2.6a}
$$

\(v_{\max}\) 为最大速度（m/s）。面、棱、顶点邻接的位移长度不同，不能因属于 26 邻域就跳过速度检查。各机在固定移动阶段内同步、匀速直线运动，整段须满足

$$
q_n(t)+\alpha\Delta q_n(t)\in\mathcal F_n,
\qquad\forall\alpha\in[0,1],
\tag{2.6b}
$$

\(\mathcal F_n\) 为考虑建筑、机体包络和安全裕量后的机体中心可行区域，\(\alpha\) 为移动进度。任意不同 UAV，包括已到达者，须满足

$$
\min_{\alpha\in[0,1]}
\left\|\big(q_n(t)+\alpha\Delta q_n(t)\big)
-\big(q_{n'}(t)+\alpha\Delta q_{n'}(t)\big)\right\|
\ge d_{\mathrm{safe}}.
\tag{2.6c}
$$

\(d_{\mathrm{safe}}\) 是最小机间距。该约束检查同一时刻的连续间距，覆盖同体素、相向交换、异边中途相交及接近悬停机等情形 [L11]。令相对起点 \(r=q_n-q_{n'}\)、相对位移 \(w=\Delta q_n-\Delta q_{n'}\)，当 \(w\ne0\) 时最近进度为 \(\alpha_* =\operatorname{clip}(-r^\top w/\|w\|^2,0,1)\)；\(w=0\) 时距离恒定。因此可直接求最小距离，无需依靠稀疏时间采样。

单机掩码检查节点与单机运动段的可行性，多机安全由联合执行检查保证。完整候选联合动作满足式 (2.6c) 时直接通过安全筛选。出现冲突时，从全员悬停开始按固定编号逐机尝试替换，接受前检查其与当前全部执行段的连续间距 [L12、L13]。初态安全、悬停可行、位置准确且动作同步执行时，每次替换均保持模型内安全。

**到达保护与航迹登记。** 记 \(H_t\) 为任务剩余周期，\(\mathcal P_t\) 为已保留的联合续飞动作序列，且 \(|\mathcal P_t|\le H_t\)。续飞期限余量为 \(S_t=H_t-|\mathcal P_t|\)。当前候选动作通过连续安全筛选后，当步可沿已登记方案执行，或在执行后仍可保留期限内的安全续飞方案时接受。若无法确认候选动作后的续飞，安全端执行已保留方案的下一步。完整联合航迹也可作为续飞方案登记。登记前检查当前起点、每条边、式 (2.6c) 的连续间距、各机到达后停留和全员在期限内到达。登记后每个已验证前缀均对应一条有效续飞后缀。

**Dec-POMDP 与局部观测。** 定义带安全协调的决策过程 [L21]：

$$
\mathcal D=\left\langle\mathcal U,\mathcal S,\{\mathcal A_n\},P,
\{\mathcal O_n\},Z,r,b_0^{\mathrm{tar}},\mathcal G\right\rangle.
\tag{2.6d}
$$

\(\mathcal U\) 为 UAV 集合，\(\mathcal S\) 为全局状态空间，\(\mathcal A_n\) 为含悬停的候选动作空间，\(P\) 为含安全映射的状态转移规则；\(\mathcal O_n,Z\) 为局部观测空间及联合观测生成规则，\(r\) 为共同奖励，\(b_0^{\mathrm{tar}}\) 为正式任务联合起点分布，\(\mathcal G=\{x:\chi_1=\cdots=\chi_U=0\}\) 为全员到达的零奖励吸收终态集合。

全局状态为

$$
x_t=\big(q_1(t),\ldots,q_U(t),g_1,\ldots,g_U,
\chi_1(t),\ldots,\chi_U(t),H_t,\mathcal P_t\big).
\tag{2.6e}
$$

在给定地图和无线配置时，当前关联、负载与可用服务由联合位置和活跃标志派生。剩余周期和续飞方案使到达保护的转移可由当前状态复现。地图与无线配置作为任务环境的固定上下文。

策略的局部观测由 Actor 网络输入 \(o_n(t)\) 和导航先验使用的续飞余量组成

$$
\begin{aligned}
\widetilde o_n(t)&=\Omega_n(x_t)=\big(o_n(t),S_t\big),\\
o_n(t)&=\big(q_n(t),g_n,\chi_n(t),\mathcal C_n(t),\mathcal N_n(t),\boldsymbol N^0(t),H_t\big).
\end{aligned}
\tag{2.6f}
$$

\(\mathcal C_n\) 按 27 个固定动作槽存储可行标志、候选终点的剩余航程及第 2.5 节定义的候选通定服务特征。不可行动作槽置零并掩码，采样前允许的动作集合记为 \(\mathcal A_n^{\mathrm{adm}}(x_t)\)。\(\mathcal N_n\) 包含邻机相对位置、活跃标志及有效标志，按距离和编号排序，并按固定槽位数 \(K_{\mathrm{nbr}}\) 截断补零。已到达的邻机仍计入位置观测与安全检查。\(\boldsymbol N^0(t)=(N_1^0(t),\ldots,N_M^0(t))\) 为广播的当期负载。Actor 的网络输入使用归一化后的剩余航程和剩余周期。

若 \(\boldsymbol\Omega(x)=(\Omega_1(x),\ldots,\Omega_U(x))\)，则联合观测概率为 \(Z(\widetilde{\boldsymbol o}\mid x)=\mathbf1\{\widetilde{\boldsymbol o}=\boldsymbol\Omega(x)\}\)。续飞余量由规划模型或安全端提供，局部观测仍只包含邻机摘要和共享负载等信息，属于部分可观测设定。

**候选动作、执行动作与转移。** 训练时，各 UAV 根据带导航先验的共享策略独立采样候选动作。记联合候选动作为 \(\boldsymbol a_t\)、连续安全与到达保护规则为 \(\Psi\)、执行动作为 \(\widetilde{\boldsymbol a}_t\)，则

$$
(\widetilde{\boldsymbol a}_t,\mathcal P_{t+1})=\Psi(x_t,\boldsymbol a_t),\qquad
x_{t+1}=\mathcal T(x_t,\widetilde{\boldsymbol a}_t,\mathcal P_{t+1}).
\tag{2.6g}
$$

给定 \((\widetilde{\boldsymbol a},\mathcal P^+)=\Psi(x,\boldsymbol a)\)，转移概率为 \(P(x'\mid x,\boldsymbol a)=\mathbf1\{x'=\mathcal T(x,\widetilde{\boldsymbol a},\mathcal P^+)\}\)。任务进行时，目标保持不变，位置按执行位移更新，\(H_{t+1}=H_t-1\)，活跃标志满足 \(\chi_n(t+1)=\chi_n(t)\mathbf1\{q_n(t+1)\notin g_n\}\)。已到达者仅允许悬停。全员到达后进入吸收态。

采样的候选动作及其概率用于策略更新，执行动作用于状态转移和服务结算。规划模型以同一套安全映射和服务规则处理实际联合动作与第 2.7 节的反事实分支 [L14]。

**按目标预计算剩余航程。** 令 \(\mathcal V_{g_n}\) 为目标区域 \(g_n\) 内的可行体素。对单机图 \(G\)，分别定义从体素 \(v\) 到 \(\mathcal V_{g_n}\) 的最短物理航程 \(d_n(v)\) 和最少飞行步数 \(h_n(v)\)

$$
d_n(v)=\min_{\mathcal Q:v\leadsto\mathcal V_{g_n}}\sum_{(u,w)\in\mathcal Q}
\|c^v_w-c^v_u\|,\qquad
h_n(v)=\min_{\mathcal Q:v\leadsto\mathcal V_{g_n}}|\mathcal Q| .
\tag{2.6h}
$$

\(\mathcal Q\) 是图上的有序边序列，\(|\mathcal Q|\) 为边数，\(d_n(v)\) 以 m 计，\(h_n(v)\) 以周期计。目标处取零，不可达时取正无穷。以目标体素为源在对称邻接图上分别运行 Dijkstra 和广度优先搜索，可一次得到各体素的两张表 [L24, L29]。动作 \(a\) 的候选终点记为 \(v_n'(t,a)\)，其剩余航程为 \(d_{n,t}(a)=d_n(v_n'(t,a))\)，由规划端查表后提供给 Actor [L30]。该量是既定单机可行图上的最短航程，联合绕行、等待和悬停避让由后续多机规划处理。

**带容差的导航先验。** 令 \(d_{n,t}^{*}=\min_{a\in\mathcal A_n^{\mathrm{adm}}(x_t)}d_{n,t}(a)\)，\(d_{\mathrm{step}}=\sqrt{3}\Delta r\) 为动作编码的最大单步位移。对可行动作定义实际航程容差 \(\varepsilon_{n,t}\) 及加到 Actor 输出分数上的偏置 \(b^{\mathrm{nav}}_{n,t}(a)\)

$$
\varepsilon_{n,t}=\min\!\left\{
\varepsilon_{\mathrm{nav}},\
\frac{d_{n,t}(0)-d_{n,t}^{*}}{2},\
d_{n,t}^{*},\
d_{\mathrm{step}}S_t
\right\},\qquad
b^{\mathrm{nav}}_{n,t}(a)=
-\frac{\kappa_{\mathrm{nav}}}{d_{\mathrm{step}}}
\big[d_{n,t}(a)-d_{n,t}^{*}-\varepsilon_{n,t}\big]_+ .
\tag{2.6i}
$$

\(\varepsilon_{\mathrm{nav}}\) 为航程容差上限（m），\(\kappa_{\mathrm{nav}}\) 为无量纲导航权重，\([z]_+=\max(z,0)\)。航程差在容差内的候选保留 Actor 的原始排序，超过容差的候选按额外航程扣分。容差随可用推进量、剩余航程和续飞余量收紧。记 \(\ell_{n,t}(a)\) 为加上该偏置后的动作分数。共享策略 \(\pi_\theta(a\mid o_n(t),S_t)\) 是这些分数在可行动作集合上的 Softmax 分布，非法动作的概率取零。训练采样、反事实基准和 PPO 概率比使用同一分布，起飞前推演取分数最大的可行动作。

### 2.7 团队目标与反事实 MAPPO 引导的联合轨迹规划

**轨迹优化目标。** 对第 2.6 节规划模型生成的安全轨迹，最小化团队平均累计代价

$$
\begin{aligned}
\min_{\{q_n(t)\},\{T_n\}}\quad
J&=\frac1U\sum_{n=1}^{U}\sum_{t=0}^{T_n-1}
\left[1+\lambda\big(1-s_n(t)\big)\right]\\
\mathrm{s.t.}\quad
q_n(0)&=q_n^{\mathrm{start}},\quad\forall n,\\
q_n(t+1)&\in\mathcal V_n^{\mathrm{adj}}(t),\quad\forall n,t,\\
T_n&=\min\{t\ge0:q_n(t)\in g_n\}<\infty,\quad\forall n,\\
q_n(t)&=q_n(T_n),\quad\forall n,\ t\ge T_n,\\
&\text{满足式 (2.6a)–(2.6c)},\quad 0\le t<T_{\mathrm{done}}.
\end{aligned}
\tag{2.7a}
$$

\(\mathcal V_n^{\mathrm{adj}}(t)\) 表示本机当前体素中心及其相邻可行中心集合。\(T_n\) 是首次到达周期，初始已在目标内时取零。\(T_{\mathrm{done}}=\max_nT_n\) 是团队全部完成的周期。\(\lambda\ge0\) 为时间与服务的权衡系数，\(s_n(t)\) 是联合移动后按第 2.3–2.5 节结算和归一化的实际加权服务。

**通信定位权重与累计代价。** 加权服务定义为 [L22]

$$
s_n(t)=w_Cf_C\!\big(\bar R_n(t)\big)+w_Lf_L\!\big(L_n(t)\big),
\qquad w_C,w_L\ge0,\quad w_C+w_L=1.
\tag{2.7b}
$$

\(w_C,w_L\) 分别调节通信与定位偏好，\(\lambda\) 调节总体服务与完成时间。\(s_n(t)\in[0,1]\)，两类服务可按权重相互补偿。通信和定位门限用于达标评价，在连续通定任务中同时用于筛选第 2.6 节的图节点。累计代价展开为

$$
J=\frac1U\sum_{n=1}^{U}T_n
+\frac\lambda U\sum_{n=1}^{U}\sum_{t=0}^{T_n-1}
\left[1-w_Cf_C\!\big(\bar R_n(t)\big)-w_Lf_L\!\big(L_n(t)\big)\right].
\tag{2.7c}
$$

第一项是各机完成周期数的平均值，乘以 \(\Delta t\) 后得到平均完成时间。第二项是累计服务欠缺。\(\lambda=0\) 时只考虑平均完成周期数，\(\lambda\) 增大时更重视沿途服务。每个活跃周期产生正代价，因此改善服务的收益需要抵偿额外绕行增加的完成周期。

**共同奖励及等价关系。** 将式 (2.7a) 的周期平均成本记为

$$
c_t=\frac1U\sum_{n=1}^{U}\chi_n(t)
\left[1+\lambda\big(1-s_n(t)\big)\right],\qquad r_t=-c_t,
\tag{2.7d}
$$

学习目标与轨迹代价的关系为

$$
\mathbb E\!\left[\sum_{t=0}^{T_{\mathrm{done}}-1}r_t\right]
=-\mathbb E[J],\qquad r_t=-c_t,\qquad\gamma_{\mathrm{RL}}=1.
\tag{2.7e}
$$

周期开始的活跃标志 \(\chi_n(t)\) 使到达当步仍计入服务和代价，且 \(\sum_t\chi_n(t)=T_n\)。将有限和按 UAV 重排得 \(\sum_t c_t=J\)，再取相同期望即可得到式 (2.7e)。等价性依赖相同初态分布、执行轨迹、服务规则及终止条件，适用于有限期望代价的策略 [L18]。由 \(0\le s_n(t)\le1\) 还可得

$$
\frac1U\sum_nT_n\le J\le\frac{1+\lambda}{U}\sum_nT_n.
\tag{2.7f}
$$

采样从任务规定的初态分布 \(b_0^{\mathrm{tar}}\) 开始。全员到达为真终止，终态价值置零。人工截断使用末状态价值进行自举 [L17]。下文的反事实基准使用同一个团队奖励，以便逐机更新仍对应上述轨迹代价。

#### 2.7.1 基于规划模型反事实估值的 MAPPO

**共享资源与逐机归因。** 第 2.5 节的单机候选预览用于构造本机的动作观测。团队奖励则取决于全体执行动作。若某站已有 \(N\) 个活跃用户，再接入一架 UAV 且原用户的 SINR 保持相同，式 (2.3e) 给出原用户的速率变为原来的 \(N/(N+1)\)。若换站还改变活跃干扰站集合，则按式 (2.3d) 更新受影响链路的 SINR。借鉴 COMA 和差分奖励的逐机归因思想 [L25, L26]，规划模型复用逐站增益图和 PEB，回算单机替代动作对团队的影响，为 MAPPO 的 Actor 构造逐机优势。

**逐机替代动作。** 在实际采样记录 \((x_t,\boldsymbol o_t,\boldsymbol a_t,r_t,x_{t+1})\) 上，固定其他 UAV 的当步候选动作 \(\boldsymbol a_{-n,t}\)，将第 \(n\) 架活跃 UAV 的候选动作依次替换为 \(b\in\mathcal A_n^{\mathrm{adm}}(x_t)\)，得到联合候选动作 \(\boldsymbol a_t^{n\leftarrow b}\)。每个分支从同一决策前状态出发，按式 (2.6g) 得到安全执行后的下一状态 \(x_{t+1}^{n,b}\)，再按式 (2.7b) 和 (2.7d) 计算团队奖励 \(r_t^{n,b}\)。固定的是队友的候选动作。若安全协调改变任一执行动作，基站负载、速率和 PEB 均按筛选后的联合终点计算。各分支独立使用决策前状态的副本，包括已启用的到达保护所需信息。

**反事实基准与策略更新。** 规划模型计算一步奖励，集中 Critic 估计从分支下一状态继续执行旧策略的回报。记冻结的采样策略和价值网络为 \(\pi_{\mathrm{old}}\) 和 \(V_{\phi_{\mathrm{old}}}\)，定义

$$
\begin{aligned}
\widetilde Q_{n,t}(b)
&=r_t^{n,b}+\gamma_{\mathrm{RL}}V_{\phi_{\mathrm{old}}}(x_{t+1}^{n,b}),\\
B_{n,t}
&=\sum_{b\in\mathcal A_n^{\mathrm{adm}}(x_t)}
\pi_{\mathrm{old}}(b\mid o_n(t),S_t)\,\widetilde Q_{n,t}(b).
\end{aligned}
\tag{2.7g}
$$

终态的后续价值置零。\(B_{n,t}\) 是队友候选动作给定时，本机按采样策略选动作的平均估值。从实际采样轨迹计算团队广义优势估计（GAE）\(\widehat A_t^{\mathrm{GAE}}\)，沿轨迹衰减累加一步时序差分误差 \(r_t+\gamma_{\mathrm{RL}}V_{\phi_{\mathrm{old}}}(x_{t+1})-V_{\phi_{\mathrm{old}}}(x_t)\)，累加至回合或采样批次边界。将其还原为团队回报目标 \(\widehat G_t\)，再用反事实基准形成逐机 Actor 优势

$$
\widehat G_t=\widehat A_t^{\mathrm{GAE}}+V_{\phi_{\mathrm{old}}}(x_t),
\qquad
\widehat A_{n,t}^{\mathrm{CF}}=\widehat G_t-B_{n,t}.
\tag{2.7h}
$$

Critic 以全队位置、目标、活跃标志和剩余周期为输入，用 \(\widehat G_t\) 拟合集中状态价值。Actor 将 \(\widehat A_{n,t}^{\mathrm{CF}}\) 代入 PPO 的裁剪目标 [L28]，概率比按实际采样的候选动作 \(a_{n,t}\) 计算。一轮 PPO 更新期间固定基准、回报目标和反事实分支估值。

**理论性质。** 在给定采样前状态及观测后各机独立采样的条件下，\(B_{n,t}\) 对本机实际抽到的 \(a_{n,t}\) 是常量。对未裁剪的策略梯度，其乘上策略得分函数后的条件期望满足

$$
\left.
\mathbb E_{\pi_{\mathrm{old}}}\!\left[
B_{n,t}\nabla_\theta\log\pi_\theta(a_{n,t}\mid o_n(t),S_t)
\mid x_t,\boldsymbol o_t,\boldsymbol a_{-n,t}\right]
\right|_{\theta=\theta_{\mathrm{old}}}
=B_{n,t}\left.\nabla_\theta\sum_b\pi_\theta(b\mid o_n(t),S_t)
\right|_{\theta=\theta_{\mathrm{old}}}=0.
\tag{2.7i}
$$

式 (2.7i) 给出未裁剪策略梯度中基准项的零期望性质。当步服务精度取决于传播和定位模型，后续回报由 Critic 近似。

**反事实动作排序。** 对同一架活跃 UAV、同一状态下的两项候选动作 \(a,b\)，仅在两者均落入式 (2.6i) 的航程容差时比较。令 \(\mathcal I\) 为一个训练小批次内满足上述条件的有序对索引集合，\(u_{n,t}^{ab}=[\widetilde Q_{n,t}(a)-\widetilde Q_{n,t}(b)]_+\)，则辅助排序损失为

$$
\mathcal L_{\mathrm{rank}}=
\frac{\displaystyle\sum_{(n,t,a,b)\in\mathcal I}u_{n,t}^{ab}
\log\!\left(1+\exp\!\left[-\big(\ell_{n,t}(a)-\ell_{n,t}(b)\big)\right]\right)}
{\displaystyle\max\!\left\{\epsilon_0,\sum_{(n,t,a,b)\in\mathcal I}u_{n,t}^{ab}\right\}} .
\tag{2.7j}
$$

\(\epsilon_0>0\) 为数值稳定常数，\(\ell_{n,t}\) 取当前 Actor 在式 (2.6i) 加入导航偏置后的分数。反事实估值差决定动作对的训练权重。Actor 最小化负的 PPO 裁剪目标，减去加权策略熵，再加上 \(\eta_{\mathrm{rank}}\mathcal L_{\mathrm{rank}}\)，其中 \(\eta_{\mathrm{rank}}\ge0\) 控制辅助排序权重。训练小批次的分支目标沿用采样时冻结的估值。

#### 2.7.2 起飞前联合航迹生成与逐机细化

**初始航迹生成。** 从同一任务初态出发，冻结 Actor，在规划模型上先按式 (2.6i) 的分数逐周期推演，生成一套安全的联合初始航迹。由式 (2.6h) 的 \(h_n\) 还可以生成第二套候选。对每架活跃 UAV，仅在使候选终点剩余步数最小的可行动作中，按 Actor 分数选动作。第二套候选在第一套的完成期限内全员到达且航迹有差异时纳入细化。推演过程共用连续安全与到达保护规则。

**带期限的逐机重规划。** 对任一初始航迹，记 \(T_n^{(0)}\) 为本机到达周期，\(T_{\mathrm{done}}^{(0)}=\max_nT_n^{(0)}\) 为该方案的团队完成周期。第 \(n\) 架 UAV 的重规划期限为

$$
D_n=\min\{T_n^{(0)}+\Delta_H,\ T_{\mathrm{done}}^{(0)}\},
\tag{2.7k}
$$

其中 \(\Delta_H\ge0\) 是允许的个体绕行周期余量。重规划时固定其余 UAV 已有的整段航迹及逐周期活跃状态，在 \((t,v)\) 构成的时空图上搜索第 \(n\) 架 UAV 的路线。候选边 \(u\to v\) 通过图 \(G\) 的邻接检查，并与所有已固定运动段满足式 (2.6c)。由周期 \(t\) 移动至 \(v\) 时，要求 \(t+1+h_n(v)\le D_n\)。到达目标后，目标体素上的悬停段仍须与队友后续运动保持安全间距。

**动态规划与团队代价。** 记 \(c_t^{(+n)}(v)\) 为第 \(n\) 架 UAV 活跃且当步到达 \(v\) 时的团队代价，其他 UAV 按固定航迹结算。记 \(c_t^{(-n)}\) 为相同队友位置和活跃状态下，第 \(n\) 架 UAV 退出业务时的团队代价。二者均按式 (2.7d) 使用同一总机数 \(U\) 归一化，并重算关联、站内负载、跨站干扰及有效定位得分。令 \(\mathcal B_{n,t}(v)\) 为符合期限与安全条件的前驱体素集合，累积代价递推为

$$
F_{n,t+1}(v)=\min_{u\in\mathcal B_{n,t}(v)}
\left[F_{n,t}(u)+c_t^{(+n)}(v)-c_t^{(-n)}\right].
\tag{2.7l}
$$

\(F_{n,0}(v_n^{\mathrm{start}})=0\)，其余初值为正无穷。第 \(n\) 架 UAV 到达当步仍计入 \(c_t^{(+n)}(v)\)，后续周期采用 \(c_t^{(-n)}\)。在固定的联合比较区间内，\(\sum_t c_t^{(-n)}\) 对该机的候选路线相同，因此最小化累积差额等价于在固定队友航迹时最小化联合任务代价。对满足期限和后续悬停安全条件的目标节点比较终值，经前驱回溯得到候选路线。

**基准航迹的接受准则。** 将候选路线替换进全队航迹，重算式 (2.7a) 的累计代价。只有代价严格下降且整段航迹通过第 2.6 节的校验时才接受。按固定 UAV 编号依次处理，每次使用已更新的队友航迹，每套初始航迹最多细化 \(K_{\mathrm{ref}}\) 轮，一轮无接受则提前终止。当前配置取 \(\Delta_H=2\)、\(K_{\mathrm{ref}}=2\)，从合格航迹中选取累计代价最低者作为基准。该阶段的累计代价随接受更新单调下降，子问题的最优性限于既定队友航迹、可行图与期限。先生成可行解再迭代改轨的组织方式可参考 [L31]。

**高 PEB 路段细化。** 在连续通定可行图上，取基准航迹所有在途样本的 PEB 第 95 百分位 \(Q_{0.95}^{(0)}\)。按仿真配置的三个比例分别产生触发值 \(H\)，从同一基准航迹独立进行逐机细化。式 (2.7l) 中的周期代价替换为

$$
c_t^{(H)}
= c_t + \frac{w_L}{U}\sum_{n:\chi_n(t)=1}
\left(\mathbf 1_{\{L_n(t)>H\}}+\left[\frac{L_n(t)}{H}-1\right]_+\right).
$$

\([x]_+=\max(0,x)\)，惩罚项刻画超过触发值的在途样本及其误差幅度。候选航迹仍用原公共代价、物理吞吐率和 PEB 结算。要求全程安全可达、团队周期数不增加，并满足单机航程、平均吞吐率和公共累计代价的相对预算。只采用 PEB 第 95 百分位严格低于基准的候选方案，并在合格方案中选择该分位数最低者。找不到合格方案时沿基准航迹执行。各比例与预算见 [CL 仿真设计](CL仿真设计.md)。

#### 2.7.3 训练、起飞前求解与执行流程

算法输入为基础地图、任务目标、固定无线配置和规划模型，输出为可按周期执行的联合航迹。共享 Actor 及集中 Critic 在训练阶段更新，起飞前求解使用已训练的 Actor 和当前任务地图 [L14]。

```text
离线训练
    采样带导航先验的局部动作，执行联合安全转移并记录团队回报
    从同一决策前状态回算逐机替代动作，计算反事实基准和动作排序目标
    用真实轨迹的 GAE 回报训练 Critic，用裁剪目标和排序损失更新 Actor
起飞前求解
    用冻结 Actor 推演完整联合航迹，并尝试按最少步数筛选动作的候选方案
    对每套可行初始航迹逐架做带期限的时空动态规划
    接受降低全队累计代价且通过整段校验的改轨
    以总代价最低的合格航迹为基准，尝试避开高 PEB 路段
    在安全和任务预算内选择 PEB 第 95 百分位最低的合格航迹，登记执行
飞行执行
    位置匹配时沿登记航迹执行，按实际移动终点结算通定服务
    位置偏离时由共享 Actor 提案，连续安全检查与到达保护筛选动作
```

整段求解由起飞前规划端集中完成。飞行中的控制、同步移动、定位和数据传输按第 2.1 节的周期顺序执行。

### 2.8 计算规模与适用范围

**建图与按目标查询。** 令 \(V_0=|\mathcal V_{\mathrm{feas}}|\)、\(V=|\mathcal V_G|\)、\(E=|\mathcal E_G|\)、\(A=27\)。逐链路检查建筑、逐体素直接求逆计算定位矩阵时，基础图及定位表的朴素开销为 \(O(V_0MN_b+V_0M^3)\)。用二叉堆求最短航程并用广度优先搜索求最少步数，按 \(U\) 个不同目标计算的开销上界为 \(O(U(V+E)\log V)\)。距离表及步数表合计占 \(O(UV)\) 空间，每个动作的剩余航程可由候选体素索引直接查询。

**采样与反事实训练。** 对全部单机候选位置生成负载条件预览约需 \(O(AUM)\)，逐机排序邻机约需 \(O(U^2\log U)\)。训练复用实际联合动作的结果，逐机替换共涉及至多 \(1+\sum_{n:\chi_n(t)=1}(|\mathcal A_n^{\mathrm{adm}}(x_t)|-1)\) 个联合动作。各分支复用逐站增益和 PEB，进行联合安全检查及通定结算，再由 Critic 估计后续回报。候选动作排序在一个活跃 UAV 的样本上至多比较 \(O(A^2)\) 个有序对。

**起飞前求解。** 至多生成两套完整的 Actor 推演航迹，每套至多进行 \(K_{\mathrm{ref}}\) 轮逐机细化。高 PEB 路段细化对每个触发值增加至多 \(K_{\mathrm{ref}}\) 轮搜索。第 \(n\) 架 UAV 的子问题有至多 \(D_n V\) 个时空节点和 \(D_n VA\) 条候选边。每条边最多检查与 \(U-1\) 段固定航迹的间距，同一时间层的同一终点共用一次联合服务计算。前驱表的空间上界为 \(O(D_n V)\)。最少步数剪枝与连续安全筛选共同限制实际搜索范围。

**执行与适用条件。** 正常周期使用已登记航迹，控制端汇总位置并下发动作需 \(O(U)\) 条定长消息。位置偏离时启用 Actor 提案与安全筛选，邻机摘要总载荷为 \(O(UK_{\mathrm{nbr}})\)，共享负载广播包含 \(M\) 项。两种执行方式的当步计算与消息交付均受 \(\tau_{\mathrm{sig}}\) 约束。方法适用于给定地图、目标和无线模型的任务，位置准确、控制可靠和同步直线运动是安全校验的前提。任务目标或可行图更新时重算导航表；改变 \(U\) 或 \(M\) 时重新核查输入接口、空间可行性、定位时序与调度条件。

<a id="part-evidence"></a>

## 第三部分：文献支撑与意见回应

### 3.1 文献支撑表

正文以 L 编号关联模型、算法及其适用条件的文献依据。

| 编号 | 文献与可追踪位置 | 用途 |
|---|---|---|
| L1 | [3GPP TR 36.777 V15.0.0](https://www.3gpp.org/ftp/Specs/archive/36_series/36.777/36777-f00.zip)，附录 A.1、表 B-2 及注 3–4 | UMi-AV 条件损耗、自由空间下限及适用域，对应式 (2.2c)–(2.2f)。几何遮挡、固定同功率与时分协议为本文设置。 |
| L2 | Esrafilian 等，[Three-Dimensional-Map-Based Trajectory Design in UAV-Aided Wireless Localization Systems](https://doi.org/10.1109/JIOT.2020.3021611)，第三节 B | 三维地图与线段 LoS 判断，不直接移植其定位体制。 |
| L3 | Al-Hourani 等，[Modeling Air-to-Ground Path Loss for Low Altitude Platforms in Urban Environments](https://doi.org/10.1109/GLOCOM.2014.7037248)，第三节表 I | 建筑覆盖率、密度及高度统计；三个统计参数不替代具体建筑几何。 |
| L4 | Šimůnek 等，[Excess Loss Model for Low Elevation Links in Urban Areas for UAVs](https://www.radioeng.cz/fulltexts/2011/11_03_561_568.pdf)，第二至四节 | 低仰角传播局限说明，不额外叠加经验损耗。 |
| L5 | del Peral-Rosado 等，[Achievable Localization Accuracy of the Positioning Reference Signal of 3GPP LTE](https://spcomnav.uab.cat/docs/conferences/DelPeral_ICL-GNSS_2012.pdf)，第三节 A、第四节 | 固定 PRS 时延精度关系及差分误差相关性；支持系数化处理的基础，不证明本文已消除城市多径。 |
| L6 | Shen 与 Win，[Fundamental Limits of Wideband Localization—Part I](https://arxiv.org/pdf/1006.0888)，第二节 B、第三节 A–B | 位置误差界的定义，以及无可信偏差先验时保守排除未知 NLoS 测量；有效首径是独立假设。 |
| L7 | Dureppagari 等，[UAV-Aided Indoor Localization of Emergency Response Personnel](https://par.nsf.gov/servlets/purl/10434015)，同步误差与 TDOA 建模部分 | 同步残差进入原始距离误差后作差，不移植其室内偏差数值。 |
| L8 | Xie 等，[GeoAgg-HSAC](writing_refs/GeoAgg-HSAC_an_RL-based_Framework_for_Trajectory_and_Resource_Optimization_in_Mountainous_UAV_Integrated_Localization_and_Communication_Networks.pdf)，第二节 A–C | ILAC 与地理信息辅助轨迹的相关工作，其服务对象、定位方式及优化变量不同。 |
| L9 | Gesbert 等，[UAV-Aided RF Mapping for Sensing and Connectivity in Wireless Networks](https://arxiv.org/pdf/2205.03335) | 无线地图辅助决策及基于模型的空间服务表示。 |
| L10 | Yi 等，[Joint 3D Positioning and Power Allocation for UAV Relay Aided by Geographic Information](https://arxiv.org/pdf/2110.05715) | 地理信息辅助中继部署与功率优化；其中 positioning 指中继部署位置。 |
| L11 | Andreychuk 等，[Multi-Agent Pathfinding with Continuous Time](https://www.ijcai.org/proceedings/2019/0006.pdf)，第二、三节 | 连续运动及中途冲突；本文安全性由式 (2.6b)–(2.6c)及筛选规则给出。 |
| L12 | Čáp 等，[Prioritized Planning Algorithms for Trajectory Coordination of Multiple Mobile Robots](https://doi.org/10.1109/TASE.2015.2445780)，第三节 B–C | 等待备选与顺序协调思想，不继承完整路径求解保证。 |
| L13 | ElSayed-Aly 等，[Safe Multi-Agent Reinforcement Learning via Shielding](https://ifaamas.csc.liv.ac.uk/Proceedings/aamas2021/pdfs/p483.pdf)，第四节 | 候选动作经安全层筛选的执行结构，不替代本文几何安全证明。 |
| L14 | Yu 等，[The Surprising Effectiveness of PPO in Cooperative Multi-Agent Games](https://arxiv.org/html/2103.01955v4)，第三节 | 共享 Actor、集中 Critic 与 MAPPO，不提供本任务收敛证明。 |
| L17 | Pardo 等，[Time Limits in Reinforcement Learning](https://proceedings.mlr.press/v80/pardo18a/pardo18a.pdf)，第三节 | 区分真终止与人工截断。 |
| L18 | Bertsekas 与 Tsitsiklis，[An Analysis of Stochastic Shortest Path Problems](https://www.mit.edu/~jnt/Papers/J034-91-berts-SSP.pdf) | 未折扣正运行成本的任务结构，不直接继承其算法结论。 |
| L19 | 审稿人建议的 [CiUAV 全文](writing_refs/CiUAV_Scalable_Device-Free_Indoor_UAV_Localization_via_Multiobjective_Optimized_Network_Using_Channel_State_Information.pdf) | 室内 CSI 无设备 UAV 定位相关工作，不作为本文 PRS/TDOA 公式来源。 |
| L21 | Oliehoek 与 Amato，[A Concise Introduction to Decentralized POMDPs](https://doi.org/10.1007/978-3-319-28929-8)，第二章 | Dec-POMDP 的状态、动作、转移、观测与共同奖励框架。 |
| L22 | Jing 等，[ISAC from the Sky: UAV Trajectory Design for Joint Communication and Target Localization](https://discovery.ucl.ac.uk/10192369/1/ISAC_from_the_Sky_UAV_Trajectory_Design_for_Joint_Communication_and_Target_Localization.pdf)，联合性能加权目标 | 通信与定位指标归一化后加权权衡的建模依据，不移植其目标定位、带宽优化或能量约束。 |
| L23 | Levie 等，[RadioUNet: Fast Radio Map Estimation with Convolutional Neural Networks](https://arxiv.org/html/1911.09002)，第 4.4–4.5、6.1 节 | 借鉴无线地图估计值与参考仿真值的误差比较，以及基于门限的覆盖图评价。 |
| L24 | Zhang 与 Zhang，[Radio Map-Based 3D Path Planning for Cellular-Connected UAV](https://ira.lib.polyu.edu.hk/handle/10397/107151)，第 V-A–B、VI-A、VII-A–B 节 | 支撑通定可行图建模中的通信筛选思路、三维邻接边的物理距离权重、网格中心表征及基于负载的服务地图对照。本文的定位约束和联合服务结算由第 2.3–2.5 节定义。 |
| L25 | Foerster 等，[Counterfactual Multi-Agent Policy Gradients](https://cdn.aaai.org/ojs/11794/11794-13-15322-1-2-20201228.pdf)，第 4 节，式 (4) 和式 (9)–(12) | 固定队友动作并按本机策略加权的反事实基准，以及未裁剪梯度中的零期望性质。 |
| L26 | Castellini 等，[Difference Rewards Policy Gradients](https://link.springer.com/article/10.1007/s00521-022-07960-5)，第 3、5 节 | 利用已知奖励函数评价替代动作，并说明直接累加差分奖励在部分可观测设定下的限制。 |
| L27 | Chai 等，[MURM-A*](https://doi.org/10.3390/s26030965)，第 4.1–4.3 节 | 分开定义环境表示、路径规划模型和求解器。 |
| L28 | Schulman 等，[Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347)，第 3 节 | Actor 的概率比与裁剪目标。本文使用式 (2.7h) 的逐机优势。 |
| L29 | Dijkstra，[A Note on Two Problems in Connexion with Graphs](https://doi.org/10.1007/BF01386390)，Problem 2 | 支撑正边权图上的最短路径计算。本文按固定目标在对称邻接图上反向搜索，构建式 (2.6h) 的航程查询表。 |
| L30 | Damani 等，[PRIMAL₂: Pathfinding Via Reinforcement and Imitation Multi-Agent Learning – Lifelong](https://arxiv.org/pdf/2010.08184#page=3)，第 IV-A 节及图 3 | 借鉴将局部可行格点至本机目标的单机最短路径长度纳入策略观测。本文使用三维候选动作终点的物理航程和期限余量构造导航先验。 |
| L31 | Li 等，[Anytime Multi-Agent Path Finding via Large Neighborhood Search](https://www.ijcai.org/proceedings/2021/568)，第 4 节 | 支撑先生成可行联合航迹，再通过局部重规划反复改善解的组织方式。本文的子问题以固定队友航迹下的动态通定团队代价为边权。 |
| L32 | [3GPP TR 36.942 V18.0.0](https://www.etsi.org/deliver/etsi_tr/136900_136999/136942/18.00.00_60/tr_136942v180000p.pdf#page=102)，附录 A.4、表 A.5 | 式 (2.3e) 的单流下行频谱效率参考曲线。 |

### 3.2 与相关方法的区别

按服务对象、地图内容和求解机制对比相关方法。审稿意见指向的文献 [8]、[10]、[11] 对应 L8、L9、L10。

| 文献 | 主要设计 | 本文的理论区别 |
|---|---|---|
| L8：GeoAgg-HSAC | 地理状态聚合，联合优化轨迹与无线资源。 | 固定无线协议，规划作为通信定位服务接收者的多 UAV 轨迹，使用两维候选通定服务特征及多机安全协调。 |
| L9：UAV-Aided RF Mapping | 无线地图及其在通信、感知与轨迹设计中的作用。 | 以体素为共同索引，区分离线地图与在线负载条件服务，使候选通定服务特征对应固定调度下的个体服务。 |
| L10：地理信息辅助中继部署 | 联合优化中继三维位置与功率。 | 处理移动 UAV 的任务到达、PRS/TDOA 服务与同步运动安全，不进行功率优化。 |
| L19：CiUAV | 利用 CSI 进行室内无设备 UAV 定位。 | 由固定地面站向 UAV 提供下行 PRS，使用条件定位误差界辅助城市轨迹规划。 |
| L27：MURM-A* | 在准静态无线电地图上按优先级进行多机搜索，并处理节点和边的冲突。 | 先用反事实 Actor 生成全队航迹，再基于其他 UAV 已规划的整段运动逐机修订。每次按新的联合位置重算通定代价。 |
| L25、L26：COMA 与差分奖励 | 分别通过 Critic 的长期估值及替代动作的即时奖励构造逐机基准。 | 用通定规划模型回算一步团队奖励，并用集中状态价值估计后续回报，形成 PPO 的逐机更新信号。 |
| L30：PRIMAL₂ | 将局部栅格到本机目标的单机最短距离作为策略输入。 | 按候选动作终点查询三维物理航程，并用带期限余量的容差调节 Actor 动作分数。 |
| L31：MAPF-LNS | 从可行联合解出发，迭代重规划一部分智能体的路线。 | 在固定队友航迹下，按动态基站负载、站间干扰和定位服务计算逐机时空边权，接受使全队通定代价下降的完整路线。 |

### 3.3 设计作用与贡献边界

| 本文设计 | 在理论架构中的作用 | 可检验的贡献 |
|---|---|---|
| 基于模型的通定服务地图 | 以同一体素查询逐站增益和 PEB，再结合当前负载构造候选通定服务特征。 | 检验体素近似、负载条件下的速率预览，以及候选特征对选路的作用。 |
| 联合转移和服务结算 | 安全筛选决定联合执行位置，执行位置决定接入、负载和服务，服务与完成周期共同构成代价。 | 在统一安全规则下检验接入耦合、绕行与通定服务之间的取舍。 |
| 反事实 MAPPO 与导航先验 | 复用联合转移和服务模型，利用分支估值构造逐机 Actor 优势和排序损失，形成起飞前推演的共享策略。 | 检验到达可行性、初始航迹质量和策略推演开销。 |
| 起飞前逐机轨迹细化 | 在团队完成期限内固定队友航迹并重算单机路线，先降低联合代价，再在安全及任务预算内降低 PEB 第 95 百分位。 | 比较完整规划方法的服务质量、航程、完成周期与起飞前求解开销。 |

### 3.4 审稿意见回应表

本表将审稿问题对应到当前模型和验证口径。逐条回复口径、证据完成状态及剩余工作的阶段安排见 [CL 审稿意见回应推进](CL审稿意见回应推进.md)。

| 意见 | 对应内容 | 适用条件或验证要求 |
|---|---|---|
| [R1.1](#r1-1) 城市链路与中途碰撞 | 2.2 保留 LoS/NLoS，2.6 检查同步运动整段最小间距。 | 信道仍为确定性标称模型，安全结论依赖所列执行假设。 |
| [R1.2](#r1-2) 目标、邻机、合作与通用性 | 2.6 将目标、邻机、负载和候选剩余航程纳入观测。2.7 在共同代价下比较单机替代动作与替代整段航迹。 | 跨场景表现按 3.5 的留出场景对照评价。 |
| [R1.3](#r1-3) 参数可复现性 | 2.1–2.8 定义模型和算法参数及单位，具体取值见《CL 仿真设计》。 | 在每组验证中记录场景、无线配置、服务映射及预算。 |
| [R1.4](#r1-4) 基线充分性 | 3.2 明确与参考方法的差异，3.5 给出通定代价适配的 MURM-A*、几何贪心及候选服务特征消融。 | 主对比按相同任务、团队代价、服务结算和安全规则评价。 |
| [R2.1](#r2-1) 地图定义与创新性 | 2.5 定义基于模型的通定服务地图、两维候选通定服务特征及职责边界，2.7.1 给出逐机反事实估值，2.7.2 按联合服务代价细化航迹。 | 候选通定服务特征消融使用同一策略框架，主对比评估完整规划方案。 |
| [R2.2](#r2-2) 资源与 TDOA 可信度 | 2.3 给出固定同功率、时分 PRS、站内 TDMA 与跨站 SINR；2.4 给出发送时刻扣除、同步方差与相关差分协方差。 | 未建模未知 NLoS 偏差、相关同步残差及完整多径；PEB 不等于实际 RMSE。 |
| [R2.3](#r2-3) Dec-POMDP 与执行信息 | 2.6 定义元组、状态充分性、确定性观测和含到达保护的转移。2.7.3 给出离线训练、起飞前集中求解和逐周期执行流程。 | 训练与推演使用局部动作策略，飞行时采用已登记的联合航迹及集中安全协调。 |
| [R2.4](#r2-4) 结论范围及能耗 | 2.7 定义时间与通定服务目标，2.8 说明计算开销和适用条件。 | 航程和时间反映飞行代价。评价能耗须另定义推进模型和指标。 |
| [R2.5](#r2-5) CiUAV | L19 与 3.2 说明室内 CSI 定位与城市 PRS 辅助规划的区别。 | 作为相关工作讨论，不借用其定位模型。 |
| [R3.1](#r3-1) NLoS、衰落与干扰 | 2.2 通信保留 NLoS，2.3 显式计入跨站同频干扰。 | 阴影、快衰落及非理想首径仍列为模型局限。 |
| [R3.2](#r3-2) 噪声与缺省参数 | 2.3–2.5 按噪声谱、线性噪声系数和带宽定义噪声，明确接入与映射参数。 | PRS 系数应与波形、功率归一化和有效测量口径对应。 |
| [R3.3](#r3-3) 无碰撞保证 | 2.6 给出连续间距筛选和整段校验。2.7.2 只接受通过校验的航迹。 | 安全与到达保证针对通过校验的路线，并依赖准确体素位置、同步运动和可靠控制。 |
| [R3.4](#r3-4) 目标与奖励不等价 | 2.7 建立累计代价与未折扣团队回报的等价关系，并定义反事实基准。 | 目标等价性针对给定的初态、转移、服务和终止规则。 |
| [R3.5](#r3-5) 可扩展性 | 2.8 给出建图、反事实训练、起飞前时空搜索、执行及控制消息的开销。 | 无人机或基站数量变化时需要核查输入维度、服务及安全约束。 |
| [R3.6](#r3-6) 文字与符号 | 全文统一公式编号、阶段索引、PEB 与误差方差的单位以及权重定义。 | 正式稿与逐条答复中的公式交叉引用按最终编号校对。 |
| 编辑要求 | 第一部分收录编辑来信和材料提交说明。 | 正式提交按编辑来信准备材料。 |

### 3.5 验证问题与判定口径

模型验证采用第 2.5 节的体素表征精度和负载条件预览误差。规划对照以同一服务结算模型评估执行轨迹。场景与参数参见 [CL 仿真设计](CL仿真设计.md)。

| 问题 | 对照 | 共同条件 |
|---|---|---|
| 候选服务特征是否有用 | 同一反事实 MAPPO 分别使用完整候选通定服务特征和两列服务特征置零的输入。 | 两组均使用纯几何可行图，动作掩码、任务、安全保护、团队奖励和训练预算一致。 |
| 地图空间表征和服务预览有多准 | 非中心坐标的直接重算检验体素表征，联合移动后的服务重算检验固定负载和当前负载预览。 | 在相同位置和无线模型下评估原始物理量误差与误判达标比例。 |
| 完整求解方法的任务表现如何 | Map-CF-MAPPO 引导的联合轨迹规划、通定代价适配的 MURM-A* 及几何贪心。 | 共享通定服务地图、运动和安全规则、资源模型及评价目标。两种生成完整联合航迹的求解器使用同一登记与到达校验接口。 |

留出场景按整张城市地图划分，测试时基于相应场景构建地图并使用冻结策略。按基站共享和换站情况查看服务差异，同时记录到达率、最小机间距、任务时间、航程、速率、PEB 和累计代价。通信和定位达标按物理门限统计，算法运行时间分别统计建图、离线训练、起飞前规划和逐周期执行。
