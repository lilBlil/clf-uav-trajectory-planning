# Communication and Localization Map-Aided Multi-UAV Trajectory Planning in Urban Environments

城市环境下通信定位地图辅助的多无人机轨迹规划

## Abstract

城市建筑遮挡使无人机沿途可用的定位基站及其几何分布随位置变化，多架无人机共享基站又使同一位置的下行速率随接入负载变化。为兼顾任务完成时间与沿途通信定位服务质量，本文提出地图辅助的反事实多智能体近端策略优化方法（Map-CF-MAPPO）。该方法以三维体素为索引，离线存储逐站链路增益和名义位置误差下界，结合当前负载预估候选航点的服务质量。训练时，固定其他无人机的动作提案，逐一替换本机动作，复用地图信息计算各分支的团队奖励，并结合集中式价值估计构造逐机反事实优势。在 6 张未参与训练的城市布局、共 24 项任务中，相较于采用相同通定代价的 MURM 基线，本文方法的平均单机航程增加 0.16%，平均下行速率提高 6.22%，平均三维位置误差下界降低 2.56%。在允许服务中断的多布局消融实验中，完整地图辅助流程将通定联合达标率从 79.65% 提高至 98.37%。

## Index Terms

Cellular-connected UAVs, multi-UAV trajectory planning, communication and localization service maps, multi-agent reinforcement learning, counterfactual credit assignment.

## I. Introduction

随着低空无线通信技术的发展，蜂窝联网无人机在城市巡检、物流配送和应急救援等领域的应用日益广泛[1]。依托地面蜂窝网络，无人机可在飞行过程中与服务基站进行数据通信，并利用多个基站发射的参考信号确定自身位置。在建筑密集的城市空域，即使无人机与服务基站之间的通信链路保持畅通，建筑物对其他基站信号的遮挡仍可能导致定位精度下降，甚至造成定位中断。因此，如何在保障飞行安全和任务效率的同时维持沿途通信与定位服务的连续性，是城市多无人机轨迹规划面临的重要问题。

针对城市建筑遮挡引起的传播差异，Esrafilian 等利用三维建筑地图规划无人机航迹，以改善地面终端的无线定位性能[2]。面向多架蜂窝联网无人机，Chai 等将建筑障碍与无线电地图融入路径规划模型，提出 MURM-A* 算法，在避免多机路径冲突的同时兼顾飞行效率与通信质量[3]。多无人机轨迹规划具有显著的时空耦合特性，单架无人机的航点选择不仅影响自身后续航路及沿途服务质量，还可能改变其他无人机的飞行与通信条件。强化学习可通过连续交互学习动作对长期收益的影响，为此类序贯优化问题提供了求解途径。Xie 等采用基于地理遮挡状态聚合的深度强化学习方法，联合优化山区通定网络中的无人机轨迹与无线资源[4]。Gao 等采用多智能体强化学习协同优化无人机轨迹与波束赋形[5]。

**然而，如何在预判候选航点通信与定位质量的同时，评估单机选路对全队服务性能的影响，仍有待深入研究。** 例如，一架无人机转入信号更强的小区，可能占用原有用户的传输时隙，并改变邻区干扰。仅凭全队共同回报，难以区分此次换站与其他无人机同时移动所产生的影响。一方面，无线电地图能够表征传播条件的空间分布，为评估尚未到达的候选位置提供依据。Zhang 和 Zhang 将逐站三维信道增益地图与基站负载因子结合，构建用于通信质量约束下路径规划的信干噪比地图[6]。另一方面，在多智能体协作中，反事实信用分配通过固定队友动作、比较本机不同动作对应的团队收益，估计个体决策的贡献[7]。这两类研究启发我们将地图查询用于反事实评估。针对本机每个替代航点，复用该位置的链路增益和定位信息，按假设的联合位置重新计算基站关联、时隙份额与站间干扰，即可比较不同选路对本机及队友服务质量的影响。

本文提出面向城市多无人机协同轨迹规划的 Map-CF-MAPPO 方法。首先，构建三维体素化通定服务地图，将离线计算的逐站链路增益和定位误差下界与动态接入负载结合，生成候选动作的通定服务特征。随后，将兼顾任务完成时间与沿途服务质量的轨迹规划问题建模为分散式部分可观测马尔可夫决策过程，利用地图支持的反事实评估构造逐机优势，训练共享策略。仿真结果表明，与 MURM-A* 方法相比，所提方法在不同城市布局下以相近的平均航程实现了更高的平均下行速率和更低的平均三维定位误差下界。消融实验进一步验证了地图辅助方法在保障通信与定位服务连续性方面的有效性。

## II. System Model and Problem Formulation

### A. Urban Environment and UAV Mobility Model

**写作安排**　英文正文约 260–340 词，按四个自然段展开，保留三组编号公式和一幅双子图。下列段落提示仅用于写作，排版时不设下一级标题。

**第一段　城市场景与任务（60–80 词）**

从图 1(a) 引入蜂窝联网无人机巡检任务[1]。城市建筑布局采用覆盖率、建筑密度和高度分布尺度三个统计参数[8]。已知三维建筑物集合 $\mathcal B$ 和固定地面基站集合 $\mathcal M=\{1,\ldots,M\}$，基站 $m$ 位于 $\mathbf b_m$。各基站为无人机集合 $\mathcal U=\{1,\ldots,U\}$ 提供下行通信与定位服务。无人机 $n$ 从指定起点 $\mathbf q_n^{\mathrm{start}}$ 飞往目标位置 $\mathbf q_n^{\mathrm{goal}}$，其在周期 $t$ 开始时的位置记为 $\mathbf q_n(t)$。建筑物既限制可飞航路，也会遮挡基站与无人机之间的无线链路。

> **【Fig. 1 占位】System model and operational timeline of the multi-UAV network.**
>
> **(a) Urban environment and voxel representation.** 上方约占 75%。画出高低不同的建筑、固定基站、多机起终点及交叉航迹。局部放大体素网格，标出边长 $\Delta r$、体素中心和相邻移动方向。用不同线型区分 LoS 与 NLoS 链路。
>
> **(b) Operational timeline.** 下方约占 25%。沿时间轴依次画出 Control、Movement、Localization、Communication。定位阶段标出各站依次广播 PRS 的窗口，通信阶段按基站分行，显示站内等时 TDMA 与跨站同频复用。各阶段时长符号与第四段一致。

**第二段　空域体素化与可行空间（50–70 词）**

参照三维无线地图的空间离散方法[6]，将任务空域划分为边长 $\Delta r$ 的立方体体素。记全部体素的集合为 $\mathcal V$，体素 $v$ 的几何中心为 $\mathbf c_v$。根据飞行高度限制、建筑物边界、机体包络和安全裕量确定机体中心的连续可飞空间 $\mathcal F$，据此定义几何可行体素集合

$$
\mathcal V_{\mathrm{feas}}
=\left\{v\in\mathcal V\mid\mathbf c_v\in\mathcal F\right\}.
\tag{1}
$$

周期边界处的位置满足 $\mathbf q_n(t)\in\{\mathbf c_v:v\in\mathcal V_{\mathrm{feas}}\}$。体素中心为后续地图查询和轨迹规划提供统一的空间索引。II-B 定义各位置的服务属性，II-C 再说明持续服务任务如何进一步筛选可行节点。

**第三段　运动学与连续安全约束（80–100 词）**

各机在时长为 $\tau_{\mathrm{mov}}$ 的移动阶段同步做匀速直线运动。动作包括悬停和 26 个邻接方向，实际位移受最大速度 $v_{\max}$ 限制。

$$
\begin{aligned}
\mathbf q_n(t+1)&=\mathbf q_n(t)+\Delta\mathbf q_n(t),\\
\Delta\mathbf q_n(t)&\in\Delta r\{-1,0,1\}^{3},\\
\|\Delta\mathbf q_n(t)\|_2&\le v_{\max}\tau_{\mathrm{mov}}.
\end{aligned}
\tag{2}
$$

令 $\xi\in[0,1]$ 表示同步移动阶段的归一化时间，以行内公式定义连续位置 $\mathbf p_n(t,\xi)=\mathbf q_n(t)+\xi\Delta\mathbf q_n(t)$。飞行段全程满足

$$
\begin{aligned}
&\mathbf p_n(t,\xi)\in\mathcal F,
&&\forall n,\ \forall\xi\in[0,1],\\
&\min_{\xi\in[0,1]}
\|\mathbf p_n(t,\xi)-\mathbf p_j(t,\xi)\|_2
\ge d_{\min},
&&\forall n\ne j .
\end{aligned}
\tag{3}
$$

$d_{\min}$ 为最小安全间距。两机在同一 $\xi$ 下比较位置，可检出相向交换体素或飞行段中途交会时的碰撞风险。与文献[3]的节点和边冲突检查相联系，本文进一步按式（3）校验同步运动段的最小间距。已到达的无人机以零位移参与检查。具体的动作筛选、冲突消解和到达保护放在第 III 节。

**第四段　运行时序与服务机制（70–90 词）**

结合图 1(b) 说明一个决策周期。周期时长以行内公式给出，$\Delta t=\tau_{\mathrm{ctrl}}+\tau_{\mathrm{mov}}+\tau_{\mathrm{loc}}+\tau_{\mathrm{com}}$。

1. **Control**　通过独立、可靠的控制信道交换状态和动作信息，完成决策与安全协调。
2. **Movement**　各机同步移动至 $\mathbf q_n(t+1)$，随后保持悬停。
3. **Localization**　各基站依次广播定位参考信号（PRS），多架无人机可接收同一次广播。
4. **Communication**　各服务站按等时 TDMA 向关联无人机发送下行数据，活跃基站之间同频复用。

正文将四个阶段串成一个自然段。定位与通信分时共享频谱，各阶段时长及无线协议预先固定。周期开始时仍在途的无人机在移动终点获得服务，到达当步计入统计，此后退出业务并悬停。规划器掌握准确体素位置，定位误差下界用于评价沿途定位服务。

段末引出 II-B，说明固定定位配置下的定位条件取决于位置及基站可见性，而通信速率还随多机接入、站内负载和站间干扰变化。

**篇幅与图表安排**　城市布局统计参数 $\alpha,\beta,\gamma$、具体场景尺寸及无线参数集中放在第 IV 节。II-A 的符号随正文首次出现时定义，图 1 同时承担场景和时序说明。

### B. Communication and Localization Service Map

**写作安排**　英文正文约 410–520 词，分五个自然段。链路增益用行内公式，TDOA 几何、协方差与 PEB 合并为一组，共保留七组编号公式。

**第一段　通定服务地图定义**

沿用逐站增益地图的表示思路[6]，以 II-A 的可行体素为索引，将逐站标称功率增益 $\mathbf G(v)=[G_1(v),\ldots,G_M(v)]^\top$ 和三维位置误差下界（PEB）$L(v)$ 组织为

$$
\mathcal M_{\mathrm{CL}}=
\{(v,\mathbf G(v),L(v))\mid v\in\mathcal V_{\mathrm{feas}}\}.
\tag{4}
$$

建筑、站址和无线配置固定时，遮挡状态、链路增益与名义 PEB 可离线计算并复用。规划模型结合各机位置与活跃状态，逐周期更新关联、负载、干扰和个体速率。

**第二段　建筑遮挡与链路增益**

按基站 $\mathbf b_m$ 至体素中心 $\mathbf c_v$ 的线段是否与建筑相交判定 LoS/NLoS，采用 3GPP TR 36.777 表 B-2 的 UMi-AV 条件路径损耗[9]。线性功率增益为 $G_m(v)=10^{[G_m^{\mathrm{tx}}(v)+G^{\mathrm{rx}}-\mathrm{PL}_m(v)]/10}$，其中收发天线增益以 dBi 计，路径损耗以 dB 计。标称模型忽略阴影与快衰落。通信保留两类链路的功率，定位选用达到接收门限且首径可分辨的视距站。

**第三段　多机共享下的通信服务**

令 $\mathcal U_t$ 为周期开始时的活跃无人机集合，$v_n(t+1)$ 为移动终点体素。基站以固定功率 $P_{\mathrm{BS}}$ 发射。定义可接入集合 $\mathcal A(v)=\{j\in\mathcal M:P_{\mathrm{BS}}G_j(v)\ge P_{\mathrm{acc}}\}$，其中 $P_{\mathrm{acc}}$ 为接收功率门限。各机接入最强可用站，并统计站内活跃用户数：

$$
\begin{aligned}
m_n(t)&=\arg\max_{j\in\mathcal A(v_n(t+1))}
P_{\mathrm{BS}}G_j(v_n(t+1)),\\
N_m(t)&=\sum_{n\in\mathcal U_t}\mathbf1\{m_n(t)=m\}.
\end{aligned}
\tag{5}
$$

无可用站时记 $m_n(t)=\varnothing$、$R_n(t)=0$。否则简记 $v=v_n(t+1)$、$m=m_n(t)$。站内等时 TDMA，非空站同频复用，空站在数据阶段静默。下行 SINR 与周期平均速率为

$$
\begin{aligned}
\Gamma_n(t)&=\frac{P_{\mathrm{BS}}G_m(v)}
{N_0F_dB_d+\sum_{j\ne m}\mathbf1\{N_j(t)>0\}P_{\mathrm{BS}}G_j(v)},\\
R_n(t)&=\frac{\tau_{\mathrm{com}}}{\Delta t}
\frac{B_d}{N_m(t)}\eta_d(\Gamma_n(t)).
\end{aligned}
\tag{6}
$$

$N_0$ 为噪声功率谱密度，$F_d$ 为线性噪声系数，$B_d$ 为数据带宽。频谱效率 $\eta_d$ 采用 3GPP TR 36.942 附录 A.4 的参考曲线[10]，低于解码门限取零，中间段取 $\min\{\alpha_d\log_2(1+\Gamma),\eta_{\max}\}$，饱和后取 $\eta_{\max}$。即使本机悬停，队友换站也可能改变其传输份额和干扰。

**第四段　PRS/TDOA 定位服务**

各站以相同固定功率依次广播 PRS。多机共享同一次广播。依据 PRS 时延估计下界[11]构造测距噪声项，再将本文假设的独立单站同步残差换算为距离方差并相加。

$$
\rho_m^{\mathrm p}(v)=\frac{P_{\mathrm{BS}}G_m(v)}{N_0F_{\mathrm p}B_{\mathrm p}},
\qquad
\sigma_m^2(v)=\frac{\kappa_{\mathrm{PRS}}}{\rho_m^{\mathrm p}(v)}+c^2s_m^2.
\tag{7}
$$

$\rho_m^{\mathrm p}$ 为 PRS 接收信噪比，$F_{\mathrm p},B_{\mathrm p}$ 分别为定位接收机线性噪声系数与噪声带宽。$\kappa_{\mathrm{PRS}}$ 由固定波形、功率归一化及测量配置决定，$c$ 为光速，$s_m$ 为单站同步残差标准差。

先从各站接收时刻中扣除已知名义发送时刻，再以有效站中的第 1 站为参考构造到达时间差（TDOA）。令 $\mathbf u_m=(\mathbf c_v-\mathbf b_m)/\|\mathbf c_v-\mathbf b_m\|_2$。省略位置参数后，参照公共参考站差分测量模型[11]，得到三维距离差雅可比矩阵、误差协方差与 PEB

$$
\begin{aligned}
[\mathbf D]_{k,:}&=(\mathbf u_1-\mathbf u_{k+1})^\top,\\
[\mathbf R]_{ij}&=\sigma_1^2+\delta_{ij}\sigma_{i+1}^2,\\
L(v)&=\sqrt{\operatorname{tr}\!\left[(\mathbf D^\top\mathbf R^{-1}\mathbf D)^{-1}\right]}.
\end{aligned}
\tag{8}
$$

$\delta_{ij}$ 为克罗内克符号，公共参考站误差 $\sigma_1^2$ 使不同差分测量相关。有效站不足四个或信息矩阵不满秩时令 $L(v)=+\infty$。固定 PRS 配置下可直接查表得到 $L_n(t)=L(v_n(t+1))$，单位为米。

**第五段　候选服务预览与归一化**

决策前保持队友关联不变，撤销本机当前关联 $m_n^0(t)$，计入候选体素 $v$ 对应的预期关联 $\widehat m_n(v)$。基站当前负载 $N_m^0(t)$ 因此更新为

$$
\widehat N_m^{n,v}(t)=N_m^0(t)
-\mathbf1\{m_n^0(t)=m\}+\mathbf1\{\widehat m_n(v)=m\}.
\tag{9}
$$

将候选负载代入式（6），重算站内份额和活跃干扰站，得到 $\widehat R_n(v,t)$。对速率和 PEB 的倒数采用零点校正的 Sigmoid 映射，令 $S(x)=(1+e^{-x})^{-1}$，则

$$
\begin{aligned}
\Phi(x;\tau,\alpha)&=\frac{S(\alpha(x-\tau))-S(-\alpha\tau)}{1-S(-\alpha\tau)},\\
\widehat{\mathbf F}_n(v,t)&=
\begin{bmatrix}
\Phi(\widehat R_n(v,t);R_{\mathrm{req}},\alpha_C)\\
\Phi(1/L(v);1/L_{\mathrm{req}},\alpha_L)
\end{bmatrix}.
\end{aligned}
\tag{10}
$$

按当前零偏移配置，最低速率 $R_{\mathrm{req}}$ 和最大允许 PEB 的倒数 $1/L_{\mathrm{req}}$ 为映射过渡点，$\alpha_C,\alpha_L$ 控制斜率。两项评分越高表示服务越好，缺失服务对应零分。候选预览用于动作选择。联合动作通过安全检查后，按实际终点重算 $R_n(t)$ 和 $L_n(t)$，再用相同映射生成 II-C 的服务得分。第 III 节的反事实分支复用这一联合结算规则。

> **【Fig. 2 占位，可选】Construction and utilization of the communication and localization service map.**
>
> 上半部展示离线建图，在同一高度切片并列绘制指定基站增益和名义 PEB 热力图。下半部展示在线查询，当前负载与候选关联接入通信分支，定位分支直接查表。两路经归一化形成候选特征，联合移动后按新位置更新负载。

### C. Multi-UAV Planning Problem

**写作安排**　三个自然段，两组编号公式。直接给出优化问题，随后解释目标与约束，末段用两句话引出第 III 节。

**第一段　联合轨迹优化问题**

给定城市地图、基站部署和无线协议，联合规划各机轨迹 $\mathcal Q=\{\mathbf q_n(t)\}_{n,t}$ 及其首次到达周期 $\mathcal T=\{T_n\}_{n=1}^{U}$，最小化全队的平均累计代价：

$$
\begin{aligned}
\mathbf{P1}:\quad
\min_{\mathcal Q,\mathcal T}\quad
&J=\frac1U\sum_{n=1}^{U}\sum_{t=0}^{T_n-1}
\left[1+\lambda(1-s_n(t))\right]\\
\mathrm{s.t.}\quad
&\mathrm{C1}:\ \mathbf q_n(0)=\mathbf q_n^{\mathrm{start}},\\
&\mathrm{C2}:\ T_n=\min\{t:\mathbf q_n(t)=\mathbf q_n^{\mathrm{goal}}\},\\
&\mathrm{C3}:\ T_n\le T_{\max},\\
&\mathrm{C4}:\ v_n(t)\in\mathcal V_{\mathrm{adm}},\\
&\mathrm{C5}:\ \text{(2) and (3)},\\
&\mathrm{C6}:\ \mathbf q_n(t)=\mathbf q_n(T_n),\quad t\ge T_n .
\end{aligned}
\tag{11}
$$

**第二段　服务评分、时间代价与可行空间**

借鉴通信吞吐量与定位精度的加权权衡思路[12]，将联合移动后实际结算的速率 $R_n(t)$ 和定位误差下界 $L_n(t)$ 代入式（10）的两项映射，得到综合服务评分

$$
\begin{aligned}
s_n(t)&=w_C f_C(R_n(t))+w_L f_L(L_n(t)),\\
&w_C,w_L\ge0,\qquad w_C+w_L=1 .
\end{aligned}
\tag{12}
$$

$f_C$ 和 $f_L$ 分别表示式（10）对速率和 PEB 倒数的归一化，$w_C,w_L$ 调节两类服务的相对偏好。每个在途周期计入单位时间代价和服务欠缺代价 $\lambda(1-s_n(t))$，其中 $\lambda\ge0$ 决定改善服务可抵偿多少额外绕行时间。

C1–C3 规定起点、目标和到达期限 $T_{\max}$。C4 在允许服务中断时取 $\mathcal V_{\mathrm{adm}}=\mathcal V_{\mathrm{feas}}$；要求持续服务时，进一步筛选满足 $\underline R(v)\ge R_{\mathrm{req}}$ 且 $L(v)\le L_{\mathrm{req}}$ 的体素。其中 $\underline R(v)$ 为考虑其他无人机可能造成的同站共享和跨站干扰后得到的保守速率下界。C5–C6 约束各机运动及到达后悬停，全队完成前始终检查连续安全间距。

**第三段　求解难点与过渡**

多机避碰和基站共享使各机的选路相互影响，仅凭团队代价难以判断单机动作对全队的贡献。为此，本文提出 Map-CF-MAPPO，利用通定服务地图评估单机替代动作对团队代价的影响。

## III. Proposed Map-CF-MAPPO Framework

**写作安排**　英文正文约 350–450 词，按观测生成、动作采样、环境交互、反事实估值和参数更新展开。重点保留式（13）–（15），按 MAPPO 文献[13]简述回报估计和策略更新。

**第一段　地图与反事实信用分配的结合动机**

一架无人机切换到接收功率更强的基站，可能因占用站内时隙而降低其他用户的速率。式（10）预览本机可获得的服务，而团队奖励反映全体动作的共同结果。为判断这次换站对全队是否有利，训练时固定队友的动作提案，比较本机选择不同航点时的团队回报。各分支可直接查询候选位置的逐站增益和名义 PEB，再按新的联合位置重算资源共享与干扰，省去重复的建筑遮挡判断、路径损耗计算和定位矩阵求逆。

> **【Fig. 3 占位】Map-aided counterfactual credit assignment in MAPPO.**  
> 主线画出局部观测、共享 Actor、联合动作、安全执行与团队回报。训练分支从同一决策前状态出发，仅替换一架无人机的动作，复用地图和安全转移模型。集中 Critic 为替代分支估计后续价值，反事实基准与实际轨迹回报共同生成逐机优势。用两条箭头标明地图分别用于候选观测和替代动作评估。

**第二段　局部观测与动作采样**

将式（11）建模为 Dec-POMDP，采用 MAPPO 的集中训练、分散决策框架[13]。全局状态包括全体位置、目标、活跃标志、剩余周期和保留的安全续飞方案。共享 Actor 的本机观测为

$$
o_n(t)=\big(\mathbf q_n(t),\mathbf q_n^{\mathrm{goal}},\chi_n(t),
\mathcal C_n(t),\mathcal N_n(t),\mathbf N_t^0,H_t\big).
\tag{13}
$$

$\chi_n(t)$ 表示本机是否在途，$\mathcal N_n(t)$ 为邻机摘要，$\mathbf N_t^0$ 为决策前各站负载，$H_t$ 为剩余周期。$\mathcal C_n(t)$ 为式（2）中各动作记录可行标志、归一化剩余航程及式（10）的两项服务评分。策略屏蔽不可行动作，结合续飞余量对超出航程容差的动作降权，再采样各机提案。

**第三段　环境交互与团队奖励**

联合提案经式（3）的连续安全检查和期限内续飞检查后执行。依据实际终点更新关联、负载及活跃状态，按式（12）结算到达当步在内的服务评分。团队共同奖励为

$$
r_t=-\frac1U\sum_{n=1}^{U}\chi_n(t)
\left[1+\lambda(1-s_n(t))\right].
\tag{14}
$$

取周期开始时的活跃标志和折扣因子 $\gamma=1$，全员到达时有 $\sum_{t=0}^{\max_n T_n-1}r_t=-J$。训练缓存保留原始动作提案及采样概率，状态转移和奖励采用实际执行结果。

**第四段　基于地图的逐机反事实优势**

对每架在途无人机 $n$，依次用可行动作 $b$ 替换本机提案，保持队友提案不变。各分支重新执行联合安全检查和服务结算，得到替代奖励 $r_t^{n,b}$ 与后继状态 $x_{t+1}^{n,b}$。借鉴 COMA 的反事实基准[7]，用规划模型回算一步奖励并由集中 Critic 估计后续价值，构造

$$
\begin{aligned}
\widetilde Q_{n,t}(b)&=r_t^{n,b}+\gamma V_{\phi_{\mathrm{old}}}(x_{t+1}^{n,b}),\\
B_{n,t}&=\sum_{b\in\mathcal A_n^{\mathrm{adm}}(x_t)}
\pi_{\mathrm{old}}(b\mid o_n(t),S_t)\,\widetilde Q_{n,t}(b),\\
\widehat A_{n,t}^{\mathrm{CF}}&=\widehat G_t-B_{n,t}.
\end{aligned}
\tag{15}
$$

集中 Critic 估计后续团队价值，终态价值为零。$S_t$ 为剩余期限扣除已保留续飞方案所需周期后的余量。基准 $B_{n,t}$ 按采样时的策略对本机可行动作估值加权，$\widehat G_t$ 由实际轨迹的 GAE 得到。两者之差衡量本次决策相对于本机通常选择的团队回报优势。给定状态、观测及队友提案后，基准与本机实际抽到的动作无关，其对未裁剪策略梯度的期望贡献为零。

**第五段　策略更新与推理**

共享 Actor 使用式（15）的逐机优势进行 PPO 裁剪更新[13]，集中 Critic 拟合实际交互轨迹的团队回报目标。训练完成后，各无人机根据局部观测，使用学得的共享策略选择候选动作。反事实分支仅在训练时计算。

> **【Algorithm 1 占位】Training of Map-CF-MAPPO.**  
> 按地图查询与观测生成、动作采样与环境交互、逐机反事实评估、优势计算、Actor 与 Critic 更新的顺序组织伪代码，输出训练好的共享策略。

## IV. Simulation Results

<!-- 内部写作备注：现有主对比采用起飞前细化后的联合航迹。引用这批数据时需交代评估流程，区分完整规划结果与策略直接推理结果。 -->

**写作安排**　按以下四部分组织自然段，正文不设字母小标题。仿真设置并入第一部分开头。图表按出现顺序预留，三方法结果统一按几何贪心、MURM、Map-CF-MAPPO 排列。

**第一部分　性能对比分析**

参照文献[2], [3]的水平场景尺度，在 600 m × 600 m 城区采用密集城区统计参数[8]，按每平方千米 300 栋生成 108 栋建筑。本文设置 12 个基站、3 架无人机，飞行高度 60–120 m，体素边长 5 m。传播和频谱效率模型分别见[9], [10]。载频 2 GHz，带宽 10 MHz，基站发射功率 41 dBm。单站同步残差参考室外 DL-TDOA 评估中的 20 ns RMS 工况[14]。本文取通信与定位等权，任务联合达标门限要求同一在途服务周期内速率不低于 1 Mbit/s 且三维 PEB 不超过 50 m。

以跨城交叉任务比较三种选路方式。几何贪心按最短剩余航程选路，MURM 在原算法[3]的优先级时空搜索中引入本文通定代价，Map-CF-MAPPO 采用第 III 节训练的策略引导联合规划。三组共用起终点、连续通定可行图、运动约束和安全规则。结合航迹及高度变化，选取一个服务差异明显的路段，解释绕行带来的速率与定位变化。

> **【Fig. 4 占位】Trajectory and service performance in the urban crossing task.**  
> (a) 同视角三维航迹与高度变化；(b) 沿途下行速率；(c) 沿途三维 PEB。后两图共用时间轴并标出服务门限。[航迹图](../outputs/figure/fig1_trajectories.pdf) · [沿途曲线](../outputs/figure/fig2_along_route_service.pdf)

三组均在 133 个周期内全员到达，全程联合达标。平均速率依次为 6.09、7.48、8.08 Mbit/s，平均 PEB 为 22.27、21.42、21.09 m，平均单机航程为 693.3、864.4、877.6 m。说明几何贪心的航程最短，并比较两种地图规划方法在相近航程下的服务质量。

**第二部分　消融分析与算法对比**

**地图辅助流程消融。** 关闭连续通定筛选，使两组均能进入服务薄弱区域。在相同几何可行图上比较完整地图辅助组与候选服务特征置零组。使用两组配对训练种子，主结果覆盖 3 张布局的 5 项任务，另列交叉任务 A、B。说明组间差异覆盖候选特征、地图前视和联合航迹处理，评价完整流程的合计收益。

> **【Fig. 5 占位】Effect of service map assistance on trajectory planning.**  
> 按多布局测试集、交叉任务 A 和 B 分组，比较平均下行速率、有限样本平均三维 PEB 和联合达标率。[消融图](../outputs/figure/ablation_service_metrics.pdf) · [数据表](../outputs/data/map-ablation/performance_table.md)

多布局测试集的联合达标率从 79.65% 提高至 98.37%，不可定位比例从 18.25% 降至 0.94%。各任务中最差单机的最长连续定位未达标时长平均由 66.0 s 缩短至 6.5 s。结合不可定位比例解释有限样本平均 PEB，避免遗漏无法定位的周期。

**多智能体算法对比。** 在共同的 6 项训练任务上，比较 Map-CF-MAPPO、Map-MAPPO、Map-QMIX 和 Map-IPPO 的学习效率。MAPPO 与 IPPO 分别采用集中和局部价值估计[13]，QMIX 采用单调价值分解[15]。四组均使用种子 0 训练 640 回合，关闭连续服务筛选与导航分数偏置，服务代价权重取 3。注明本文训练配置还采用航迹示范和采样温度调度。

> **【Fig. 6 占位】Training returns of four map-aided MARL algorithms.**  
> 横轴为训练回合，纵轴为团队累计回报。每 8 回合取均值，统一采用系数 0.12 的指数移动平均展示。[训练图](../outputs/figure/marl_training_service_calibrated.pdf) · [训练配置与结果](../outputs/data/marl-learned-convergence/calibrated/README.md)

四组末 80 回合原始平均回报依次为 −89.84、−90.66、−93.11、−98.64。以最近 80 回合平均回报首次达到 −100 为描述性指标，本文配置与标准 MAPPO 分别需要 304 和 416 回合。结论限定为该次训练达到相同回报水平所需的回合数。下文另用留出布局检验完整规划方法的表现。

**第三部分　城市布局泛化性分析**

固定主对比中种子 0 第 15 次更新的策略参数，在 6 张未参与训练的城市布局上分别设置 4 项三机任务。每张布局按其建筑和站址重新构建服务地图，保持机数、站数、服务门限及评估规则一致。先在任务内统计在途样本，再对同一布局内的任务及各布局等权平均。

> **【Table I 占位】Planning performance across six unseen urban layouts.**  
> 三行对应三种规划方法。列出平均速率（6.56、8.05、8.55 Mbit/s）、平均三维 PEB（21.60、19.88、19.37 m）、团队代价（102.13、96.20、94.65）、平均单机航程（484.87、611.12、612.11 m）及最小连续间距（10.61、10.25、10.25 m）。表注说明三组均完成 24/24 项任务且联合达标率均为 100%。[六布局归档](../outputs/data/generalization/6x4/summary.json)

相较 MURM，本文方法的平均单机航程增加 0.16%，平均速率提高 6.22%，平均 PEB 降低 2.56%，团队代价降低 1.62%。逐任务比较中，24 项速率更高，23 项平均 PEB 更低。结合逐布局结果讨论收益随城市布局的变化，训练种子固定。

<!-- 表 I 的平均 PEB 取各方法目录下代表任务及其余 23 项任务的 task_metrics.json 中的 mean_finite_peb_m。旧汇总表列的是任务 P95 均值。 -->

**第四部分　参数敏感性与可扩展性分析**

> **【Fig. 7 占位】Sensitivity and scalability of multi-UAV trajectory planning.**  
> (a) 通信权重与速率、平均 PEB；(b) 同步残差与定位达标率；(c) 无人机数量与起飞前规划时间；(d) 基站数量与联合达标率。各子图注明测试范围。

- **通定权重。** 围绕式（12）的通定权衡[12]，在 3 张布局、6 项任务上分别训练五档权重。通信权重从 0 增至 1 时，平均速率从 5.23 增至 8.53 Mbit/s，平均 PEB 从 16.53 增至 21.63 m。两端点只改变目标权重。[权重结果](../outputs/data/service-weights/weight_comparison.md)
- **同步残差。** 在 20 ns 参考工况[14]基础上，增加 50、100 ns 两档扰动，固定六布局的原航迹复算定位服务。50 ns 时三组定位达标率依次为 56.10%、64.38%、67.23%，100 ns 时均接近零。[同步结果](../outputs/data/sync-residual/sync_residual_comparison.md)
- **无人机数量。** 固定 12 站，复用三机策略，在两张布局的四项配对任务上测试 2、3、4 架无人机。本文方法的平均起飞前规划时间由 0.91 增至 3.42 s，各档最小连续间距均不低于 10.25 m。[机队结果](../outputs/data/fleet-scale/fleet_comparison.md)
- **基站数量。** 采用探索性筛选的布局 4、任务 3，固定三机，按 9、12、16 站分别训练。本文方法联合达标率依次为 44.75%、85.76%、89.83%。作为单任务部署案例解释站点密度的影响。[基站结果](../outputs/data/station-layout4-task3/comparison.md)

## V. Conclusion

<!-- 结论中的方法依据见 II-B、III，数值与适用条件分别对应 IV 的表 I、图 5 和图 7(b)。 -->

本文提出了通定服务地图辅助的多无人机协同轨迹规划方法 Map-CF-MAPPO。该方法将体素地图中的逐站链路增益和定位误差下界与动态基站负载相结合，通过反事实评估量化单机动作对全队服务质量的影响。在 6 张未参与训练的城市布局、共 24 项任务中，与 MURM 相比，本文方法的平均单机航程增加 0.16%，平均下行速率提高 6.22%，平均三维定位误差下界降低 2.56%。在允许服务中断的多布局消融实验中，完整地图辅助流程将通信与定位联合达标率从 79.65% 提高至 98.37%。同步残差增大时，三种规划方法的定位达标率均明显下降，表明站间同步精度仍是保障沿途定位服务连续性的关键条件。

## References

[1] Y. Zeng, J. Lyu, and R. Zhang, “[Cellular-Connected UAV: Potential, Challenges, and Promising Technologies](https://doi.org/10.1109/MWC.2018.1800023),” *IEEE Wireless Communications*, 2019.

[2] O. Esrafilian et al., “[Three-Dimensional-Map-Based Trajectory Design in UAV-Aided Wireless Localization Systems](https://doi.org/10.1109/JIOT.2020.3021611),” *IEEE Internet of Things Journal*, 2021.

[3] Y. Chai et al., “[MURM-A*: An Improved A* Within Comprehensive Path-Planning Scheme for Cellular-Connected Multi-UAVs Based on Radio Map and Complex Network](https://doi.org/10.3390/s26030965),” *Sensors*, 2026.

[4] Y. Xie et al., “[GeoAgg-HSAC: An RL-Based Framework for Trajectory and Resource Optimization in Mountainous UAV Integrated Localization and Communication Networks](https://ieeexplore.ieee.org/abstract/document/11223680),” *IEEE Transactions on Wireless Communications*, 2026.

[5] Q. Gao et al., “[MARL-Based UAV Trajectory and Beamforming Optimization for ISAC System](https://doi.org/10.1109/JIOT.2024.3453195),” *IEEE Internet of Things Journal*, 2024.

[6] S. Zhang and R. Zhang, “[Radio Map-Based 3D Path Planning for Cellular-Connected UAV](https://doi.org/10.1109/TWC.2020.3037916),” *IEEE Transactions on Wireless Communications*, 2021.

[7] J. Foerster et al., “[Counterfactual Multi-Agent Policy Gradients](https://ojs.aaai.org/index.php/AAAI/article/view/11794),” *AAAI*, 2018.

[8] A. Al-Hourani, S. Kandeepan, and A. Jamalipour, “[Modeling Air-to-Ground Path Loss for Low Altitude Platforms in Urban Environments](https://doi.org/10.1109/GLOCOM.2014.7037248),” *IEEE GLOBECOM*, 2014, pp. 2898–2904, Table I.

[9] 3GPP, “[Study on Enhanced LTE Support for Aerial Vehicles](https://www.3gpp.org/ftp/Specs/archive/36_series/36.777/36777-f00.zip),” TR 36.777, V15.0.0, 2017, Table B-2.

[10] 3GPP, “[E-UTRA Radio Frequency (RF) System Scenarios](https://www.etsi.org/deliver/etsi_tr/136900_136999/136942/18.00.00_60/tr_136942v180000p.pdf#page=102),” TR 36.942, V18.0.0, 2024, Annex A.4, Table A.5.

[11] J. A. del Peral-Rosado et al., “[Achievable Localization Accuracy of the Positioning Reference Signal of 3GPP LTE](https://spcomnav.uab.cat/docs/conferences/DelPeral_ICL-GNSS_2012.pdf),” *ICL-GNSS*, 2012, pp. 1–6.

[12] X. Jing et al., “[ISAC From the Sky: UAV Trajectory Design for Joint Communication and Target Localization](https://doi.org/10.1109/TWC.2024.3396571),” *IEEE Transactions on Wireless Communications*, vol. 23, no. 10, pp. 12857–12872, 2024.

[13] C. Yu et al., “[The Surprising Effectiveness of PPO in Cooperative Multi-Agent Games](https://proceedings.neurips.cc/paper/2022/hash/9c1535a02f0ce079433344e14d910597-Abstract-Datasets_and_Benchmarks.html),” *NeurIPS*, vol. 35, pp. 24611–24624, 2022.

[14] 5G Americas, “[Cellular Communications in a 5G Era: Appendix](https://www.5gamericas.org/wp-content/uploads/2022/01/Cellular-Communications-in-a-5G-Era-APPENDIX-InDesign.pdf#page=50),” Jan. 2022, Sec. 12.4, Fig. 46.

[15] T. Rashid et al., “[QMIX: Monotonic Value Function Factorisation for Deep Multi-Agent Reinforcement Learning](https://proceedings.mlr.press/v80/rashid18a.html),” *ICML*, vol. 80, pp. 4295–4304, 2018.
