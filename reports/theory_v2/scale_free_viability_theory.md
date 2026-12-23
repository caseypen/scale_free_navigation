# 跨尺度安全导航的统一物理表征与可证明控制理论（v2 深度版）

> **本次复核 · 2026-12-22**　[交互图表](scale_free_principle_brief_zh.html#sec5) · [审计与反例](p0_review/execution_audit/README.md)
>
> P0-3 纯 S1 的 27,648 局检验表征。弱制动、长滞后留出格中，PPO 终点 C 的严格到达率为 94.18%，较 A 和匹配时钟的 B′ 分别高 23.26 和 11.28 个百分点。C 相对 B′ 的增益集中于蛇形路线，制动与滞后的双重差分区间含零。结论以可见端点位置和速度已知为条件。
>
> 另用旧权重复测方案 A，864 局中 745 局严格到达，按原输入 670 局同时全程认证。B4 的 Observation age（观测采集到使用之间的时间差）与跟踪器实际取值不一致，候选近似去重有反例。下文定理 3.4 的单轨迹条件、候选选择规则与实际下发结果需分别理解。
> 本稿围绕四个问题展开。
> 1. **为什么跨尺度是真难题？** —— 跨越 6 mm 液相磁控 $\leftrightarrow$ 0.32 m LIMO $\leftrightarrow$ 0.61 m SCOUT MINI 等平台（长度 ~100×–500×、质量 ~$10^5\text{–}10^7\times$）时，系统**根本不量纲相似**（$\Pi_1 \neq \Pi_2$），且面临控制离散 Courant 数 $\Pi_{\Delta t}$、纯输入延迟 $\Pi_d$、时变滑移/粘滞衰减 $\Pi_\eta(t)$、非凸异形与非稳态动态障碍。  
> 2. **为什么不旧、且超越 Girard (2024/2025)？** —— 白金汉 $\Pi$ 只是**第一级约简**（仅消去物理单位，要求 $\Pi_1 = \Pi_2$）；本文核心是**第二级约简**——借力非凸多边形多边 CBF 与有限时域备份核构造的**动作空间可行性拉回表征（DCSVF）**，将非相似动力学与非凸形体的有限时域安全边界统一映射至固定零水平集。  
> 3. **理论主张与实证边界如何清晰划界？** —— 严格区分**可证的数学定理**（商空间等价与两区制解析制动距离、原始空间边界奇异性、静态 Tier-1 / 通用 Tier-2 连续时间单轨迹安全证书、单步常值可行集缺口、物理×代价双群不变 ESS-MPPI、有限时域动态闭合相界）与**待实证检验的科学假说**（同源等预算下未见 $\Pi$ 组合的学习泛化优势、局部观测下投影备份的收益边界、封顶共形缓冲与在线估计的经验覆盖率）。  
> 4. **动/静分离与离散分辨率边界如何严谨处理？** —— 显式区分静态窄缝与动态 2D 共形膨胀管，并将静态快速网格证书（Tier-1）与通用单轨迹连续时间核验（Tier-2，覆盖动态障碍、时变膨胀、投影备份与稠密点云不一致场景）严格分流，并显式核查尾段余量、采样间隔与误差界。

---

## §0. 相关文献定位与原创边界（Prior Art Map）

| 文献脉络 | 代表工作 | 已有边界 | 本理论的实质突破 |
| :--- | :--- | :--- | :--- |
| **白金汉 $\Pi$ 策略迁移** | Girard (*Mathematics* MDPI, 2024); Páscoa, Lalonde & Girard (*arXiv*, 2025) | 仅做**第一级约简**（输入输出单位缩放），严格结论仅限量纲相似（$\Pi_1=\Pi_2$）的无障碍倒立摆 / HalfCheetah | 攻克**非相似物理区制（$\Pi_1 \neq \Pi_2$）**、复杂非凸避障、离散采样/延迟破缺、在线时变响应辨识与动态共形安全 |
| **跨本体导航基座模型** | GNM (ICRA 2023); ViNT (CoRL 2023); NoMaD (ICRA 2024 Best Paper) | 纯数据驱动视觉航点归纳，无显式动力学/非凸形体建模、无安全证书，无法跨 500× 尺度与物理区制 | 以物理算子完成动作空间规范化拉回，实现组合 OOD 泛化 + 可证明连续时间安全 |
| **动作空间 / Backup-CBF / Sampled-Data CBF** | DWA (Fox 1997); VO/ORCA; Backup-CBF (Gurriet 2018–2020; Chen et al., TAC 2021); Sampled-Data CBF (Breeden et al., 2021–2023) | 仅作为单尺度特定系统的事后在线 QP 安全滤波器，未用于跨尺度通用学习表征，无动作网格闭式连续证书 | 首次将非凸多边 CBF + 共形备份核升格为**跨尺度通用学习表征算子**，并给出闭式 Lipschitz 网格安全证书（消灭魔数） |
| **共形安全规划** | Lindemann et al. (RA-L 2023); Dixit et al. (L4DC 2023) | 物理米/秒单尺度预测器校准，未与在线时变动力学辨识及跨尺度无量纲表征统一 | 提出**无量纲场景级 2D 共形可行性场**，与单调系统序在线参数置信盒统一进端到端概率安全界 |
| **MPPI 变体与物理引导学习** | Williams et al. (T-RO 2018); EXACT-MPPI; ESS/同伦 MPPI; SuperMimic (2026) | 单项改进缺乏物理×代价双群不变性；未将可微/物理结构化可行性场与连续折扣 DR-RL 及 Belief-MPPI 闭环统一 | 证出物理×代价**双群严格不变同伦 Belief-MPPI**，并以 DCSVF 作为连续折扣 DR-RL / 可微物理策略的通用界面 |

---

## §1. 符号总表、物理建模与第一级约简（尺度变换群）

### 1.0 核心符号总表（所有符号均在首次出现于公式前定义）

#### (A) 物理状态、几何与环境量
| 符号 | 含义与单位 |
| :--- | :--- |
| $t,\ \Delta t$ | 物理时间（$\text{s}$）与数字控制器离散采样/零阶保持（ZOH）周期（$\text{s}$），$\Delta t > 0$ |
| $d \in \mathbb{Z}_{\ge 0}$ | 离散整数输入延迟步数（纯通信/执行死区时间 $d\Delta t$ 秒；非整数小数部分由滞后 $\tau$ 或上取整吸收） |
| $p = (x, y)^\top \in \mathbb{R}^2,\ \theta \in \mathbb{R}$ | 世界坐标系物理质心位置（$\text{m}$）与航向角（$\text{rad}$），位姿 $q = (x, y, \theta) \in SE(2)$ |
| $\xi = (v, \omega)^\top \in \mathbb{R}^2$ | 机器人**实际当前**物理线速度（$\text{m/s}$）与角速度（$\text{rad/s}$） |
| $\mathcal{F} \subset \mathbb{R}^2,\ L > 0$ | 体坐标系精确物理轮廓（任意有限多边形并集，含 $V$ 个顶点，允许非凸）及特征尺度 $L$（$\text{m}$）；常规长大于宽机器人取车身长 $L_x$，任意极端异形车可取最大跨度 $\max(L_x, L_y)$ 或轮廓直径 $\operatorname{diam}(\mathcal{F})$，所有定理对任意 $L > 0$ 严格等价 |
| $\mathcal{O}_i(t) \subset \mathbb{R}^2,\ v_{\text{obs}, i}(t)$ | 第 $i$ 个障碍物在物理时刻 $t$ 占据的平面区域（$\text{m}$）与世界坐标系速度（$\text{m/s}$），静态合集记为 $\mathcal{O}_{\text{stat}}$，动态合集记为 $\mathcal{O}_{\text{dyn}}(t)$，总合集 $\mathcal{O}(t) = \mathcal{O}_{\text{stat}} \cup \mathcal{O}_{\text{dyn}}(t)$ |
| $c_{\text{safe}} \ge 0$ | 物理基础安全预留净空（$\text{m}$） |

#### (B) 标称物理极限、归一化控制指令与时变 Sim-to-Real 项
| 符号 | 含义与单位 |
| :--- | :--- |
| $v_{\max} > 0,\ \omega_{\max} > 0$ | 固定的标称最大物理线速度（$\text{m/s}$）与角速度（$\text{rad/s}$），作为无量纲化参考尺子 |
| $a_{\text{acc}}, a_{\text{brk}}, \alpha_{\max} > 0$ | 物理最大线加速度、线减速度（$\text{m/s}^2$）与角加速度极限（$\text{rad/s}^2$），允许随时间 $t$ 变化 |
| $\tau_v, \tau_\omega > 0$ | 线/角速度通道的一阶执行器时间常数（$\text{s}$）：未饱和时阶跃响应追至目标值 $63.2\%$（$1 - e^{-1}$）所需时间 |
| $R_{\min} > 0$ | 阿克曼构型车辆的物理最小转弯半径（$\text{m}$） |
| $u(t) = (u_v(t), u_\omega(t))^\top$ | **控制器输出的归一化速度指令比例函数**（无量纲）：$u_v \in [v_{\min}^*, 1]$ 为线速度油门比例（$+1$ 满速前进、$0$ 刹停、$-1$ 满速倒车），$u_\omega \in [-1, 1]$ 为转向比例；$v_{\min}^* \in [-1, 0]$ 为倒车下限（单向磁控车取 $v_{\min}^*=0$）。ZOH 控制中每个周期内为常值 $u_k$；对 $s \in [-d\Delta t, 0)$ 给定初始管道历史指令 $u_{\text{hist}}(s)$ |
| $\mathcal{U}_{\text{kin}} \subseteq [v_{\min}^*, 1]\times[-1, 1]$ | 归一化运动学允许动作集（兼容双向差速/履带、轮速耦合菱形、单向磁控与阿克曼曲率锥） |
| $\eta_v(t), \eta_\omega(t) \in (0, 1]$ | **时变有效响应增益 / 打折系数**（无量纲，刻画履带泥地打滑、磁控高粘度液体衰减；理想无失配时为 $1$），稳态目标速度 $v_{\text{target}} := \eta_v v_{\max} u_v,\ \omega_{\text{target}} := \eta_\omega \omega_{\max} u_\omega$ |
| $w_d(t) = (w_{d,x}(t), w_{d,y}(t))^\top$ | **外生背景漂移 / 侧滑速度向量**（$\text{m/s}$，刻画液体背景/脉动流、泥地侧向滑移或斜坡溜车），满足 $\|w_d(t)\|_2 \le \bar{w}_d$；理想仿真中 $w_d \equiv 0$ |

#### (C) 无量纲化量与 $\Pi$-群（带星号 $*$ 均为无量纲量）
| 符号 | 定义与物理意义 |
| :--- | :--- |
| $T := L / v_{\max}$ | 特征时间尺度（满速跑完 1 个特征长度 $L$ 所需时间，单位 $\text{s}$） |
| $t^* = t/T,\ p^* = p/L,\ v^* = v/v_{\max},\ \omega^* = \omega/\omega_{\max}$ | 无量纲时间、各向同性归一化位置（**注**：为保持 $SO(2)$ 旋转群与欧氏距离正齐次性，$x, y$ 必须除以**同一个标量 $L$**，绝不可分别除长宽！）、线速度、角速度；状态 $x^* = (p^*, \theta, v^*, \omega^*)$ |
| $\mathcal{F}^* = \mathcal{F}/L,\ R^* = \max_{r\in\mathcal{F}^*}\|r\|_2$ | 归一化轮廓（内含长宽比 $W/L$ 与全部非凸形态）及其外接半径 |
| $\mathcal{O}^* = \mathcal{O}/L,\ v_{\text{obs}}^* = v_{\text{obs}}/v_{\max},\ \bar{v}_{\text{obs}}^*$ | 无量纲障碍物集、障碍物速度及最大速率上界 |
| $w_d^* = w_d/v_{\max},\ \bar{w}_d^* = \bar{w}_d/v_{\max},\ c_{\text{safe}}^* = c_{\text{safe}}/L$ | 无量纲漂移速度、漂移上界及基础安全净空 |
| $\Pi(t^*) \in \mathbb{R}_+^8$ | 无量纲动力学参数向量 $(\Pi_{\text{turn}}, \Pi_{\text{acc}}, \Pi_{\text{brk}}, \Pi_\alpha, \Pi_{\tau_v}, \Pi_{\tau_\omega}, \Pi_{\eta_v}, \Pi_{\eta_\omega})$ |
| $\Pi_{\Delta t},\ \Pi_d,\ \Pi_\kappa$ | 控制 Courant 数、归一化延迟数、阿克曼曲率数 |

---

### 1.1 物理系统动力学与尺度变换群第一级约简
在以上符号定义下，连续时间物理动力学统一写为：
$$
\begin{aligned}
\dot{x} &= v \cos\theta + w_{d,x}(t), \qquad \dot{y} = v \sin\theta + w_{d,y}(t), \qquad \dot{\theta} = \omega, \\
\dot{v} &= \operatorname{clip}\!\left(\frac{\eta_v(t)\, v_{\max}\, u_v(t - d\Delta t) - v}{\tau_v(t)},\ -a_{\text{brk}}(t),\ a_{\text{acc}}(t)\right), \\
\dot{\omega} &= \operatorname{clip}\!\left(\frac{\eta_\omega(t)\, \omega_{\max}\, u_\omega(t - d\Delta t) - \omega}{\tau_\omega(t)},\ -\alpha_{\max}(t),\ \alpha_{\max}(t)\right),
\end{aligned}
\tag{1.1}
$$
其中 $\operatorname{clip}(z, a, b) := \min(\max(z, a), b)$。

**白金汉 $\Pi$ 群作用（第一级约简）**：在运动学控制中基本物理量纲只有 $k=2$ 个（长度 $[\text{L}]$、时间 $[\text{T}]$）。施加群作用 $g = (L, v_{\max}) \in G = \mathbb{R}_+^2$ 并按 $T = L/v_{\max}$ 做链式换元 $\frac{d(\cdot)}{dt^*} = \frac{L}{v_{\max}}\frac{d(\cdot)}{dt}$，得精确无量纲动力学：
$$
\begin{aligned}
\dot{x}^* &= v^* \cos\theta + w_{d,x}^*(t^*), \qquad \dot{y}^* = v^* \sin\theta + w_{d,y}^*(t^*), \qquad \dot{\theta} = \Pi_{\text{turn}}\,\omega^*, \\
\dot{v}^* &= \operatorname{clip}\!\left(\frac{\Pi_{\eta_v} u_v(t^* - \Pi_d) - v^*}{\Pi_{\tau_v}},\ -\Pi_{\text{brk}},\ \Pi_{\text{acc}}\right), \qquad
\dot{\omega}^* = \operatorname{clip}\!\left(\frac{\Pi_{\eta_\omega} u_\omega(t^* - \Pi_d) - \omega^*}{\Pi_{\tau_\omega}},\ -\Pi_\alpha,\ \Pi_\alpha\right),
\end{aligned}
\tag{1.2}
$$
其中 8 维无量纲动力学参数群与 2 个离散尺度破缺数为：
$$
\begin{aligned}
&\Pi_{\text{turn}} = \frac{\omega_{\max} L}{v_{\max}}, \quad
\Pi_{\text{acc}} = \frac{a_{\text{acc}} L}{v_{\max}^2}, \quad
\Pi_{\text{brk}} = \frac{a_{\text{brk}} L}{v_{\max}^2}, \quad
\Pi_\alpha = \frac{\alpha_{\max} L}{v_{\max}\omega_{\max}}, \\
&\Pi_{\tau_v} = \frac{\tau_v v_{\max}}{L}, \quad
\Pi_{\tau_\omega} = \frac{\tau_\omega v_{\max}}{L}, \quad
\Pi_{\eta_v} = \eta_v, \quad
\Pi_{\eta_\omega} = \eta_\omega, \\
&\Pi_{\Delta t} = \frac{\Delta t\, v_{\max}}{L}, \qquad \Pi_d = d \cdot \Pi_{\Delta t}.
\end{aligned}
\tag{1.3}
$$

**跨运动学统一可行集 $\mathcal{U}_{\text{kin}}$**（及全向车推广说明）：
- 双向差速 / 履带拖拉机（SCOUT MINI / 拖拉机）：$\mathcal{U}_{\text{diff}} = [v_{\min}^*, 1]\times[-1, 1]$（轮速耦合时附加 $|u_v|+|u_\omega|\le 1$）；
- 单向磁控微机器人：$v_{\min}^* = 0$；
- 阿克曼车辆（如 LIMO 阿克曼模式，曲率数 $\Pi_\kappa := \frac{v_{\max}}{R_{\min}\omega_{\max}}$）：$\mathcal{U}_{\text{ack}} = \{u : |u_\omega| \le \Pi_\kappa |u_v|\}$；
- **全向车推广备注**：若为 2-DoF 平移全向微球（$\omega\equiv 0$），动作空间仍为 2D $(u_{v_x}, u_{v_y}) \in [-1,1]^2$；若为完整 3-DoF 全向车（麦克纳姆轮/四足 $(u_{v_x}, u_{v_y}, u_\omega)$），坐标仍各向同性除 $L$，横向速度上限作为无量纲比 $\Pi_{v_y} = v_{y,\max}/v_{x,\max}$，动作场自然升维至 3D 张量 $\mathbb{R}^{C\times N\times N\times N}$。

**前向不变性**：若 $|v^*(0)|\le 1, |\omega^*(0)|\le 1$ 且 $\Pi_{\eta_v}, \Pi_{\eta_\omega}\in(0, 1], u\in[-1,1]^2$，则由 (1.2) 在边界处指向内部，全程严格保持 $|v^*(t^*)|\le 1,\ |\omega^*(t^*)|\le 1$。

---

## §2. 定理 1：商空间可行核等价与离散尺度破缺界

记两紧集间欧氏有符号距离为 $\operatorname{sd}(A, B)$（不相交 $>0$，相交穿透 $\le 0$），Hausdorff 距离为 $d_H(A, B)$。定义物理与无量纲安全余量：
$$
h_{\text{phys}}(q, \mathcal{O}) := \operatorname{sd}(\mathcal{F}(q), \mathcal{O}) - c_{\text{safe}}, \qquad
h^*(q^*, \mathcal{O}^*) := \frac{1}{L} h_{\text{phys}}(q, \mathcal{O}) = \operatorname{sd}(\mathcal{F}^*(q^*), \mathcal{O}^*) - c_{\text{safe}}^*.
\tag{2.1}
$$
设 $\mathcal{E}^*$ 为无量纲环境，$\beta > 0$ 为连续时间折扣率，$r^*$ 为无量纲即时奖励。定义连续时间最优值函数 $V^*(x_0^*, \mathcal{E}^*; \Pi)$（折扣因子 $e^{-\beta t^*}$）与连续时间可行核 $\mathcal{V}_0(\mathcal{E}^*; \Pi) := \{x_0^* : \exists u(\cdot)\in \mathcal{U}_{\text{kin}}^\infty,\ h^*(t^*)\ge 0\ \forall t^*\ge 0\}$。

### 定理 1（第一级约简极限与离散/延迟尺度破缺定量界）
**(a) 商空间精确等价**：若两套物理系统经 $g_1, g_2 \in G$ 映射到完全相同的无量纲动力学 $\Pi$、归一化轮廓 $\mathcal{F}^*$、动作约束 $\mathcal{U}_{\text{kin}}$、归一化外生运动与可见性/奖励环境 $(\mathcal{E}^*, r^*, \beta)$、以及一致的采样周期与延迟 $(\Pi_{\Delta t}, \Pi_d)$（连续极限取 $\Pi_{\Delta t}\to 0$），则有限/无限时域可行核严格同构，最优值函数严格相等，且最优动作**集合**严格等变：
$$
V_{\text{phys}}^*(x_0, \mathcal{E}_1) = V^*(g_1\cdot x_0, \mathcal{E}^*; \Pi), \qquad
\Pi_{\text{phys}}^*(x, \mathcal{E}_1) = \operatorname{diag}(v_{\max,1}, \omega_{\max,1})\,\Pi^*(g_1\cdot x, \mathcal{E}^*; \Pi).
\tag{2.2}
$$
（当最优解唯一时，退化为单值最优策略的逐点等变。）

**(b) 数字采样与延迟破缺界**：设离散校验子步长 $\delta^* \in (0, \Pi_{\Delta t}]$，校验时刻 $t_k^* = k\delta^*$，定义总 Hausdorff 速度常数：
$$
L_t(\Pi) := 1 + \bar{w}_d^* + R^* \Pi_{\text{turn}} + \bar{v}_{\text{obs}}^*.
\tag{2.3}
$$
1. **连续时间采样间余量损失界**：对一切 $t^* \in [t_k^*, t_{k+1}^*]$，若存在单调非减的时变风险缓冲 $r_{\text{conf}}(t^*)$ 且其最大时间变化率不超过 $\dot{r}_{\text{conf},\max}$，则有效余量 $m^*(t^*) := h^*(t^*) - r_{\text{conf}}(t^*)$ 满足：
   $$
   \min_{t^*\in [t_k^*, t_{k+1}^*]} m^*(t^*) \ge \min\!\big(m^*(t_k^*), m^*(t_{k+1}^*)\big) - \frac{1}{2}\big(L_t(\Pi) + \dot{r}_{\text{conf},\max}\big)\,\delta^*.
   \tag{2.4}
   $$
   （静态或无时变膨胀时 $\dot{r}_{\text{conf},\max} = 0$。）
2. **精确解析制动距离与两区制可检验预测**：从任意 $v_0^* \in [0, 1]$ 施加 $u_v = 0$ 至完全静止，动力学 (1.2) 的精确制动距离为：
   $$
   d_{\text{stop}}^*(v_0^*; \Pi_{\text{brk}}, \Pi_{\tau_v}) = v_0^* \Pi_{\tau_v} + \frac{\big[\max(0,\, v_0^* - \Pi_{\text{brk}}\Pi_{\tau_v})\big]^2}{2\,\Pi_{\text{brk}}} =
   \begin{cases}
   v_0^*\Pi_{\tau_v}, & v_0^* \le \Pi_{\text{brk}}\Pi_{\tau_v}\ \text{（滞后主导区，与 }\Pi_{\text{brk}}\text{ 无关）},\\[4pt]
   \dfrac{(v_0^*)^2}{2\Pi_{\text{brk}}} + \dfrac{\Pi_{\text{brk}}\Pi_{\tau_v}^2}{2}, & v_0^* > \Pi_{\text{brk}}\Pi_{\tau_v}\ \text{（限幅制动区，随 }\Pi_{\text{brk}}\text{ 严格递减）}.
   \end{cases}
   \tag{2.5}
   $$
   该式给出可直接用于仿真与实机检验的分界预测：固定 $\Pi_{\tau_v}$，在 $v_0^* \le \Pi_{\text{brk}}\Pi_{\tau_v}$ 区间改变 $\Pi_{\text{brk}}$ 构成直刹距离的负对照，而在 $v_0^* > \Pi_{\text{brk}}\Pi_{\tau_v}$ 区间改变 $\Pi_{\text{brk}}$ 应单调改变停止距离与决策减速点。相比连续无延迟系统，ZOH 周期 $\Pi_{\Delta t}$ 与延迟 $\Pi_d = d\Pi_{\Delta t}$ 引入的最坏不可逆破缺位移上界为：
   $$
   \Delta d_{\text{break}}(\Pi_{\Delta t}, \Pi_d) \le (\Pi_d + \Pi_{\Delta t})\,(1 + \bar{w}_d^* + \bar{v}_{\text{obs}}^*).
   \tag{2.6}
   $$

#### 逐行证明
- **(a)**：由 (1.2) 的可逆微分同胚与 $\operatorname{sd}(LA, LB) = L\operatorname{sd}(A, B)$ 即得 $h_{\text{phys}}\ge 0 \iff h^*\ge 0$；对目标泛函作时间换元 $t = T t^*$，配合离散控制周期 $\Pi_{\Delta t}$ 与连续折扣 $\gamma(\Delta t^*) = e^{-\beta\Delta t^*}$，最优值函数严格相等、最优动作集合严格等变。
- **(b.1)**：对任意 $r\in\mathcal{F}^*$，世界坐标 $p_r^*(t^*) = p^*(t^*) + R(\theta(t^*))r$ 满足 $\|\dot{p}_r^*\|_2 \le |v^*| + \|w_d^*\|_2 + |\dot{\theta}|\|r\|_2 \le 1 + \bar{w}_d^* + R^*\Pi_{\text{turn}}$；障碍物 Hausdorff 速率 $\le \bar{v}_{\text{obs}}^*$。由有符号距离三角不等式知 $h^*(t^*)$ 全局 $L_t(\Pi)$-Lipschitz。在左半区间 $[t_k^*, t_m^*]$（$t_m^* = \frac{1}{2}(t_k^*+t_{k+1}^*)$），$m^*(t^*) \ge m^*(t_k^*) - \frac{1}{2}(L_t + \dot{r}_{\text{conf},\max})\delta^*$；在右半区间 $[t_m^*, t_{k+1}^*]$，因 $r_{\text{conf}}$ 单调非减满足 $r_{\text{conf}}(t^*) \le r_{\text{conf}}(t_{k+1}^*)$，直接有 $m^*(t^*) \ge m^*(t_{k+1}^*) - \frac{1}{2}L_t\delta^*$。综合两半即得 (2.4)。
- **(b.2)**：记临界速度 $v_{\text{tr}} := \Pi_{\text{brk}}\Pi_{\tau_v}$。若 $v_0^* \le v_{\text{tr}}$，全程指数衰减得位移 $v_0^*\Pi_{\tau_v}$；若 $v_0^* > v_{\text{tr}}$，先经时间 $(v_0^* - v_{\text{tr}})/\Pi_{\text{brk}}$ 线性减速位移 $d_1 = \frac{(v_0^*)^2 - v_{\text{tr}}^2}{2\Pi_{\text{brk}}}$，再指数衰减位移 $d_2 = \frac{v_{\text{tr}}^2}{\Pi_{\text{brk}}}$，相加得 $\frac{(v_0^*)^2 + v_{\text{tr}}^2}{2\Pi_{\text{brk}}} = v_0^*\Pi_{\tau_v} + \frac{(v_0^* - v_{\text{tr}})^2}{2\Pi_{\text{brk}}}$，证毕 (2.5)。(2.6) 由相对闭合速率上界直接积分得证。$\square$

---

## §3. 第二级约简：动/静分离共形可行性场（Conformal DCSVF）与三大深层定理

### 3.1 通用导航避障表征定义（含滑移对齐 & 动/静共形解耦）
以当前体坐标系为原点，当前无量纲状态 $x_0^* = (0, 0, 0, \xi_0^*)$，体坐标系目标 $g^* \in \mathbb{R}^2$，记 $\Phi_\Pi(x_0^*, u(\cdot), t^*)$ 为无量纲动力学 (1.2) 的状态流映射。在 $N\times N$ 均匀动作网格 $[-1, 1]^2$（格距 $h_g := \frac{2}{N-1}$，奇数 $N$ 保证中心点精确落在 $(0,0)$）上，定义物理拉回算子 $\mathcal{T}_{\Pi, \mathcal{F}^*}$ 输出的规范动作张量 $\mathbf{F} \in \mathbb{R}^{C \times N \times N}$：

1. **通道 0 — 滑移对齐的运动学可达场 $F_{\text{reach}}(u) \in [0, 1]$**：
   考虑到真实滑移/粘滞衰减 $\Pi_{\eta_v}, \Pi_{\eta_\omega}$，保持当前速度所需稳态补偿指令为 $\Pi_\eta u = \xi_0^*$，故定义补偿速度差 $\Delta v := \Pi_{\eta_v} u_v - v_0^*,\ \Delta \omega := \Pi_{\eta_\omega} u_\omega - \omega_0^*$，切换时间与可达热度为：
   $$
   t_{\text{sw}}^*(u, \xi_0^*; \Pi) := \max\!\left(\frac{|\Delta v|}{a_{\text{lin}}^*} + \Pi_{\tau_v}\mathbb{I}(|\Delta v|>0),\ \frac{|\Delta\omega|}{\Pi_\alpha} + \Pi_{\tau_\omega}\mathbb{I}(|\Delta\omega|>0)\right), \quad
   F_{\text{reach}}(u) := \mathbb{I}(u\in\mathcal{U}_{\text{kin}})\,e^{-\lambda_r t_{\text{sw}}^*},
   \tag{3.1}
   $$
   其中 $\Delta v \ge 0$ 时 $a_{\text{lin}}^* = \Pi_{\text{acc}}$，否则 $a_{\text{lin}}^* = \Pi_{\text{brk}}$。
2. **通道 1 — 非凸多边形精确多边瞬时 CBF 场 $F_{\text{cbf}}(u) \in (-1, 1)$**：
   对第 $j$ 个障碍物表面点 $p_j^*$ 投影至多边形全部活跃最近边 $e \in \mathcal{A}_j$（外法向 $n_{j,e}$、最近轮廓点 $r_{j,e}$、当前余量 $h_{j,e}^*$），精确刚体灵敏度为 $s_{j,e}(\Pi, \mathcal{F}^*) := \big[-\Pi_{\eta_v} n_{j,e,x},\ \Pi_{\text{turn}}\Pi_{\eta_\omega}(n_{j,e,x} r_{j,e,y} - n_{j,e,y} r_{j,e,x})\big]^\top$，
   $$
   F_{\text{cbf}}(u) := \tanh\!\left(\frac{1}{c_0}\min_{j,\, e\in\mathcal{A}_j}\Big(s_{j,e}^\top u + n_{j,e}^\top v_{\text{obs}, j}^* + \gamma_{\text{cbf}} h_{j,e}^*\Big)\right).
   \tag{3.2}
   $$
3. **通道 2（及可选解耦通道 4）— 动/静分离的有限时域共形备份可行场 $F_{\text{bak}}(u) \in (-1, 1)$**：
   令分段备份控制 $u_{\text{bak}}(t^*; u) = u$（$t^*\in[0, T_H]$）接零指令 $u=0$（$t^*\in(T_H, T_{\text{end}}]$，$T_{\text{end}} := T_H + T_{\text{stop}} + T_{\text{hold}}$）。为严格区隔**静态极窄通道通行需求**与**动态障碍物非匀速不确定性**，分别定义**静态备份余量** $B_{\text{stat}}(u)$ 与**动态共形备份余量** $B_{\text{dyn}}(u)$：
   $$
   \begin{aligned}
   B_{\text{stat}}(u) &:= \inf_{t^* \in [0, T_{\text{end}}]} \Big(\operatorname{sd}\!\big(\mathcal{F}^*(q^*(t^*; u)),\, \mathcal{O}_{\text{stat}}^*\big) - c_{\text{safe}}^*\Big), \\
   B_{\text{dyn}}(u) &:= \inf_{t^* \in [0, T_{\text{end}}]} \Big(\operatorname{sd}\!\big(\mathcal{F}^*(q^*(t^*; u)),\, \mathcal{O}_{\text{dyn}}^*(t^*)\big) - c_{\text{safe}}^* - r_{\text{conf}}(t^*; a^*)\Big), \\
   B(u) &:= \min\!\big(B_{\text{stat}}(u),\ B_{\text{dyn}}(u)\big),
   \end{aligned}
   \tag{3.3}
   $$
   其中 $r_{\text{conf}}(t^*; a^*)$ 为 §4.2 的 2D 无量纲共形膨胀半径（**静态障碍物零额外膨胀，仅动态障碍物随时间二次膨胀！**）。
   - **紧凑 4 通道版**（$C=4$）：通道 2 存 $F_{\text{bak}} = \tanh(B(u)/c_0)$；
   - **动/静解耦 5 通道版**（$C=5$，消除取 $\min$ 导致的“死墙 vs. 过路行人”身份丢失！）：保留通道 2 存 $F_{\text{bak}} = \tanh(B(u)/c_0)$（100% 兼容安全门），新增通道 4 存 $F_{\text{bak}}^{\text{dyn}} = \tanh(B_{\text{dyn}}(u)/c_0)$（或同时显式分开静态与动态余量）。
4. **通道 3 — 意图目标推进场 $F_{\text{prog}}(u) \in [-1, 1]$**：
   $$
   F_{\text{prog}}(u) := \operatorname{clip}\!\left(\frac{\|g^*\|_2 - \|g^* - p^*(T_H; u)\|_2}{T_H},\ -1,\ 1\right).
   \tag{3.4}
   $$

*(补充信息无损性说明：策略网络同时接入轻量无量纲辅助向量 $\text{aux}$ 保留精确连续状态与 $\Pi$ 参数，与动作空间场 $\mathbf{F}$ 互补。)*

---

### 3.2 深刻理论 A：原始空间边界奇异性与动作空间零水平集规范化

#### 命题 3.1（原始感知空间的非光滑折线与组合外推壁垒）
在原始观测空间 $(\mathcal{O}^*, \Pi, \mathcal{F}^*)$ 中，即使仅考虑最简单的前方净空 $h_0^* > 0$ 下直线制动安全边界 $d_{\text{stop}}^*(u_v; \Pi_{\text{brk}}, \Pi_{\tau_v}) = h_0^*$，由式 (2.5) 解得精确临界安全速度：
$$
u_{v,\text{crit}}(h_0^*, \Pi) =
\begin{cases}
\dfrac{h_0^*}{\Pi_{\tau_v}}, & h_0^* \le \Pi_{\text{brk}}\Pi_{\tau_v}^2\ \text{（指数滞后区）}, \\[10pt]
\sqrt{2\Pi_{\text{brk}} h_0^* - \Pi_{\text{brk}}^2 \Pi_{\tau_v}^2}, & h_0^* > \Pi_{\text{brk}}\Pi_{\tau_v}^2\ \text{（饱和制动区）}.
\end{cases}
\tag{3.5}
$$
其关于参数的精确偏导为：
$$
\text{当 } h_0^* > \Pi_{\text{brk}}\Pi_{\tau_v}^2\text{：}\quad
\frac{\partial u_{v,\text{crit}}}{\partial \Pi_{\text{brk}}} = \frac{h_0^* - \Pi_{\text{brk}}\Pi_{\tau_v}^2}{\sqrt{2\Pi_{\text{brk}} h_0^* - \Pi_{\text{brk}}^2\Pi_{\tau_v}^2}} \xrightarrow{\Pi_{\text{brk}}\to 0^+} +\infty, \qquad
\frac{\partial u_{v,\text{crit}}}{\partial \Pi_{\tau_v}} = -\frac{\Pi_{\text{brk}}^2\Pi_{\tau_v}}{\sqrt{2\Pi_{\text{brk}} h_0^* - \Pi_{\text{brk}}^2\Pi_{\tau_v}^2}};
\tag{3.6}
$$
且沿切换曲面 $h_0^* = \Pi_{\text{brk}}\Pi_{\tau_v}^2$ 存在二阶导数跳变（$\partial^2 u_{v,\text{crit}}/\partial (h_0^*)^2$ 由 $0$ 跳变至 $-(\Pi_{\text{brk}}\Pi_{\tau_v}^3)^{-1}$）。当叠加非凸多边形 $V$ 顶点转弯扫掠（耦合 $\Pi_{\text{turn}}, \mathcal{F}^*$）时，安全边界是随 $(p + 2V)$ 维机器人属性强非线性扭曲的曲面。对任何固定 Lipschitz 常数 $L_{\text{net}}$ 的黑盒神经网络 $\pi_\theta(\mathcal{O}^*, \Pi, \mathcal{F}^*)$，只要未见组合处于弱制动/高滞后角点使得真实边界梯度超过 $L_{\text{net}}$，其在边界附近的逐点逼近误差必存在严格正下界。

#### 命题 3.2（安全边界规范化与同视界动作余量迁移充分条件）
考虑任意尺度 $L > 0$、动力学参数 $\Pi \in \mathbb{R}_+^p$ 与任意 $V$ 顶点非凸轮廓 $\mathcal{F}^*$ 的机器人族。经动作空间可行性算子 $\mathcal{T}_{\Pi, \mathcal{F}^*}$ 拉回后：
1. **有限时域安全边界的参数剥离**：对所有非相似机器人与非凸形体，其由备份模型定义的安全可行动作集均统一表现为固定紧集 $[-1, 1]^2$ 上的**同一零水平集** $\mathcal{U}_{\text{safe}}(\mathbf{F}) = \{u \in [-1, 1]^2 : B(u) \ge 0,\ F_{\text{reach}}(u) > 0\}$；策略无需在参数空间内重新隐式求解式 (3.5) 的分段奇异边界，而是直接读取偏移后的零水平集改变决策。
2. **相近场条件下的逐动作迁移充分界**：令系统 $A, B$ 处于同一可执行动作域、**共同固定视界** $[0, T_{\text{common}}]$ 与同一**被动零指令**备份定义下，具有未压缩的有符号归一化余量 $B_A(u), B_B(u)$。
   - **连续动作级**：若对目标动作 $u$ 有 $|B_A(u) - B_B(u)| \le \Delta(u)$ 且 $B_A(u) > \Delta(u)$，则 $B_B(u) > 0$；
   - **网格级**：若在同一网格上观测到的最大未压缩差为 $D := \max_{c}|\widehat{B}_A(c)-\widehat{B}_B(c)|$，两场离散计算误差分别不超过 $e_A, e_B$，到最近格点 $c^*$ 的偏移满足 $|B_i(u)-B_i(c^*)| \le \delta_{\text{lip}, i}(u, c^*)$（由定理 3.4 给出），则任意动作 $u$ 的真实余量差至多为
     $$
     |B_A(u) - B_B(u)| \le D + e_A + e_B + \delta_{\text{lip},A}(u, c^*) + \delta_{\text{lip},B}(u, c^*).
     \tag{3.6b}
     $$
   *严谨边界说明*：(i) 必须使用 $\tanh$ 压缩前的原始余量 $B$ 而非饱和通道值；(ii) 在粗网格（如 $N=11$）上最坏覆盖半径项 $\delta_{\text{lip},A} + \delta_{\text{lip},B}$ 往往超过 $0.8\,L$，仅在宽阔场景或格点本身（$\delta_{\text{lip}}=0$）具有非空判定率，因而主要用于阐明连续近似机理而非替代直接核验；(iii) 动作场本身是 $\mathbb{R}^{C\times N\times N}$ 高维张量，策略在未见动力学组合上的**样本效率与泛化优势**并非纯维数推论，而是作为可证伪科学假说由同源等预算消融实验（P0-3）检验。

> **关于投影备份场（`projected_cbf`）的单调性与边界**：若对同一动作 $u$ 仅在满足运动学与碰撞约束且采用相同视界和风险模型的前提下，追加第二条闭环投影备份并取两者余量较大值 $B_{\text{proj}}(u) = \max(B_{\text{zero}}(u), B_{\text{col}}(u))$，则逐点满足 $B_{\text{proj}}(u) \ge B_{\text{zero}}(u)$ 且非负动作集包含被动集合。但该包含关系不保证闭环策略在局部可观测条件下必然选出更优轨迹（若被遮挡目标缺失，乐观化的备份场反而可能诱发更贴近盲角的提案），且非光滑投影不继承被动制动的网格 Lipschitz 常数，因此其验证必须走下节 Tier-2 单轨迹直接核验。

---

### 3.3 引理 3.3 & 定理 3.4：分流式连续时间安全证书（静态 Tier-1 + 通用 Tier-2）

#### 引理 3.3（饱和一阶执行器 ODE 的精确收缩与全时域灵敏度界）
考虑单轴饱和一阶 ODE $\dot{z} = g(z, u) := \operatorname{clip}\!\big(\frac{\eta u - z}{\tau}, -b, a\big)$（$a, b, \tau > 0,\ \eta \in (0, 1],\ |z_0|\le 1$）。两条轨迹 $z_1, z_2$ 同起点 $z_0$，在 $[0, T_H]$ 分别施常值指令 $u_1, u_2 \in [-1, 1]$，在 $[T_H, \infty)$ 同时施零指令 $0$。则：
1. 对一切 $t \in [0, T_H]$，$|z_1(t) - z_2(t)| \le \eta |u_1 - u_2|(1 - e^{-t/\tau})$；
2. 令 $\kappa(a, b, \tau) := \max\!\big(\tau,\ \frac{1}{\min(a, b)}\big)$，对一切 $t \ge 0$，
   $$
   \int_0^t |z_1(s) - z_2(s)|\,ds \le \eta\Big[T_H - \tau\big(1 - e^{-T_H/\tau}\big) + \kappa(a, b, \tau)\big(1 - e^{-T_H/\tau}\big)\Big]\,|u_1 - u_2|.
   \tag{3.7}
   $$
3. **残余停止尾段界**：若某轨迹在时刻 $T_1$ 已满足 $|z(T_1)| \le \epsilon_{\text{tol}}$ 且此后维持零指令 $u = 0$，则对一切 $t \ge T_1$ 有 $\int_{T_1}^t |z(s)|\,ds \le \epsilon_{\text{tol}}\,\kappa(a, b, \tau)$。

#### 逐行证明（1-Lipschitz + 单调性一步统一全部 9 种饱和分支）
令 $e(t) := z_1(t) - z_2(t)$（$e(0)=0$），在 $e(t)>0$ 处记未饱和斜率 $q_i := (\eta u_i - z_i)/\tau$，则 $q_1 - q_2 = \frac{\eta(u_1-u_2)-e}{\tau}$。
- 若 $q_1 \le q_2$（含一切 $e \ge \eta|u_1-u_2|$），因 $\operatorname{clip}$ 单调不减，有 $D^+ e = g(z_1,u_1)-g(z_2,u_2) \le 0$；
- 若 $q_1 > q_2$，因 $\operatorname{clip}$ 单调不减且 1-Lipschitz，直接得 $D^+ e \le q_1 - q_2 \le \frac{\eta|u_1-u_2|-e}{\tau}$。

综合得 $D^+ e \le \max\!\big(0, \frac{\eta|u_1-u_2|-e}{\tau}\big)$，由比较引理立证 (1)。
证 (2) 与 (3)：保持段 $[0, T_H]$ 直接积分 (1) 得 $\eta[T_H - \tau(1-e^{-T_H/\tau})]|u_1-u_2|$；制动段 $[T_H, \infty)$ 两轨迹均执行 $u=0$，对式 (2.5) 求导得 $\frac{\partial d_{\text{stop}}^+}{\partial z} = \max(\tau, z/b) \le \kappa$、$\frac{\partial d_{\text{stop}}^-}{\partial |z|} \le \kappa$；由 $z\mapsto g(z,0)$ 单调递减及 ODE 比较引理，无论 $z_1(T_H), z_2(T_H)$ 同号或异号，均有 $\int_{T_H}^\infty |z_1-z_2|ds \le \kappa|z_1(T_H)-z_2(T_H)|$，取 $z_2 \equiv 0$ 即得 (3)，代入 (1) 在 $T_H$ 处的上界相加即证 (2)。$\square$

#### 定理 3.4（分流式闭式连续时间安全证书 — 修正时间域尾段缺口）
定义覆盖正/反方向最坏制动时间 $T_{\text{stop},\max} := \max\!\big(T_{\text{stop}}([1,1]),\, T_{\text{stop}}([-1,1])\big)$、总上界时域 $T_{\text{end},\max} := T_H + T_{\text{stop},\max} + T_{\text{hold}}$，以及闭式线/角灵敏度常数与残余停止误差：
$$
\begin{aligned}
L_v(\Pi, T_H) &:= \Pi_{\eta_v}\!\left[T_H - \Pi_{\tau_v}\big(1 - e^{-T_H/\Pi_{\tau_v}}\big) + \kappa_v\big(1 - e^{-T_H/\Pi_{\tau_v}}\big)\right], \\
M_\theta(\Pi, T_H) &:= \Pi_{\text{turn}}\Pi_{\eta_\omega}\!\left[T_H - \Pi_{\tau_\omega}\big(1 - e^{-T_H/\Pi_{\tau_\omega}}\big) + \kappa_\omega\big(1 - e^{-T_H/\Pi_{\tau_\omega}}\big)\right], \\
L_\omega(\Pi, T_H) &:= (T_{\text{end},\max} + R^*)\, M_\theta(\Pi, T_H), \qquad
\epsilon_{\text{res}}(\Pi, \epsilon_{\text{tol}}) := \epsilon_{\text{tol}}\big(\kappa_v + R^*\Pi_{\text{turn}}\kappa_\omega\big).
\end{aligned}
\tag{3.8}
$$
其中 $\kappa_v = \max(\Pi_{\tau_v}, 1/\min(\Pi_{\text{acc}}, \Pi_{\text{brk}}))$、$\kappa_\omega = \max(\Pi_{\tau_\omega}, 1/\Pi_\alpha)$。记 $\widehat{B}(u)$ 为在校验观测点集上以最大子步长 $\delta_{\max}^*$ 算得的备份余量，且首先校验 $u \in \mathcal{U}_{\text{kin}}$。

1. **Tier-1 静态零 Rollout 网格证书（严格限定适用域）**：仅当满足**全部七个前提**——(i) 纯静态障碍（$\bar{v}_{\text{obs}}^* = 0$ 且无加速度标记）、(ii) 无背景漂移（$\bar{w}_d^* = 0$）、(iii) 无时变膨胀且使用当前观测（$q = 0, a^* = 0$）、(iv) 无额外逐点空间管（`obstacle_tube=None`）、(v) 被动零指令备份（`backup_model="full"`）、(vi) 网格与校验使用**完全同一观测点集**（`grid_obs_matched=True`，公共 API 默认 `False` 强制显式声明）、(vii) 数值积分采用与校验一致的 Simpson 动力学模型——时，对任意 $u\in\mathcal{U}_{\text{kin}}$ 及其最近格点 $c^*$，令
   $$
   \epsilon_{\text{tier1}}(u, c^*) := L_v |u_v - c_v^*| + L_\omega |u_\omega - c_\omega^*| + \frac{1}{2} L_t(\Pi)\,\delta_{\text{grid}}^* + \epsilon_{\text{res}}(\Pi, \epsilon_{\text{tol}}).
   \tag{3.9}
   $$
   若 $\widehat{B}(c^*) > \epsilon_{\text{tier1}}(u, c^*)$，则无需额外轨迹仿真，$u$ 在其完整备份时域 $[0, T_{\text{end}}(u)]$ 上**连续时间严格无碰**。（注：当存在动态障碍时，不同动作对应的 $T_{\text{end}}(u) \neq T_{\text{end}}(c^*)$ 会产生未被同时刻界覆盖的障碍运动尾段，因此**禁止**在动态场景使用可变终止时间的 Tier-1 放行或提前剪枝！）
2. **Tier-2 通用单轨迹连续时间精确证书与最终一票否决（全场景主核验路径）**：凡不满足 Tier-1 前提（一切动态障碍、背景漂移、逐点空间管、共形时变膨胀、非零 Observation age、投影备份 `projected_cbf`、或粗网格与稠密激光点云不一致），以及静态窄缝边界带，均**直接绕过 Tier-1 与提前剪枝**，在稠密校验点集上对候选动作 $u$（及经 S1.5 投影、遮挡保护或 System-2 输出后的最终下发动作）执行精确单轨迹备份计算（含累计漂移 $-\bar{w}_d^* t^*$ 与逐点空间管扣除）。由定理 1 式 (2.4)，只需满足
   $$
   \widehat{B}(u) > \frac{1}{2}\big(L_t(\Pi) + \dot{r}_{\text{conf},\max}\big)\,\delta_{\max}^*,
   \tag{3.10}
   $$
   即在所建数值动力学模型与风险管假设下，保证 $u$ 的该条完整备份轨迹在连续时间 $[0, T_{\text{end}}(u)]$ 上严格无碰（其中 $\dot{r}_{\text{conf},\max} = \sup_{t^*\in[0, T_{\text{end}}]} \frac{d}{dt^*} r_{\text{conf}}(t^*; a^*)$，无动态障碍或无共形膨胀时为 $0$）。
   - **最终动作选择规则与实现边界**　对 System-2 的主提案、遮挡前动作、邻近 MPPI 候选、零指令直刹、原地转向与允许时的倒车制动，先检查运动学可行性，再按式 (3.10) 逐个核验。若完整保留所有不同的合法动作，且在找到通过者前不提前终止，则池内存在通过者时可选择通过者。此结论依赖枚举与输入正确性。无通过者时，仿真中的最小违规动作必须标为未认证，不能据此推断闭环安全。
   - **当前实现的限制**　函数 <code>certify_final_candidate_tier2</code> 用 $10^{-6}$ 近似去重，可跳过认证通过的精确零指令。B4 驱动脚本还可能在丢包后低估 Observation age。应按实际执行指令、实际观测时间差和适用的动态模型核验，见[独立复核](p0_review/execution_audit/README.md#veto)。

*(证明：静态 Tier-1 对 $t\in[0, T_1]$ 沿用引理 3.3(1)-(2) 与式 (2.4)；对可能存在的 $t\in(T_1, T_2]$，因障碍静止，利用三角不等式将 $q(t; u)$ 移至 $q(t; c^*)$（误差 $\le L_v\Delta u_v + L_\omega\Delta u_\omega$）再移至已检末点 $q(T_1; c^*)$（由引理 3.3(3) 误差 $\le \epsilon_{\text{res}}$）即证式 (3.9)。通用 Tier-2 因状态动力学前向不变保持 $|v^*|\le 1, |\omega^*|\le 1$（无论被动或投影备份），直接由定理 1 式 (2.4) 证毕式 (3.10)。$\square$)*

---

### 3.4 深刻理论 B：单步常值表征的严格内逼近与多步机动缺口

定义单步常值拉回安全集 $\mathcal{U}_{\text{bak}}^{(1)}(x_0^*) := \{u \in \mathcal{U}_{\text{kin}} : B(u) > 0\}$，以及真实多步变控制可行核的首步投影 $\operatorname{Proj}_{u_0}(\mathcal{V}_0(x_0^*))$。

### 定理 3.5（单步常值表征的内逼近与多步变控制缺口）
1. **有限时域安全内逼近**：在静态（或所建模型精确覆盖的动态）环境下，若停稳态位于安全集内部，则任意通过式 (3.9)/(3.10) 认证的动作均存在对应无碰备份轨迹；对静态环境更可递归延拓为无限时域安全，即 $\mathcal{U}_{\text{bak}}^{(1)}(x_0^*) \subseteq \operatorname{Proj}_{u_0}(\mathcal{V}_0(x_0^*))$；
2. **局部单步充分条件**：若到达局部目标所需转向角满足 $\Delta\psi_{\text{req}} \le \Pi_{\text{turn}} T_H$ 且存在常值转向弧在 $T_H + T_{\text{stop}}$ 内保持净空正值停稳，则 $\mathcal{U}_{\text{bak}}^{(1)}(x_0^*) \neq \emptyset$；
3. **单步常值策略的严格可行性/任务缺口**：存在非空几何-动力学场景，使单步常值备份与多步变控制出现严格分离：
   - **动态安全缺口**：在高速同向追尾或迎面/侧向切入场景中，任何在 $T_H$ 后立即零指令刹停并驻留 $T_{\text{hold}}$ 的常值动作都会在制动或驻留期间被来车撞击（$\mathcal{U}_{\text{bak}}^{(1)}(x_0^*) = \emptyset$），而两段变控制机动（先加速/转向切出冲突车道，再回正或减速）在整个时域内严格保持 $h^*(t^*) > 0$（$\mathcal{V}_0(x_0^*) \neq \emptyset$）；
   - **静态限时通行缺口**：在连续反曲窄 S 弯中，原地停车虽可保持静态安全，但任何单一常值动作保持 $T_H$ 均无法在限时内通过双弯（须先左转再右回正的多步变控制序列方可安全抵达目标）。$\square$

> **科学边界说明**：定理 3.5 表明**单步常值被动备份在强动态与反曲任务上存在数学上的严格保守缺口**，在此类场景中可尝试多步变控制。本文采用同伦 MPPI 作为 System-2。上述两类情景尚需给出可核查的几何、速度、时限及覆盖全部常值动作的不可行性论证，才能将直观例子作为完整存在性证明。

---

## §4. 定理 4：在线参数辨识与 2D 场景级共形风险管（理论界 vs 部署实现）

### 4.1 在线时变响应辨识（离线标定为主，在线辨识为附加适应）
主部署流程先通过任务外独立系统辨识（P0-1）冻结标称物理参数 `DriveParameters`。当存在载荷/介质/附着变化时，可启用在线辨识模块：
- **理论贝叶斯网格滤波**（`BayesianDriveID` / `DelayAwareDriveID`）：在标称先验盒上对时变参数 $\psi_k$ 维护带遗忘因子 $\lambda_f$ 与跳变底噪 $\rho_{\text{jump}}$ 的离散网格后验，并仅在持续激励充分时更新；
- **轻量实机在线估计**（`OnlinePlantID`）：在固定标称时间常数 $(\Pi_{\tau_v}, \Pi_{\tau_\omega})$ 下因果估计离散延迟 $d\in\{0,\dots,d_{\max}\}$、统一加减速缩放与转向滑移/偏置，提供点估计与经验安全余量补偿，**不自动产出经校准的 $(1-\delta_\Pi)$ 联合置信盒 $\mathcal{B}_k$**。

#### 引理 4.1（制动轨迹的单调系统序）
对非负初速 $v_0^* \ge 0$ 的制动方程 $\dot{v}^* = f_{\text{brk}}(v^*; \Pi_{\text{brk}}, \Pi_{\tau_v}) := -\min(v^*/\Pi_{\tau_v}, \Pi_{\text{brk}})$，若 $\Pi_{\text{brk}}^{(1)} \le \Pi_{\text{brk}}^{(2)}$ 且 $\Pi_{\tau_v}^{(1)} \ge \Pi_{\tau_v}^{(2)}$，则对一切 $v^*\ge 0$ 有 $f_{\text{brk}}^{(1)} \ge f_{\text{brk}}^{(2)}$。由标量 ODE 比较引理，全程成立 $v^*(t^*;\Pi^{(1)}) \ge v^*(t^*;\Pi^{(2)}) \ge 0 \implies x^*(t^*;\Pi^{(1)}) \ge x^*(t^*;\Pi^{(2)})$。故纯制动段最坏行为由置信盒保守角点 $(\underline{\Pi}_{\text{brk},k}, \overline{\Pi}_{\tau_v,k})$ 支配。

### 4.2 无量纲 2D 场景级分裂共形障碍物管
对包含 $n_{\text{cal}}$ 个独立动态标定片段（第 $j$ 片段含 $M_j$ 个已观测移动障碍物，预测步数 $K = H_{\text{bak}}/\delta^*$）的留出标定集，定义**片段级联合无量纲非匀速残差分数**：
$$
S_j := \max_{i\in\{1,\dots, M_j\}}\ \max_{1\le m\le K} \frac{\big\|p_{j,i}^*(t_0^* + m\delta^*) - p_{j,i}^*(t_0^*) - m\delta^* v_{j,i}^*(t_0^*)\big\|_2}{\frac{1}{2}\, m\delta^*(m\delta^* + \delta^*)}.
\tag{4.2}
$$
**Observation age** 以同一时钟下的采集与使用时刻定义为 $a=t_{\mathrm{use}}-t_{\mathrm{capture}}$。以 $T=L/v_{\max}$ 归一化后，$a^*=a/T$。在固定仿真步长下，$a^*=k\Delta t^*$，其中 $k$ 是当前步与实际采用的测量之间相隔的步数。B4 的 <code>obs_packet_age</code> 使用这个无量纲值。按速度外推位置不会产生新的测量。延迟期间的外推误差仍需计入预测范围。指令发出到开始生效的时间（command delay）与执行器响应时间常数（actuator lag）分别进入执行模型。

令 $q_{1-\alpha_{\text{obs}}}$ 为 $\{S_j\}$ 的第 $\lceil (n_{\text{cal}}+1)(1-\alpha_{\text{obs}})\rceil$ 阶顺序统计量，定义无封顶无量纲 2D 共形膨胀半径（含 Observation age $a^* \ge 0$）：
$$
r_{\text{conf}}(t^*; a^*) := \frac{1}{2}\, q_{1-\alpha_{\text{obs}}}\,(t^* + a^*)(t^* + a^* + \delta^*).
\tag{4.3}
$$

### 定理 4（理想条件安全界与实际部署的风险缓冲边界）
1. **静态递归可行性**：若静态环境观测完整且动力学模型精确、初态处于无量纲制动不变集 $\mathcal{S}_B$，且每步仅执行通过定理 3.4 连续时间认证的指令，则对一切 $k\ge 0$ 有 $x_k^* \in \mathcal{S}_B$，永久无碰；
2. **理想无封顶片段级概率安全界**：若测试动态片段与标定片段满足**可交换性**、所有相关障碍物均被观测（无漏检/遮挡突现）且速度观测误差与标定同口径、采用**无封顶**的式 (4.3) 膨胀半径 $r_{\text{conf}}(t^*; a^*)$ 并接入满足 $\mathbb{P}(\psi^\star \notin \mathcal{B}_k) \le \delta_\Pi$ 的有效参数置信盒，则对该单个测试片段（在认证时域内），成立分布无关有限样本界：
   $$
   \mathbb{P}\big(\text{该片段发生碰撞}\big) \le \alpha_{\text{obs}} + \delta_\Pi.
   \tag{4.4}
   $$
3. **部署版本的诚实界定（经验风险缓冲）**：在实际部署配置中，为防止窄道内远期膨胀半径（如 $t^*=1$ 时无封顶值达 $1.137\,L$）导致走廊冻结，程序施加了时间与空间封顶（`t_cap = 0.50`, `r_cap = 0.28 L`），且在线模块 `OnlinePlantID` 不提供联合置信盒、感知层存在遮挡与截断误差。因此，**部署配置下的共形管不再自动继承式 (4.4) 的整局分布无关保证，而是作为“经验风险缓冲”使用**，其整局覆盖率与碰撞风险须在按场景划分的独立留出集上实测报告。

---

## §5. 定理 5：双群不变同伦 MPPI 与修正的跨尺度解析相界

### 5.1 双群尺度不变同伦 MPPI
设无碰轨迹集 $\mathcal{I}_{\text{safe}}$，围绕最低代价安全轨迹 $U^\star$ 取同伦球 $\mathcal{I}_m := \{i\in\mathcal{I}_{\text{safe}} : d_{\text{hom}}(U^{(i)}, U^\star) \le \rho_{\text{hom}}\}$，记 $J_{\min} := \min_{j\in\mathcal{I}_m} J_j$，$n_{\min} := |\{i\in\mathcal{I}_m : J_i = J_{\min}\}|$。定义 Boltzmann 权重与有效样本量：
$$
w_i(\lambda) := \frac{\exp(-(J_i - J_{\min})/\lambda)}{\sum_{j\in\mathcal{I}_m}\exp(-(J_j - J_{\min})/\lambda)}, \qquad
\operatorname{ESS}(\lambda) := \frac{1}{\sum_{i\in\mathcal{I}_m} w_i(\lambda)^2}.
\tag{5.1}
$$

#### 定理 5.1（单调存在唯一性与物理×代价双群不变性）
若 $\mathcal{I}_m$ 中代价不全相等，给定目标 $\eta_{\text{ess}} \in (n_{\min}/|\mathcal{I}_m|, 1)$：
1. **严格单调与唯一根**：令 $\beta = 1/\lambda, c_i = J_i - J_{\min}, S(\beta) = \sum w_i^2$，则 $\frac{dS}{d\beta} = -2\operatorname{Cov}_p(w, c)$（$p_i = w_i$）。因 $w_i$ 关于 $c_i$ 严格递减，由**切比雪夫和不等式**严格有 $\operatorname{Cov}_p(w, c) < 0 \implies \frac{d\,\operatorname{ESS}}{d\lambda} > 0$，存在唯一正根 $\lambda^\star$；
2. **固定簇内的物理×代价双群不变性（理论与数值实现口径一致）**：令 $c_{\max} := \max_{i\in\mathcal{I}_m}(J_i - J_{\min}) > 0$，在归一化代价 $\hat{c}_i := (J_i - J_{\min})/c_{\max} \in [0, 1]$ 上做动态扩界与对数空间二分求得无量纲根 $\hat{\lambda}^\star$ 后令 $\lambda^\star = c_{\max}\hat{\lambda}^\star$。实现中实际目标为 $\operatorname{clip}(\eta_{\text{ess}}|\mathcal{I}_m|,\, 2,\, |\mathcal{I}_m|)$，极差小于 $10^{-13}\max_i|J_i|$ 或最小值并列数达到目标时返回对应均匀权重。在固定非平凡簇、物理缩放群 $G_{\text{phys}} = \mathbb{R}_+^2$ 与良态正仿射代价变换 $\tilde{J}_i = a J_i + b\ (a > 0)$ 下，精确算术满足 $\tilde{\lambda}^\star = a\lambda^\star$ 且 $\tilde{w}_i(\tilde{\lambda}^\star) = w_i(\lambda^\star)$；在 IEEE-754 双精度实现（`scale_free_mppi.py`）中，于跨 $10^{12}$ 尺度缩放及良态仿射变换下，簇内权重与加权动作在数值容差（$< 10^{-10}$）内保持不变，不再出现固定温度上限触顶失真（不含依赖固定代价偏移的可选多模态提取分支）。$\square$

---

**定理 5.1 的实现边界**　令 $n=|\mathcal I_m|$。当 $\lambda$ 从 $0^+$ 增至 $+\infty$，ESS 的极限从精确最小值并列数 $n_{\min}$ 增至 $n$。唯一有限正根要求目标严格落在两者之间。实现会截断目标，按归一化差 $\le 10^{-12}$ 处理近似并列，并对极差 $\le 10^{-13}\max_i|J_i|$ 的整簇返回均匀权重。这些分支不满足一般的有限正根结论。固定簇 $J=(0,1,\ldots,7)$、目标比例 $0.4$，代价乘 $10^{\pm12}$ 均通过数值复核。统一加 $10^{14}$ 后虽仍能区分各代价，整簇却进入近等值分支，最大权重变化 $0.34968$。因此数值不变性仅限分支稳定、根可分辨的良态变换。见[复核日志](p0_review/execution_audit/evidence/ess_check.txt)。

### 5.2 双系统动作核验与跨尺度解析相界
- **策略与证书的分工**　双系统对执行候选做条件式核验，未认证恢复步独立统计。P0-3 主实验单独评测纯 S1，没有在线安全门。

#### 修正的解析临界相界（区分静态精确界与有限时域动态闭合界）
1. **静态障碍直刹临界相界（$v_c^* = 0$，沿前进方向的速度始终非负）**
   对前方无量纲净空 $h_0^*$，令 $\Pi_{\text{eff}} := \Pi_{\Delta t} + \Pi_d$。在等待和采样保持期间，按已知的正向命令队列分段积分饱和一阶执行器，得到位移 $x_{\text{queue}}^*$ 与制动生效时速度 $v_{\text{act}}^*$。未知队列在此标量单调模型下可用满指令 $u_q=+1$ 给出前向上界。函数 <code>static_delayed_stop_distance</code> 实现恒定队列指令情形。随后按式 (2.5) 零指令制动，得到下列含漂移和离散余量的充分条件。
   $$
   \Phi_{\text{stat}} := x_{\text{queue}}^*(v_0^*, \Pi_{\text{eff}}; u_q) + d_{\text{stop}}^*(v_{\text{act}}^*; \Pi_{\text{brk}}, \Pi_{\tau_v}) + \bar{w}_d^*\big(\Pi_{\text{eff}} + T_{\text{stop}}^*(v_{\text{act}}^*)\big) + \frac{1}{2}L_t(\Pi)\,\delta^* \le h_0^*.
   \tag{5.2a}
   $$
   若整个等待期 $0\le v^*(t)\le v_0^*$，可用 $v_0^*\Pi_{\text{eff}}$ 和 $v_0^*$ 分别上界等待位移与制动初速。仅比较起末速度不足以界定中间位移。以 $\mathcal N_{\text{stat}}=\Phi_{\text{stat}}/h_0^*$ 表示该直刹轨迹的净空占用比，严格正余量要求 $\mathcal N_{\text{stat}}<1$。
   若允许反向，须沿队列及后续运动核查最大前向占用和各方向净空。例取 $v_0^*=0.5,\ \Pi_{\rm brk}=1,\ \Pi_{\tau_v}=0.2,\ \Pi_{\rm eff}=1,\ u_q=-1$，无漂移与采样余量。反转前最大前向位移为 $0.125$，现有函数以末端净位移计算得到 $0$。式 (5.2a) 不能直接用于此类队列。
2. **动态迎面/横穿有限时域闭合界（$v_c^* > 0$，修正原式漏算制动期障碍位移的错误）**：
   当匀速（或带共形缓冲）障碍物以无量纲闭合速率 $v_c^* > 0$ 逼近时，障碍物在自车制动全过程仍持续前进，因此**不能**仅用自车总制动距离与初始净空比较，而必须对给定有限检验视界 $H^*$ 与指定控制序列 $u(\cdot)$ 逐时刻累加自车位移 $x_{\text{ego}}^*(t^*; u)$、障碍物接近量 $v_c^* t^*$ 与误差缓冲，取视界内最大闭合量与初始净空比较：
   $$
   \Phi_{\text{dyn}}(H^*; u) := \max_{t^* \in [0, H^*]} \Big(x_{\text{ego}}^*(t^*; u) + v_c^* t^* + r_{\text{conf}}(t^*; a^*) + \Pi_{\text{eff}}(1 + \bar{w}_d^* + v_c^*) + \frac{1}{2}L_t\delta^*\Big) \le h_0^*.
   \tag{5.2b}
   $$
   - 若指定单步直刹在 $[0, H^*]$ 内满足 $\Phi_{\text{dyn}}(H^*; u_{\text{brk}}) \le h_0^*$，则该直刹机动在该视界内安全（若迎面来物永不停止且不让行，则无限时域 $H^*\to\infty$ 下原地刹停必撞，必须依赖横向转向或变道机动）；
   - 当直刹越界但存在多步转向/变速轨迹经完整轨迹核验满足连续时间无碰时，可作为调用多步规划的情形之一；跨平台轨迹相图须明确标注所采用的视界 $H^*$ 与机动族，不将简化直刹/单侧横移界表述为“任何控制器均不可避免碰撞”的普适 HJI 不可行界。
