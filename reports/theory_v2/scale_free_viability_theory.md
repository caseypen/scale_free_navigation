# 跨尺度安全导航的统一物理表征与可证明控制理论（v2 深度版）

> **定位说明（供给周老师汇报 & *Science Robotics* / 顶级子刊理论主轴）**  
> 本稿吸收全部讨论修订，完整回答四个核心问题：  
> 1. **为什么跨尺度是真难题？** —— 跨越 6 mm 液相磁控 $\leftrightarrow$ 0.32 m LIMO $\leftrightarrow$ 0.61 m SCOUT MINI $\leftrightarrow$ 3 m 吨级履带拖拉机（长度 ~500×、质量 ~$10^7\times$）时，系统**根本不量纲相似**（$\Pi_1 \neq \Pi_2$），且面临控制离散 Courant 数 $\Pi_{\Delta t}$、纯输入延迟 $\Pi_d$、时变滑移/粘滞衰减 $\Pi_\eta(t)$、非凸异形与非稳态动态障碍。  
> 2. **为什么不旧、且远超 Girard (2024/2025)？** —— 白金汉 $\Pi$ 只是**第一级约简**（仅消去物理单位，要求 $\Pi_1 = \Pi_2$）；本文真正核心是**第二级约简**——借力非凸多边形多边 CBF 与有限时域共形备份核构造的**动作空间可行性拉回表征（Conformal DCSVF）**，将非相似动力学与非凸形体坍缩至固定零水平集与低维规范流形。  
> 3. **为什么理论够深刻（超越单纯工程补证）？** —— 不仅给出连续时间安全与双群不变性证明，更建立三条非平凡核心理论：**表征分离与泛化维数坍缩定理**、**单步表征充分性与必然失效缺口定理（从第一性原理逼出双系统）**、以及**严格推导的跨尺度解析临界相边界**。  
> 4. **动/静分离与离散分辨率边界如何严谨处理？** —— 显式区分静态窄缝与动态 2D 共形膨胀管（并支持动/静双通道解耦），并通过闭式 Lipschitz 网格证书 + 边界单轨迹精确认证彻底解耦离散颗粒度 $N$ 对连续控制与安全的约束。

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
**(a) 商空间精确等价**：若两套物理系统经 $g_1, g_2 \in G$ 映射到相同无量纲四元组 $(\Pi, \mathcal{F}^*, \mathcal{U}_{\text{kin}}, \mathcal{E}^*)$，则连续时间可行核严格同构，且最优值函数与最优策略严格等变：
$$
V_{\text{phys}}^*(x_0, \mathcal{E}_1) = V^*(g_1\cdot x_0, \mathcal{E}^*; \Pi), \qquad
\pi_{\text{phys}}^*(x, \mathcal{E}_1) = \operatorname{diag}(v_{\max,1}, \omega_{\max,1})\,\pi^*(g_1\cdot x, \mathcal{E}^*; \Pi).
\tag{2.2}
$$

**(b) 数字采样与延迟破缺界**：设离散校验子步长 $\delta^* \in (0, \Pi_{\Delta t}]$，校验时刻 $t_k^* = k\delta^*$，定义总 Hausdorff 速度常数：
$$
L_t(\Pi) := 1 + \bar{w}_d^* + R^* \Pi_{\text{turn}} + \bar{v}_{\text{obs}}^*.
\tag{2.3}
$$
1. **连续时间采样间余量损失界**：对一切 $t^* \in [t_k^*, t_{k+1}^*]$，
   $$
   \min_{t^*\in [t_k^*, t_{k+1}^*]} h^*(t^*) \ge \min\!\big(h^*(t_k^*), h^*(t_{k+1}^*)\big) - \frac{1}{2} L_t(\Pi)\,\delta^*.
   \tag{2.4}
   $$
2. **精确解析制动距离与 ZOH/延迟破缺位移**：从任意 $v_0^* \in [0, 1]$ 施加 $u_v = 0$ 至完全静止，动力学 (1.2) 的精确制动距离为：
   $$
   d_{\text{stop}}^*(v_0^*; \Pi_{\text{brk}}, \Pi_{\tau_v}) = v_0^* \Pi_{\tau_v} + \frac{\big[\max(0,\, v_0^* - \Pi_{\text{brk}}\Pi_{\tau_v})\big]^2}{2\,\Pi_{\text{brk}}}.
   \tag{2.5}
   $$
   相比连续无延迟系统，ZOH 周期 $\Pi_{\Delta t}$ 与延迟 $\Pi_d = d\Pi_{\Delta t}$ 引入的最坏不可逆破缺位移上界为：
   $$
   \Delta d_{\text{break}}(\Pi_{\Delta t}, \Pi_d) \le (\Pi_d + \Pi_{\Delta t})\,(1 + \bar{w}_d^* + \bar{v}_{\text{obs}}^*).
   \tag{2.6}
   $$

#### 逐行证明
- **(a)**：由 (1.2) 的可逆微分同胚与 $\operatorname{sd}(LA, LB) = L\operatorname{sd}(A, B)$ 即得 $h_{\text{phys}}\ge 0 \iff h^*\ge 0$；对目标泛函作时间换元 $t = T t^*$，配合离散强化学习连续折扣 $\gamma(\Delta t^*) = e^{-\beta\Delta t^*}$，在 $\Pi_{\Delta t}\to 0$ 时收敛于同一 HJB 黏性解。
- **(b.1)**：对任意 $r\in\mathcal{F}^*$，世界坐标 $p_r^*(t^*) = p^*(t^*) + R(\theta(t^*))r$ 满足 $\|\dot{p}_r^*\|_2 \le |v^*| + \|w_d^*\|_2 + |\dot{\theta}|\|r\|_2 \le 1 + \bar{w}_d^* + R^*\Pi_{\text{turn}}$；障碍物 Hausdorff 速率 $\le \bar{v}_{\text{obs}}^*$。由有符号距离三角不等式 $|\operatorname{sd}(A_1, B_1)-\operatorname{sd}(A_2, B_2)| \le d_H(A_1, A_2) + d_H(B_1, B_2)$，知 $h^*(t^*)$ 全局 $L_t(\Pi)$-Lipschitz。区间 $[t_k^*, t_{k+1}^*]$ 内任意点到较近端点距离 $\le \delta^*/2$，即得 (2.4)。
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

### 3.2 深刻理论 A：表征复杂度分离与泛化维数坍缩定理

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
且沿切换曲面 $h_0^* = \Pi_{\text{brk}}\Pi_{\tau_v}^2$ 存在二阶导数跳变。当叠加非凸多边形 $V$ 顶点转弯扫掠（耦合 $\Pi_{\text{turn}}, \mathcal{F}^*$）时，安全边界是随 $(p + 2V)$ 维机器人属性强非线性扭曲的曲面。对任何固定 Lipschitz 常数 $L_{\text{net}}$ 的黑盒神经网络 $\pi_\theta(\mathcal{O}^*, \Pi, \mathcal{F}^*)$，只要组合 Holdout 角点处于弱制动/高滞后/大长宽比区使得真实边界曲率与梯度超过 $L_{\text{net}}$，其最坏安全违规风险必存在**严格正下界**（无法仅靠单维边缘覆盖消除）。

#### 定理 3.2（动作空间拉回的本征维数坍缩定理 / Intrinsic Dimension Collapse）
考虑任意尺度 $L > 0$、$p$ 维动力学参数 $\Pi \in \mathcal{P} \subset \mathbb{R}_+^p$ 与任意 $V$ 顶点非凸轮廓 $\mathcal{F}^* \in \mathcal{G}_V$ 的机器人族。经动作空间可行性算子 $\mathcal{T}_{\Pi, \mathcal{F}^*}$ 拉回后：
1. **安全边界的完全参数剥离**：所有非相似机器人与非凸形体的有限时域安全边界被精确映射至紧集 $[-1, 1]^2$ 上的**同一固定零水平集** $\mathcal{U}_{\text{safe}}(\mathbf{F}) = \{u \in [-1, 1]^2 : F_{\text{bak}}(u) \ge 0,\ F_{\text{reach}}(u) > 0\}$；
2. **覆盖数与样本复杂度维数坍缩**：令决策函数类 $\mathcal{H}_{\text{raw}}$ 定义在原始空间 $(\mathcal{O}^*, \Pi, \mathcal{F}^*)$（环境维度 $d_{\text{obs}}$ + 动力学维数 $p$ + 轮廓自由度 $2V$），令规范动作空间上的 Lipschitz 安全选择泛函类 $\mathcal{H}_{\text{DCSVF}}$ 直接作用于 $\mathbf{F}$。则：
   - 原始空间中逼近安全边界的 $\epsilon$-覆盖数对数（度量熵）按 $\log \mathcal{N}(\epsilon, \mathcal{H}_{\text{raw}}) = \Omega\!\big(\epsilon^{-(d_{\text{obs}} + p + 2V)}\big)$ 随动力学参数数 $p$ 与多边形顶点数 $V$ **指数爆炸**；
   - 在 DCSVF 动作空间中，局部安全可行性判定完全由紧方块 $[-1, 1]^2$ 上的有界 Lipschitz 标量场 $B(\cdot)$ 唯一决定（其 Lipschitz 常数由定理 3.4 闭式上界化），度量熵彻底剥离对 $(L, p, V)$ 的依赖，坍缩为 **2D 动作流形常数维**（仅随动作自由度 $d_u = 2$ 或全向 $3$ 缩放）。

> **对离散分辨率 $N$ 的严谨备注**：在离散 $N\times N$ 网格上，若极窄缝对应的安全动作带宽度小于格距 $h_g = \frac{2}{N-1}$，可能出现所有格点均为微负的“亚网格混叠”。由于通道 1、2 存储的是**连续有符号余量（Signed Margin）而非 0/1 掩码**，CNN 仍可沿连续山脊做亚像素回归输出连续实数 $u \in [-1,1]^2$；而安全终审则通过下方定理 3.4 的两级证书将网格分辨率误差彻底剥离！

---

### 3.3 引理 3.3 & 定理 3.4：闭式 Lipschitz 动作单元连续时间安全证书（消灭魔数 `0.055`）

#### 引理 3.3（饱和一阶执行器 ODE 的精确收缩与全时域灵敏度界）
考虑单轴饱和一阶 ODE $\dot{z} = g(z, u) := \operatorname{clip}\!\big(\frac{\eta u - z}{\tau}, -b, a\big)$（$a, b, \tau > 0,\ \eta \in (0, 1],\ |z_0|\le 1$）。两条轨迹 $z_1, z_2$ 同起点 $z_0$，在 $[0, T_H]$ 分别施常值指令 $u_1, u_2 \in [-1, 1]$，在 $[T_H, \infty)$ 同时施零指令 $0$。则：
1. 对一切 $t \in [0, T_H]$，$|z_1(t) - z_2(t)| \le \eta |u_1 - u_2|(1 - e^{-t/\tau})$；
2. 令 $\kappa(a, b, \tau) := \max\!\big(\tau,\ \frac{1}{\min(a, b)}\big)$，对一切 $t \ge 0$，
   $$
   \int_0^t |z_1(s) - z_2(s)|\,ds \le \eta\Big[T_H - \tau\big(1 - e^{-T_H/\tau}\big) + \kappa(a, b, \tau)\big(1 - e^{-T_H/\tau}\big)\Big]\,|u_1 - u_2|.
   \tag{3.7}
   $$

#### 逐行证明（1-Lipschitz + 单调性一步统一全部 9 种饱和分支）
令 $e(t) := z_1(t) - z_2(t)$（$e(0)=0$），在 $e(t)>0$ 处记未饱和斜率 $q_i := (\eta u_i - z_i)/\tau$，则 $q_1 - q_2 = \frac{\eta(u_1-u_2)-e}{\tau}$。
- 若 $q_1 \le q_2$（含一切 $e \ge \eta|u_1-u_2|$），因 $\operatorname{clip}$ 单调不减，有 $D^+ e = g(z_1,u_1)-g(z_2,u_2) \le 0$；
- 若 $q_1 > q_2$，因 $\operatorname{clip}$ 单调不减且 1-Lipschitz，直接得 $D^+ e \le q_1 - q_2 \le \frac{\eta|u_1-u_2|-e}{\tau}$。

综合得 $D^+ e \le \max\!\big(0, \frac{\eta|u_1-u_2|-e}{\tau}\big)$，由比较引理立证 (1)。
证 (2)：保持段 $[0, T_H]$ 直接积分 (1) 得 $\eta[T_H - \tau(1-e^{-T_H/\tau})]|u_1-u_2|$；制动段 $[T_H, \infty)$ 两轨迹均执行 $u=0$，对式 (2.5) 求导得 $\frac{\partial d_{\text{stop}}^+}{\partial z} = \max(\tau, z/b) \le \kappa$、$\frac{\partial d_{\text{stop}}^-}{\partial |z|} \le \kappa$；由 $z\mapsto g(z,0)$ 单调递减及 ODE 比较引理，无论 $z_1(T_H), z_2(T_H)$ 同号或异号，均有 $\int_{T_H}^\infty |z_1-z_2|ds \le \kappa|z_1(T_H)-z_2(T_H)|$。代入 (1) 在 $T_H$ 处的上界相加即证 (3.7)。$\square$

#### 定理 3.4（闭式 Lipschitz 动作单元连续时间安全证书）
定义闭式线/角灵敏度常数：
$$
\begin{aligned}
L_v(\Pi, T_H) &:= \Pi_{\eta_v}\!\left[T_H - \Pi_{\tau_v}\big(1 - e^{-T_H/\Pi_{\tau_v}}\big) + \max\!\left(\Pi_{\tau_v},\, \frac{1}{\min(\Pi_{\text{brk}}, \Pi_{\text{acc}})}\right)\big(1 - e^{-T_H/\Pi_{\tau_v}}\big)\right], \\
M_\theta(\Pi, T_H) &:= \Pi_{\text{turn}}\Pi_{\eta_\omega}\!\left[T_H - \Pi_{\tau_\omega}\big(1 - e^{-T_H/\Pi_{\tau_\omega}}\big) + \max\!\left(\Pi_{\tau_\omega},\, \frac{1}{\Pi_\alpha}\right)\big(1 - e^{-T_H/\Pi_{\tau_\omega}}\big)\right], \\
L_\omega(\Pi, T_H) &:= (T_{\text{end}} + R^*)\, M_\theta(\Pi, T_H).
\end{aligned}
\tag{3.8}
$$
记 $\widehat{B}(u)$ 为按子步长 $\delta^*$ 离散采样算得的备份余量。则：
1. **动作连续性**：对任意 $u^{(1)}, u^{(2)} \in [-1, 1]^2$，$|B(u^{(1)}) - B(u^{(2)})| \le L_v |u_{v,1}-u_{v,2}| + L_\omega |u_{\omega,1}-u_{\omega,2}|$（注：外生漂移 $w_d^*$ 在两轨迹位置差 $p_1^* - p_2^*$ 中**精确抵消**，不放大网格误差！）；
2. **Tier-1 零 Rollout 网格证书**（取代魔数 `0.055`）：令
   $$
   \epsilon_{\text{cert}}(\Pi, T_H, N, \delta^*) := \frac{h_g}{2}\Big(L_v(\Pi, T_H) + L_\omega(\Pi, T_H)\Big) + \frac{1}{2} L_t(\Pi)\,\delta^*, \qquad h_g = \frac{2}{N-1}.
   \tag{3.9}
   $$
   若连续动作 $u$ 的最近格点 $c^*$ 满足 $\widehat{B}(c^*) > \epsilon_{\text{cert}}$，则**无需任何额外轨迹仿真**，$u$ 在连续时间 $[0, T_{\text{end}}]$ 上**严格无碰**；
3. **Tier-2 窄缝单轨迹精确证书（彻底消除分辨率限制）**：若 $0 < \widehat{B}(c^*) \le \epsilon_{\text{cert}}$（落入窄缝边界带），仅对 $u$ 本身补跑 **1 次精确单轨迹校验**，网格误差项 $\frac{h_g}{2}(L_v+L_\omega)$ 精确归零，只需满足
   $$
   \widehat{B}(u) > \frac{1}{2} L_t(\Pi)\,\delta^* \quad (\text{典型值 } < 0.03\,L)
   \tag{3.10}
   $$
   即严格保证连续时间无碰；仅当式 (3.10) 仍不满足时，才唤醒 System-2。

*(证明：同引理 3.3 结合 $\|p_1^*-p_2^*\|_2 \le \int(|v_1^*-v_2^*| + |v_2^*||\theta_1-\theta_2|)ds \le L_v\Delta u_v + T_{\text{end}}M_\theta\Delta u_\omega$ 与轮廓旋转位移 $R^*M_\theta\Delta u_\omega$，叠加定理 1 的采样间损失 $\frac{1}{2}L_t\delta^*$ 即可。$\square$)*

---

### 3.4 深刻理论 B：单步表征充分性与必然失效缺口定理（从第一性原理逼出双系统！）

定义单步常值拉回安全集 $\mathcal{U}_{\text{bak}}^{(1)}(x_0^*) := \{u \in \mathcal{U}_{\text{kin}} : B(u) > 0\}$，以及真实无限时域变控制可行核的首步投影 $\operatorname{Proj}_{u_0}(\mathcal{V}_0(x_0^*))$。

### 定理 3.5（单步可行性表征的严格内逼近、充分性与必然缺口）
1. **严格内逼近（安全无假阳）**：在静态（或共形覆盖动态）环境下，若停稳状态位于安全集内部，则 $\mathcal{U}_{\text{bak}}^{(1)}(x_0^*) \subseteq \operatorname{Proj}_{u_0}(\mathcal{V}_0(x_0^*))$ 恒成立；
2. **局部无损充分条件（Phase I）**：若当前通道满足曲率转角条件 $\Delta\psi_{\text{req}} \le \Pi_{\text{turn}} T_H$ 且存在常值转向弧在 $T_H + T_{\text{stop}}$ 内无碰停稳，则 $\mathcal{U}_{\text{bak}}^{(1)}(x_0^*) \neq \emptyset$，单步表征驱动的 System-1 快策略具备完整局部安全可行性；
3. **必然失效缺口定理（Strict Gap $\implies$ System-2 的数学必然性）**：存在非空几何-动力学相区（例如宽度 $w^* \in (W/L + 2c_{\text{safe}}^*,\ 2R_{\text{arc}}^*)$ 的窄 S 弯、连续反曲通道，或高速垂直切入导致“原地停住会被撞、必须先加速左甩再右拉回正”的动态场景），使得：
   $$
   \mathcal{U}_{\text{bak}}^{(1)}(x_0^*) = \emptyset \qquad \text{但真实多步变控制可行核} \qquad \mathcal{V}_0(x_0^*) \neq \emptyset.
   \tag{3.11}
   $$
   **证明思路（显式构造）**：考虑宽为 $w^*$ 的双障碍 S 型错位通道或高速来车追尾场景：任何单一常值动作 $u=(u_v, u_\omega)$ 保持 $T_H$ 后接零指令刹车，要么曲率不变撞入第二面反向墙，要么停住后在 $T_{\text{hold}}$ 内被来车撞击，故所有常值备份轨迹均违背安全（$\mathcal{U}_{\text{bak}}^{(1)} = \emptyset$）；而两段变控制序列 $U = (u^{(1)}, u^{(2)})$（如先左拐绕过第一柱、再右回正穿过第二柱，或先加速切出车道再并行避让）全程保持 $h^*(t^*) > 0$（$\mathcal{V}_0 \neq \emptyset$）。$\square$

> **科学意义**：定理 3.5 证明了 **System-2 多步同伦规划绝非工程补丁**——它是单步常值表征在强曲率/强动态相区出现严格内逼近缺口时，数学上**不可避免**的补全机制！

---

## §4. 定理 4：在线时变响应辨识 + 2D 场景级共形安全管 $\implies$ 分布无关安全界

### 4.1 在线时变响应辨识（打通泥地滑移、流体变粘度与通信延迟）
待辨识时变参数元组记为 $\psi_k := (\Pi_{\eta_v}, \Pi_{\eta_\omega}, \Pi_{\text{acc}}, \Pi_{\text{brk}}, \Pi_\alpha, \Pi_{\tau_v}, \Pi_{\tau_\omega}, d)$。利用式 (1.2) 线/角通道条件独立性，并行维护多延迟贝叶斯隐马尔可夫网格滤波器：
$$
p_k(\psi) \propto \mathcal{L}\!\big(\xi_{k+1}^* \mid \xi_k^*, u_{k-d}; \psi\big)\cdot\Big[(1 - \rho_{\text{jump}})\, p_{k-1}(\psi) + \rho_{\text{jump}}\, p_0(\psi)\Big]^{\lambda_f},
\tag{4.1}
$$
其中 $\lambda_f \in (0, 1]$ 为指数遗忘因子，$\rho_{\text{jump}} \in (0, 1)$ 为跳变先验底噪，仅当持续激励方差 $\operatorname{Var}_{\psi\sim p_{k-1}}(\hat{\xi}_{k+1}^*(\psi)) \ge \sigma_{\text{pe}}^2$ 时更新；同时由位置残差 $\hat{w}_d^* = \dot{p}_{\text{meas}}^* - v_{\text{meas}}^* e^{i\theta}$ 更新外生漂移界 $\bar{w}_d^*$。由后验提取 $(1 - \delta_\Pi)$ 置信盒 $\mathcal{B}_k = [\underline{\psi}_k, \overline{\psi}_k]$。

#### 引理 4.1（制动轨迹的单调系统序）
对非负初速 $v_0^* \ge 0$ 的制动方程 $\dot{v}^* = f_{\text{brk}}(v^*; \Pi_{\text{brk}}, \Pi_{\tau_v}) := -\min(v^*/\Pi_{\tau_v}, \Pi_{\text{brk}})$，若 $\Pi_{\text{brk}}^{(1)} \le \Pi_{\text{brk}}^{(2)}$ 且 $\Pi_{\tau_v}^{(1)} \ge \Pi_{\tau_v}^{(2)}$，则对一切 $v^*\ge 0$ 有 $f_{\text{brk}}^{(1)} \ge f_{\text{brk}}^{(2)}$。由标量 ODE 比较引理，全程成立 $v^*(t^*;\Pi^{(1)}) \ge v^*(t^*;\Pi^{(2)}) \ge 0 \implies x^*(t^*;\Pi^{(1)}) \ge x^*(t^*;\Pi^{(2)})$。故纯制动段最坏行为由置信盒唯一保守角点 $(\underline{\Pi}_{\text{brk},k}, \overline{\Pi}_{\tau_v,k})$ 严格支配。

### 4.2 无量纲 2D 场景级分裂共形障碍物管
对包含 $n_{\text{cal}}$ 个动态标定场景（第 $j$ 场景含 $M_j$ 个移动障碍物，预测步数 $K = H_{\text{bak}}/\delta^*$）的数据集，定义**场景级联合无量纲非匀速残差分数**：
$$
S_j := \max_{i\in\{1,\dots, M_j\}}\ \max_{1\le m\le K} \frac{\big\|p_{j,i}^*(t_0^* + m\delta^*) - p_{j,i}^*(t_0^*) - m\delta^* v_{j,i}^*(t_0^*)\big\|_2}{\frac{1}{2}\, m\delta^*(m\delta^* + \delta^*)}.
\tag{4.2}
$$
令 $q_{1-\alpha_{\text{obs}}}$ 为 $\{S_j\}$ 的第 $\lceil (n_{\text{cal}}+1)(1-\alpha_{\text{obs}})\rceil$ 阶顺序统计量，定义无量纲 2D 共形膨胀半径（含观测包龄 $a^* \ge 0$）：
$$
r_{\text{conf}}(t^*; a^*) := \frac{1}{2}\, q_{1-\alpha_{\text{obs}}}\,(t^* + a^*)(t^* + a^* + \delta^*).
\tag{4.3}
$$

### 定理 4（端到端分布无关有限样本安全定理）
1. **静态递归可行性**：若初态处于无量纲制动不变集 $\mathcal{S}_B$，且每步仅执行通过定理 3.4 连续时间认证的指令，则对一切 $k\ge 0$ 有 $x_k^* \in \mathcal{S}_B$，永久无碰；
2. **动态非稳态与未知/时变参数下的概率安全界**：设测试动态片段与标定集可交换，且 $\mathbb{P}(\psi^\star \notin \mathcal{B}_k) \le \delta_\Pi$。若执行指令 $u_k$ 在保守参数包络 $\mathcal{B}_k$ 下，针对静态紧集 $\mathcal{O}_{\text{stat}}^* \oplus \mathbb{B}(\frac{1}{2}L_t\delta^*)$ 与动态共形膨胀集 $\mathcal{O}_{\text{dyn},i}^*(t^*) \oplus \mathbb{B}(r_{\text{conf}}(t^*; a^*) + \frac{1}{2}L_t\delta^*)$ 存在至少一条存活备份策略，则无需高斯或匀速假设，在认证时域内严格成立：
   $$
   \mathbb{P}\big(\text{发生碰撞}\big) \le \alpha_{\text{obs}} + \delta_\Pi.
   \tag{4.4}
   $$
*(证明：由分裂共形有限样本覆盖 $\mathbb{P}(S_{\text{test}} > q_{1-\alpha_{\text{obs}}}) \le \alpha_{\text{obs}}$ 与参数置信界 $\mathbb{P}(\psi^\star \notin \mathcal{B}_k) \le \delta_\Pi$，应用 Union Bound 立证。$\square$)*

---

## §5. 定理 5：双群不变同伦 Belief-MPPI、物理引导学习与严格解析相边界

### 5.1 双群尺度不变同伦 Belief-MPPI
设无碰轨迹集 $\mathcal{I}_{\text{safe}}$，围绕最低代价安全轨迹 $U^\star$ 取同伦球 $\mathcal{I}_m := \{i\in\mathcal{I}_{\text{safe}} : d_{\text{hom}}(U^{(i)}, U^\star) \le \rho_{\text{hom}}\}$，记 $J_{\min} := \min_{j\in\mathcal{I}_m} J_j$，$n_{\min} := |\{i\in\mathcal{I}_m : J_i = J_{\min}\}|$。定义 Boltzmann 权重与有效样本量：
$$
w_i(\lambda) := \frac{\exp(-(J_i - J_{\min})/\lambda)}{\sum_{j\in\mathcal{I}_m}\exp(-(J_j - J_{\min})/\lambda)}, \qquad
\operatorname{ESS}(\lambda) := \frac{1}{\sum_{i\in\mathcal{I}_m} w_i(\lambda)^2}.
\tag{5.1}
$$

#### 定理 5.1（单调存在唯一性、物理×代价双群不变性与 Belief 参数化采样）
若 $\mathcal{I}_m$ 中代价不全相等，给定目标 $\eta_{\text{ess}} \in (n_{\min}/|\mathcal{I}_m|, 1)$：
1. **严格单调与唯一根**：令 $\beta = 1/\lambda, c_i = J_i - J_{\min}, S(\beta) = \sum w_i^2$，则 $\frac{dS}{d\beta} = -2\operatorname{Cov}_p(w, c)$（$p_i = w_i$）。因 $w_i$ 关于 $c_i$ 严格递减，由**切比雪夫和不等式**严格有 $\operatorname{Cov}_p(w, c) < 0 \implies \frac{d\,\operatorname{ESS}}{d\lambda} > 0$，二分法指数收敛至唯一根 $\lambda^\star$；
2. **双群严格不变**：在物理缩放群 $G_{\text{phys}} = \mathbb{R}_+^2$ 与代价正仿射群 $G_{\text{cost}}$（$\tilde{J}_i = aJ_i + b,\ a>0$）作用下，$\tilde{\lambda}^\star = a\lambda^\star$，最优权重 $\tilde{w}_i(\tilde{\lambda}^\star) \equiv w_i(\lambda^\star)$ 逐比特不变；
3. **Belief-Space 参数化采样**：System-2 从在线后验 $p_t(\psi)$ 抽样参数 $\psi^{(i)}$ 评估期望代价，并以置信盒 $\mathcal{B}_t$ 保守包络 + 2D 共形管判定 $\mathcal{I}_{\text{safe}}$，同时保有双群不变性与定理 4 安全界。$\square$

---

### 5.2 安全保持型双系统元控制 & 严格解析跨尺度相边界
- **System-1 通用自适应策略（借鉴 SuperMimic 物理引导哲学）**：以共形 DCSVF $\mathbf{F}$ 与 $\text{aux}$ 为统一表征，通过**专家热启动 + 连续时间折扣（$\gamma = e^{-\beta\Delta t^*}$）时变响应/延迟域随机化 RL**（或可微连续备份梯度 $\nabla_u B(u_\theta)$ 引导）训练，获得长时域、抗滑移/延迟漂移的自适应能力；
- **安全保持性**：因定理 3.4 与定理 4 的物理证书门始终持有绝对否决权，无论 $\pi_\theta$ 存在何种神经网络近似误差，闭环碰撞概率恒 $\le \alpha_{\text{obs}} + \delta_\Pi$。

#### 严格推导的解析临界相边界（替代启发式指标，用于 *Science Robotics* 4 平台数据坍缩相图）
考虑标准动力学冲突基准（前方无量纲净空 $h_0^*$、动态障碍物以无量纲闭合速率 $v_c^* \ge 0$ 逼近、延迟+ZOH 破缺时间 $\Pi_{\text{eff}} := \Pi_{\Delta t} + \Pi_d$）：
1. **Phase I / II 临界相界（单步安全制动存活边界）**：单步常值策略存在制动退路的**充要解析条件**为制动停稳全位移（含延迟破缺、共形膨胀与采样间损失）小于可用净空：
   $$
   \Phi_{\text{I/II}} := d_{\text{stop}}^*(v^*; \Pi_{\text{brk}}, \Pi_{\tau_v}) + \Pi_{\text{eff}}(1 + \bar{w}_d^* + v_c^*) + r_{\text{conf}}(T_{\text{stop}}; a^*) + \frac{1}{2}L_t\delta^* = h_0^*.
   \tag{5.2}
   $$
   定义精确无量纲临界相数 $\mathcal{N}_{\text{viab}} := \Phi_{\text{I/II}} / h_0^*$：
   - **$\mathcal{N}_{\text{viab}} < 1$（Phase I）**：单步制动安全集非空，System-1 可凭 Lipschitz 网格/单轨迹证书直接放行；
2. **Phase II / III 临界相界（多步转向逃生极限 / HJI 物理不可行界）**：当 $\mathcal{N}_{\text{viab}} \ge 1$（直刹必撞）时，机器人唯一生路是在延迟 $\Pi_{\text{eff}}$ 之后以最大允许转向率 $\Pi_{\text{turn}}\Pi_{\eta_\omega}$ 与制动协同侧移绕过障碍物半宽 $w_{\text{obs}}^* + \frac{W}{2L}$。记障碍物碰撞前剩余时间 $t_{\text{ttc}}^* := h_0^* / (v^* + v_c^* + \bar{w}_d^*)$，最大可达成横向躲避位移为 $\Delta y_{\max}^*(t_{\text{ttc}}^* - \Pi_{\text{eff}};\ \Pi_{\text{turn}}, \Pi_\alpha, \Pi_{\tau_\omega}, \Pi_{\eta_\omega})$。于是：
   - **Phase II（$\mathcal{N}_{\text{viab}} \ge 1$ 且 $\Delta y_{\max}^* > w_{\text{obs}}^* + \frac{W}{2L} + r_{\text{conf}}$）**：单步直刹必撞、但多步同伦转向可活 $\implies$ **数学上必然唤醒 System-2**；
   - **Phase III（$\mathcal{N}_{\text{viab}} \ge 1$ 且 $\Delta y_{\max}^* \le w_{\text{obs}}^* + \frac{W}{2L} + r_{\text{conf}}$）**：越出物理可行核，任何控制器均不可避免碰撞。

横跨 6 mm 磁控微机器人、0.32 m LIMO、0.61 m SCOUT MINI 到 3 m 履带拖拉机的 4 平台实测轨迹点，均可无参数地精确投射到上述 $(\mathcal{N}_{\text{viab}},\ \Delta y_{\max}^*/w_{\text{req}}^*)$ 二维解析相图上，直接验证跨 7 个数量级质量的普适数据坍缩！
