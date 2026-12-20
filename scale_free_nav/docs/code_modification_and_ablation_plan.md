# 代码修改意见 & 动/静障碍物与分辨率消融实验设计

> **目标**：将 [scale_free_viability_theory.md](file:///Users/peng/scale_free_navigation/scale_free_nav/docs/scale_free_viability_theory.md) 中的核心理论升级精确落回 `scale_free_nav` 代码库，保持对旧 `4×11×11` 权重的 **100% 向后兼容**，并设计一组零废话、直接能放进顶刊主文/补充材料的 **动/静障碍物分离 + 动作网格分辨率 + 闭式 Lipschitz 证书** 消融实验方案。

---

## 一、精准代码修改清单（按文件定位到行号）

### 修改 1：`representation.py` —— 统一动/静共形备份场、支持 5 通道解耦、支持可变分辨率与阿克曼掩码
**目标文件**：[representation.py](file:///Users/peng/scale_free_navigation/scale_free_nav/representation.py)

1. **升级 `viability_field` 函数签名**（[L183-L200](file:///Users/peng/scale_free_navigation/scale_free_nav/representation.py#L183-L200)），新增向后兼容的可选参数（默认值严格保持原行为不变！）：
   ```python
   def viability_field(
       drive: DimensionlessDrive,
       footprint: PolygonFootprint,
       observation: Observation,
       *,
       grid_size: int = 11,
       wheel_coupled: bool = False,
       ackermann_kappa: float | None = None,      # 新增：阿克曼曲率数 Pi_kappa (|u_w| <= kappa*|u_v|)
       horizon: float = 0.8,
       steps_per_phase: int = 4,
       stop_tolerance: float = 0.01,
       cbf_rate: float = 1.0,
       reachability_decay: float = 1.0,
       clearance_scale: float = 0.15,
       backup_observation: Observation | None = None,
       backup_model: str = "full",
       terminal_hold: float = 0.0,
       min_linear_command: float = -1.0,
       # --- 新增：动/静分离与 2D 无量纲共形管 ---
       dyn_speed_thresh: float = 0.06,            # 与 scale_free_mppi.py 对齐
       dyn_const_buffer: float = 0.0,             # 消融 D2：仅动态障碍物常值裕度
       dyn_conformal_q: float = 0.0,              # 消融 D3/D4：2D 共形分位数 q_{1-alpha}
       obs_packet_age: float = 0.0,               # 观测包龄 a*
       dt_ref_star: float = 0.15,                 # 共形公式中的步长 delta*
       split_static_dynamic: bool = False,        # 消融 D4：True 时输出 5 通道 (附加动态独立备份通道)
       # --- 新增：滑移/粘滞响应增益 ---
       vel_gain: tuple[float, float] = (1.0, 1.0),  # (Pi_eta_v, Pi_eta_w)
   ) -> FieldResult:
   ```
2. **通道 0 滑移对齐 + 阿克曼掩码**（[L222-L234](file:///Users/peng/scale_free_navigation/scale_free_nav/representation.py#L222-L234)）：
   - 当 `ackermann_kappa is not None` 时：`feasible &= (np.abs(commands[:, 1]) <= ackermann_kappa * np.abs(commands[:, 0]) + 1e-12)`；
   - 将 `change = commands - observation.velocity` 升级为 `change = commands * np.asarray(vel_gain) - observation.velocity`（理想时 `vel_gain=(1, 1)` 完全等价）。
3. **通道 2 动/静分离 + 随时间二次增长的 2D 共形半径**（[L255-L276](file:///Users/peng/scale_free_navigation/scale_free_nav/representation.py#L255-L276)）：
   - 判定移动障碍点掩码：
     ```python
     obs_spd = np.linalg.norm(backup_obstacles.obstacle_velocity, axis=-1)
     is_dyn = (obs_spd >= dyn_speed_thresh)
     if backup_obstacles.obstacle_accel is not None:
         is_dyn = is_dyn | (backup_obstacles.obstacle_accel > 0.0)
     ```
   - 计算随时间子步 $t_m^*$ 变化的每点动态膨胀半径（**静态点严格为 0**！）：
     ```python
     t_eff = times[..., None] + obs_packet_age  # shape (S, N_cmd, 1)
     r_conf = 0.5 * dyn_conformal_q * t_eff * (t_eff + dt_ref_star)
     dyn_pad = np.where(is_dyn[None, None, :], dyn_const_buffer + r_conf, 0.0)
     margins = distance - backup_obstacles.safety_clearance - dyn_pad
     ```
   - 分别聚合：`backup_clearance = np.min(margins, axis=(0, 2))`；若 `split_static_dynamic=True`，额外计算仅动态点的 `backup_dyn`（无动态点时设为 `np.inf`，经 `tanh` 饱和为 `+1.0`），作为第 5 通道拼到 `channels` 末尾（保持索引 `0..3` 原序完全不变！）。
4. **新增解析 Lipschitz 连续时间安全门槛函数**（直接放进 `representation.py` 供 `field_policy.py` 与 `vor_network.py` 共用）：
   ```python
   def lipschitz_cert_margin(
       drive: DimensionlessDrive,
       footprint: PolygonFootprint,
       *,
       grid_size: int = 11,
       horizon: float = 0.8,
       stop_time_est: float = 0.6,
       dt_sub: float = 0.05,
       max_obs_speed: float = 0.0,
       max_drift: float = 0.0,
       vel_gain: tuple[float, float] = (1.0, 1.0),
   ) -> tuple[float, float]:
       """Return (tier1_grid_eps, tier2_single_rollout_eps) from Theorem 3.4."""
       # 严格实现理论稿式 (2.3), (3.8), (3.9), (3.10)
   ```

---

### 修改 2：`rect_kernels.cpp` & `native.py` —— 让 C++ 核原生支持高分辨率（$N=15, 21$）与动态共形膨胀
**目标文件**：[rect_kernels.cpp](file:///Users/peng/scale_free_navigation/scale_free_nav/rect_kernels.cpp#L87-L102)、[native.py](file:///Users/peng/scale_free_navigation/scale_free_nav/native.py#L94-L115)

- **现状瓶颈**：目前 `sfn_field` 仅接收 5 列 `rays = (x, y, vx, vy, clearance)`，不区分动态点和随时间增长的 `r_conf(t)`；当开启 `dyn_conformal_q > 0` 或 `split_static_dynamic=True` 时，如果退回纯 Python，`N=21`（441 格点）的延迟会明显拉长，导致分辨率消融里的**耗时对比失真**！
- **最小改动（~15 行 C++）**：
  - 将 `rays` 扩展为 6 列 `(x, y, vx, vy, clearance, is_dyn_flag)`，并向 `sfn_field` 额外传入 4 个标量 `(dyn_const_buffer, dyn_conformal_q, obs_packet_age, dt_ref_star)` 和可选第二个输出数组 `out_dyn`；
  - 在内层循环（`rect_kernels.cpp:96`）加两行零分配浮点运算：
    ```cpp
    double pad = b[4];
    if (b[5] > 0.5) {
        const double te = t + obs_age;
        pad += dyn_const + 0.5 * conf_q * te * (te + dt_ref);
    }
    ```
  - **收益**：`N = 7, 11, 15, 21` 全在同一个 C++17 单核基准下跑，延迟对比 **100% 公平、亚毫秒级**！

---

### 修改 3：`flow_policy.py` & `barn_env.py` & `irsim_env.py` —— 解除 `4×11×11` 硬编码
**目标文件**：[flow_policy.py](file:///Users/peng/scale_free_navigation/scale_free_nav/flow_policy.py#L54-L90)、[barn_env.py](file:///Users/peng/scale_free_navigation/scale_free_nav/envs/barn_env.py#L214)、[irsim_env.py](file:///Users/peng/scale_free_navigation/scale_free_nav/envs/irsim_env.py#L177)

1. **`DCSVFCondEncoder`（[flow_policy.py](file:///Users/peng/scale_free_navigation/scale_free_nav/flow_policy.py#L80-L89)）**：
   - 新增参数 `field_channels: int = 4`、`grid_size: int = 11`（写入 `DCSVFFlowPolicy.save()` 的 `kwargs`，旧模型无该字段时自动回退 `(4, 11)`，**100% 兼容现有权重**）；
   - 将写死的 `nn.Conv2d(4, 16, ...)` 和 `nn.Linear(32 * 7 * 7, 128)` 替换为：
     - **方案 A（推荐，分辨率消融最公平！）**：`Conv2d(field_channels, 16, 3, padding=1)` $\to$ `Conv2d(16, 32, 3, padding=1)` $\to$ `nn.AdaptiveAvgPool2d((7, 7))` $\to$ `Flatten` $\to$ `Linear(32 * 7 * 7, 128)`。  
       **优点**：无论 $N=7, 11, 15, 21$，全连接层参数量**完全相同**，排除“大网格只是因为参数变多才涨点”的审稿人质疑！
     - *(注意：为了兼容已训练好的旧 `v4` 权重，只有当 `grid_size != 11 or field_channels != 4` 时才启用 `padding=1 + AdaptiveAvgPool2d`，默认 `(4, 11)` 保持原卷积层结构不变。)*
2. **环境观察空间**：将 [barn_env.py](file:///Users/peng/scale_free_navigation/scale_free_nav/envs/barn_env.py#L214)、[irsim_env.py](file:///Users/peng/scale_free_navigation/scale_free_nav/envs/irsim_env.py#L177) 和 [study/ablation.py](file:///Users/peng/scale_free_navigation/scale_free_nav/study/ablation.py#L19) 中的 `(4, 11, 11)` / `121` 改为由 `self.field_channels, self.grid_size` 动态决定。

---

### 修改 4：`field_policy.py` & `vor_network.py` & `scale_free_mppi.py` —— 统一两级 Lipschitz 证书门 + 对齐 S1/S2 共形分位数
**目标文件**：[field_policy.py](file:///Users/peng/scale_free_navigation/scale_free_nav/study/field_policy.py#L40-L50)、[vor_network.py](file:///Users/peng/scale_free_navigation/scale_free_nav/study/vor_network.py#L448-L558)、[scale_free_mppi.py](file:///Users/peng/scale_free_navigation/scale_free_nav/scale_free_mppi.py#L253-L289)

1. **在 `field_policy.py` 中新增 `accepts_certified(...)`（保留原 `accepts(margin=0.055)` 作消融对照！）**：
   - **Tier-1**：查动作 $u$ 的最近格点原始余量 $\widehat{B}(c^*) = c_0 \operatorname{arctanh}(F_{\text{bak}}(c^*))$，若 $> \epsilon_{\text{cert}}(\Pi, N, \delta^*)$ 则**零 rollout 直接放行**；
   - **Tier-2**：若 $0 < \widehat{B}(c^*) \le \epsilon_{\text{cert}}$，对 $u$ 本身调用 1 次精确连续检查 `certify_sequence`（含动/静共形膨胀），若 $\widehat{B}(u) > \frac{1}{2}L_t(\Pi)\delta^*$ 则放行，否则唤醒 System-2。
2. **在 `scale_free_mppi.py` 中接入同一个 `dyn_conformal_q`**：
   - 将 `_dynamic_ray_inflation` 中零散的经验参数 `dyn_buffer_L=0.19, dyn_accel_coeff=0.07` 与标定得到的单一共形分位数 `dyn_conformal_q` 打通（旧模式设为默认回退），使 **S1 表征、安全门、S2 MPPI 共用完全同源的共形安全定义**。

---

## 二、动/静障碍物分离消融实验设计（直接验证你的实验发现 + 证明共形管优于常值调参！）

### 1. 五组严格对照实验（固定同一套测试场景种子与评估器）

| 组别 ID | 静态障碍物余量 | 动态障碍物余量（S1 表征 & S2 共用） | 表征通道 | 要证明的核心科学结论 |
| :--- | :--- | :--- | :---: | :--- |
| **D0（当前基准）** | $c_{\text{safe}}^* = 0.025$ | 仅 $c_{\text{safe}}^* = 0.025$（无额外动态裕度） | 4ch | 动态急切入/变向场景下碰撞率高、S1 过度乐观频繁撞车或反复惊动 S2 |
| **D1（全局放大 — 负对照）** | $c_{\text{safe}}^* + 0.15$ | $c_{\text{safe}}^* + 0.15$（动静一刀切放大） | 4ch | **关键反证**：虽然动态碰撞略降，但静态窄道（`right_angle`, `barn_static`, `vessel/maze`）被堵死，超时率暴增！ |
| **D2（仅动态常值裕度）** | $c_{\text{safe}}^* = 0.025$ | $c_{\text{safe}}^* + \Delta_{\text{dyn}}$（$\Delta_{\text{dyn}} \in \{0.08, 0.15, 0.22\}$ 扫参） | 4ch | 验证你的经验发现“只加大动态余量有效”，同时暴露**常值裕度缺陷**：对匀速慢障碍过保守，对加速/延迟障碍仍漏撞 |
| **D3（2D 无量纲共形管 — 本文主方法）** | $c_{\text{safe}}^* = 0.025$ | $c_{\text{safe}}^* + \frac{1}{2}q_{1-\alpha}(t^*+a^*)(t^*+a^*+\delta^*)$（$\alpha \in \{0.10, 0.05\}$） | 4ch | 零手工魔数；静态窄道 0 损失，动态非匀速/延迟/丢包场景碰撞率断崖下降，且实测违约率严格落在理论界 $\le \alpha_{\text{obs}}$ 内！ |
| **D4（D3 + 动/静 5 通道解耦）** | $c_{\text{safe}}^* = 0.025$ | 同 D3，并在第 5 通道显式分离动态备份场 $F_{\text{bak}}^{\text{dyn}}$ | **5ch** | 验证消除 $\min$-身份丢失后，神经网络在**混合动静窄通道**（`dyna_barn_mixed`, `gate_bend`, `gate_slalom`）中能否更早让行/减少 S2 触发率与通行时间 |

### 2. 必须覆盖的 4 类分组评测集（防止只看平均数掩盖权衡！）
1. **极窄纯静态组**：IR-SIM `right_angle`, `braking_turn`, `barn_static` + MagRobot `vessel_subgoal`, `maze_subgoal`（专门检验 D1 堵死、D3/D4 零退化）；
2. **匀速 & 非匀速动态切入组**：IR-SIM `fast_cut_in`, `dyna_barn` + [traffic.py](file:///Users/peng/scale_free_navigation/scale_free_nav/study/traffic.py) 里的 5 种非匀速脚本（`steady / rush / pause / return / feint`）；
3. **混合动静窄道组（最能拉开 D4 差距）**：`dyna_barn_mixed`, `gate_bend`, `gate_slalom`, `gate_split` + MagRobot `dynamic_1x_scandiff`（真实两帧差分测速噪声！）；
4. **观测延迟 & 丢包组**：[sensing.py](file:///Users/peng/scale_free_navigation/scale_free_nav/study/sensing.py) 的 `degraded / repaired`（20% 丢包 + 噪声 + 包龄 $a^* > 0$）。

### 3. 核心报告指标（全部走 [statistics.py](file:///Users/peng/scale_free_navigation/scale_free_nav/study/statistics.py) 成对聚类 Bootstrap 95% CI）
- **成功率（SR）**、**连续时间扫掠碰撞率（`swept_free` 违约率，来自 [clearance.py](file:///Users/peng/scale_free_navigation/scale_free_nav/study/clearance.py)！）**、**超时率（TO）**；
- **纯静态 vs. 纯动态分项碰撞率**（`impact == "static"` vs `"moving"`）；
- **System-2 触发率**、**平均通行无量纲时间 `time_star`**、**单步 P50/P95 耗时（ms）**。

---

## 三、动作网格分辨率消融实验设计（彻底回应你和审稿人对 `11 × 11` 的怀疑！）

为彻底区分“**网格分辨率对安全门的影响**”和“**网格分辨率对神经网络策略的影响**”，设计**两阶段递进消融**（第一阶段**零重训**，10 分钟就能出结果；第二阶段重训对照）：

### 阶段 A：零重训消融（先跑！直接检验解析场 + 闭式 Lipschitz 证书对 $N$ 的敏感度）
测试分辨率 $N \in \{7,\ 11,\ 15,\ 21\}$（对应格距 $h_g \in \{0.333,\ 0.200,\ 0.143,\ 0.100\}$），在两组控制器上跑：
1. **免训练解析策略 `field` & `field_gate`**：直接暴露粗网格 `N=7` 和 `N=11` 在极窄静态门（如 `half_width_range = (0.36, 0.40)`）与高转向数 $\Pi_{\text{turn}} \in [2.5, 3.6]$ 下的混叠掉点，量化 $N=11 \to 15 \to 21$ 的增益与耗时曲线；
2. **安全门对比（固定同一个训练好的策略，对比 3 种门控）**：
   - `Magic-0.055`（原启发式门控）：统计是否存在“门控放行但 `SweepLog` 查出连续时间擦撞”的**假安全放行率（False-Accept Rate）**！
   - `Tier-1 Only`（仅式 3.9 零 rollout 粗网格证书）：验证 $N$ 从 $7 \to 11 \to 15 \to 21$ 时，$\epsilon_{\text{cert}}$ 单调收缩，S2 触发率单调下降，且**假安全放行率严格为 0**！
   - `Tier-1 + Tier-2`（式 3.9 + 式 3.10 窄缝单轨迹校验）：证明即使表征用轻量的 `N=11` 或 `N=15`，加入 Tier-2 后**安全率与 `N=21` 持平、假安全放行率为 0，同时总延迟大幅低于纯 `N=21` 或纯 `cold` MPPI**！

### 阶段 B：端到端策略训练分辨率消融（匹配参数量 `AdaptiveAvgPool2d`！）
在完全相同的训练数据、种子与参数量下，训练 4 个独立模型 + 1 个连续基准对照：

| 组别 ID | 表征分辨率 / 形态 | 格距 $h_g$ | 单帧场生成耗时（C++ 目标） | 重点检验问题 |
| :--- | :--- | :---: | :---: | :--- |
| **R-V1** | 连续无网格 V1 `point_features`（PointNet/Attn） | 连续 ($0$) | ~0.1 ms | 验证“连续但缺弯曲备份”在组合 Holdout 上为何不如动作场 |
| **R7** | 动作场 `7 × 7` | $0.333$ | ~0.15 ms | 下界对照组：验证过粗网格在窄缝与高 $\Pi_{\text{turn}}$ 下严重混叠 |
| **R11** | 动作场 `11 × 11`（当前默认） | $0.200$ | ~0.35 ms | 验证连续有符号山脊 + 连续输出能做到多高；检查窄缝是否仍有瓶颈 |
| **R15** | 动作场 `15 × 15` | $0.143$ | ~0.65 ms | **候选新默认**：格距缩 29%，耗时仍 <1 ms，看窄缝 S1 成功率与 S2 触发率是否显著改善 |
| **R21** | 动作场 `21 × 21` | $0.100$ | ~1.3 ms | 高分辨率上界：检验收益是否饱和（找到精度-延迟 Pareto 拐点！） |
| **R11-Zoom** *(可选加分)* | 全局 `11 × 11` + 以 $\xi_0^*$ 为中心的局部 `11 × 11`（半宽 $0.4$，局部格距 $0.08$） | $0.20 / 0.08$ | ~0.70 ms | 若 `R21` 显著赢过 `R11`，验证双尺度 Zoom-in 能否以一半算力拿到接近 `R21` 的窄缝精度！ |

### 关键压测维度（必须单列，否则普通开阔场景看不出分辨率差异！）
1. **窄缝极限压测**：将走廊余宽压到 $W/L + [0.10, 0.25]$（强迫可行动作带宽度 $< 0.20$）；
2. **高转向数 $\Pi_{\text{turn}} \in [2.5, 3.6]$ + 非凸 T/F 形压测**（角速度微调一点就甩尾撞墙，最考验分辨率）；
3. **纯 S1（关掉 System-2）单独汇报 + 完整双系统汇报**（**极其重要！** 如果只报带 System-2 兜底的最终 SR，System-2 会把 `R7` 和 `R11` 的分辨率差距全部掩盖掉！必须同时报 **Pure-S1 SR / CR** 和 **Dual-System S2-Trigger-Rate / P95-Latency**，才能一眼看出分辨率的真实作用！）。

---

## 四、推荐执行顺序（最省算力、最快出结论）

1. **Step 1（半天）**：先改 [representation.py](file:///Users/peng/scale_free_navigation/scale_free_nav/representation.py)、[rect_kernels.cpp](file:///Users/peng/scale_free_navigation/scale_free_nav/rect_kernels.cpp)、[native.py](file:///Users/peng/scale_free_navigation/scale_free_nav/native.py) 和 [field_policy.py](file:///Users/peng/scale_free_navigation/scale_free_nav/study/field_policy.py)，**零重训先跑完“阶段 A 分辨率 + Lipschitz 证书门”和“D0–D3 在 `field_gate` / `cold` MPPI 上的动静消融”**；
2. **Step 2（1–2 天）**：根据 Step 1 的拐点结果，锁定最优动态共形参数 $q_{1-\alpha}$ 与候选分辨率（大概率在 `11` vs `15` 之间），再改 [flow_policy.py](file:///Users/peng/scale_free_navigation/scale_free_nav/flow_policy.py) 跑 **阶段 B（R7/R11/R15/R21）** 和 **D3 vs D4（4ch vs 5ch 动静解耦）** 的端到端训练消融；
3. **Step 3**：把最终胜出的配置（统一表征通道数 + 分辨率 + 共形 $q$ + Lipschitz 证书门）作为**唯一冻结模型**，进入四台真机（6 mm 磁控 / LIMO / SCOUT MINI / 履带拖拉机）零样本部署！
