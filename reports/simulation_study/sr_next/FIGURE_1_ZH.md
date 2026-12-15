# 面向 *Science Robotics* 投稿的核心叙事与四张主图说明

## 一、论文主线定位与排版策略

**核心科学命题**：在机器人尺度跨越近三个数量级（`3 mm → 2.4 m`）、动力学响应相差数百倍、感知与执行链路存在异步滞后的真实复杂环境中，传统“按平台分别建模/调参/重训”的导航范式难以泛化；而将**无量纲控制空间制动可行性场（DCSVF）**与**零地图局部可见前沿测地引导（VFG）**相结合，只需**一份冻结的 2.2 MB 神经动作场策略**，即可在三类完全异构的物理仿真器上以 **4.6 ms 单核 CPU 实时速率**全面超越强规划与强学习基线，并揭示出能够跨 100× 体长与 450× 速度**零样本互测失效边界的普适 Buckingham-$\Pi$ 标度律**。

**审稿友好型叙事分工（将“踩坑与边界教训”精炼放进 Methods / Discussion，保持正稿实验清晰犀利）：**
- **正文 Results（四张主图）**：聚焦四大决定性证据——(1) 一份冻结 2.2 MB 模型横扫三平台 + 单核 Pareto 最优 + 同场非凸脱困轨迹；(2) 控制空间制动通道的因果消融（+64.5 / +73.3 pp）与 12 方法完整阶梯消融；(3) 三大跨平台基准全量 SOTA 压制（IR-SIM 8 赛道 + 6 mm 磁机器人零样本 + Jackal DynaBARN-15 严格纯当前速度）；(4) 异步实机在线辨识与 Scout ↔ 磁机器人 100× 跨平台失效边界坍缩。
- **Methods / Discussion / Supplementary**：简明交代三项工程与机理边界（不干扰主结果冲击力）：① `fast_cut_in` 极弱制动下 $\Delta d^* < 0$ 与 DynaBARN `World 46` 的物理/不可观测极限；② 磁机器人 `9.0 mm` 拥挤动态场几何渗流与两帧 `scan_arc` 估速噪声特征；③ 确定性门控（`DCSVF-VFG`）与轻量时序记忆（`VFG-GRU`）在结构化赛道 vs 高噪人群中的互补适用域，以及严格安全围栏与硬件急停职责划分。

---

## 二、四张发表级矢量主图总览（均已输出 PDF / SVG / 300 DPI PNG）

### 图 1：一份冻结 2.2 MB 模型跨三尺度统治力、单核 Pareto 前沿与同场非凸脱困
- 矢量文件：[fig1_hero_unified.pdf](figures/fig1_hero_unified.pdf) ｜ [fig1_hero_unified.svg](figures/fig1_hero_unified.svg) ｜ [fig1_hero_unified.png](figures/fig1_hero_unified.png)
- **图注要点**：
  - **Panel a**：同一份冻结 2.2 MB `DCSVF-VFG` 在 IR-SIM 复杂弯道（`95.1%`，CR `0.9%`）、6 mm 磁机器人零样本 5 任务（`87.4%`；官方 `orig100` 达 `98.7% / 0% CR`）与官方 Jackal DynaBARN-15 严格纯当前速度（`90.2%` 严格 / `91.1%` 无碰撞 / 全场最低 `8.9%` 碰撞率）三平台上的跨尺度统治表现。
  - **Panel b**：严格隔离单核 CPU（`taskset -c 4`）的耗时-精度 Pareto 前沿。`DCSVF-VFG`（`4.63 ms` 均值 / `9.20 ms` p95，**0% 违约**）稳居左上绝对优势角，以不到一半的延迟超越 `Prior Hybrid v4`（`10.77 / 17.78 ms`）**+19.2 pp**；纯神经 `VFG-S1 Only`（`2.09 ms`，478 Hz）单靠前馈已击败 100% 运行的 `Cold MPPI 320×2` 与 `Prior Hybrid v4`。
  - **Panel c**：锁定场景 `gate_bend (seed 920000)` 的同场轨迹回放。`Cold MPPI 320×2`（红色虚线）被欧氏梯度吸入横穿侧道死胡同；`DCSVF-VFG`（深蓝实线）仅凭局部 32 射线 LiDAR 在路口短暂触发 C++ 测地 S2（橙色点），一次丝滑绕过直角墙安全抵达目标。

### 图 2：控制空间制动表征的因果证明与 12 方法完整组件消融阶梯
- 矢量文件：[fig2_mechanistic_ablations.pdf](figures/fig2_mechanistic_ablations.pdf) ｜ [fig2_mechanistic_ablations.svg](figures/fig2_mechanistic_ablations.svg) ｜ [fig2_mechanistic_ablations.png](figures/fig2_mechanistic_ablations.png)
- **图注要点**：
  - **Panel a**：等参数预算机制消融直接证明控制空间制动可行性通道（`backup_clearance`）的因果核心地位——仅移除该单一通道，纯 System-1 在快速横穿与复杂弯道上分别暴跌 **-73.3 pp** 与 **-64.5 pp**，且显著落后于同门控条件下的原始极坐标 CNN。
  - **Panel b**：锁定 432 局复杂弯道上 12 组完整基线与组件消融阶梯（附 95% 聚类置信区间与步数加权 S2 触发率），清晰剥离每一模块净贡献：`Polar-CNN S1 (29.2%)` → `DWA (47.0%)` → `Cold 320×2 (66.2%)` → `Hybrid v4 (75.9%)` → `VFG-S1 Only (81.1%, 0% S2)` → `VFG-NoGuide (83.6%)` → `VFG-GRU VoR (89.7%)` → **`DCSVF-VFG (95.1%, S2 40%)`**。

### 图 3：三大异构仿真平台全量 SOTA 对比（局部 LiDAR 8 赛道 / 6 mm 磁机器人 / Jackal DynaBARN-15）
- 矢量文件：[fig3_cross_platform_sota.pdf](figures/fig3_cross_platform_sota.pdf) ｜ [fig3_cross_platform_sota.svg](figures/fig3_cross_platform_sota.svg) ｜ [fig3_cross_platform_sota.png](figures/fig3_cross_platform_sota.png)
- **图注要点**：
  - **Panel a**：IR-SIM 8 赛道纯局部 LiDAR 留出集（576 局），`DCSVF-VFG` 以 **`86.2%`** 登顶第一且保持全场最低碰撞率（`8.0%`）与近半 S2 触发率（`35.6%` vs `Hybrid v4 65.7%`）。
  - **Panel b**：6 mm 磁机器人五任务零样本压力测试（纯本地 `scan_arc`，无任何磁机器人训练数据），对比 `DCSVF-VFG`、`VFG-GRU` 与各强基线在静障、动障、移动目标、0.2 s 延迟与 1.5× 放大机体上的细粒度表现。
  - **Panel c**：官方 Jackal DynaBARN-15 严格纯当前速度基准（标注单步中位耗时），`DCSVF-VFG` 以 **`90.2%` 严格 / `91.1%` 无碰撞 / `8.9%` 最低碰撞率**与 **`6.4 ms`** 中位耗时实现精度与实时性双优（较 `Hybrid v4` 的 `13.1 ms` 提速 **2.1×**）。

### 图 4：异步实机在线系统辨识与跨 100× 尺度 / 450× 速度失效边界标度律
- 矢量文件：[fig4_sim2real_scaling_law.pdf](figures/fig4_sim2real_scaling_law.pdf) ｜ [fig4_sim2real_scaling_law.svg](figures/fig4_sim2real_scaling_law.svg) ｜ [fig4_sim2real_scaling_law.png](figures/fig4_sim2real_scaling_law.png)
- **图注要点**：
  - **Panel a**：异步命令延迟 + 观测滞后 + 载荷突变 + 死区/侧滑 + 共享带噪速度流下的 3,600 局在线辨识对比。`ConfidenceGatedID` 将通过率从名义模型的 `55.8% / 48.9%` 拉升至 **`88.3% / 77.2%`**，逼近 Oracle 上限（`88.3% / 77.8%`）仅差 `0.3 pp`，同时将重载制动距离低估误差压缩 **6.8×**。
  - **Panel b**：AgileX Scout（`L = 0.60 m, V = 1.2 m/s`）与 6 mm 磁机器人（`L = 6.0 mm, V = 2.7 mm/s`）在无量纲剩余制动裕量 $\Delta d^* = (d_{\text{avail}} - d_{\text{stop}}(\Pi, \tau_{\text{cmd}}))/L$ 坐标轴上的严格生存率曲线**高度重合坍缩**，且均在 $\Delta d^* = 0$ 物理极限处发生陡峭相变。
  - **Panel c**：跨平台零样本双向互测定量对照：完整 Buckingham-$\Pi$ 制动+延迟标度律实现 **`0.91` 均值 ROC-AUC / `0.11` Brier 误差 / `0.049` ECE**，碾压原始米制单位（`0.61 / 0.50`）与仅体长缩放（`0.85 / 0.21`），为即将开展的双平台实机预注册盲测提供可直接证伪的定量预测曲线。

---

## 三、双平台实机阶段的定量预注册预测目标

基于图 4 的仿真数字孪生标度律，我们在启动实机实验前预先给出可证伪定量预期（详见实机迁移手册 [SIM_TO_REAL_PLAYBOOK_ZH.md](SIM_TO_REAL_PLAYBOOK_ZH.md)）：
1. **同一冻结 2.2 MB 权重零微调实机闭环**：AgileX Scout（ROS2 + 动捕）与 6 mm 磁机器人（俯视视觉 + 线圈）均可在 `< 10 ms` 单核控制延迟下稳定闭环；
2. **双平台失效相变坍缩**：在两台机器分别采集横穿切入试验后，以 Scout 实机数据拟合的 $(\Delta d^*, \tau_{\text{obs}}^*)$ 逻辑回归边界零样本预测磁机器人实机成败（及反向预测），预期双向跨平台 **ROC-AUC $\ge 0.85$** 且显著优于原始 SI 与仅体长缩放假设。
