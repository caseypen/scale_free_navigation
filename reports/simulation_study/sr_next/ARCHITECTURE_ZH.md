# 统一跨尺度导航框架 `DCSVF-VFG` 系统架构与算法设计文档

## 一、总体架构设计

`DCSVF-VFG`（Dimensionless Control-Space Viability Field with Visibility-Frontier Geodesics）针对跨 800× 物理尺度、异构动力学与非凸动态障碍环境的实时导航问题，提出一套**“物理无量纲控制空间表征 + 神经快直觉 System-1 + 零地图局部 C++ 测地引导 + 三层物理可行性门控 + 热启动轻量 MPPI System-2 + 置信度门控在线系统辨识”**的统一闭环架构。

```mermaid
flowchart LR
    S["多源异构传感流<br/>(LiDAR / 动捕 / 俯视视觉 scan_arc)<br/>+ 共享带噪自车速度"] --> ID["ConfidenceGatedID<br/>快速命令延迟识别 + 激励门控慢速制动更新<br/>project(nav, drive, pending, dt)"]
    ID --> NORM["Buckingham-Π 无量纲化<br/>体长 L / 特征时间 T*=L/V<br/>能力向量 Π + 4×11×11 制动动作场"]
    NORM --> S1["System-1 神经动作场策略 (2.2 MB)<br/>Pi-FiLM 编码器 (零极坐标缓存 0.093 ms)<br/>8 步连续动作块提案 u_s1"]
    NORM --> OBS["LocalGeodesicGuidance.observe()<br/>O(M) 静态射线环更新 + 因果移动目标超前<br/>(~0.04 ms/步，零地图先验)"]
    S1 --> GATE{"三层物理门控<br/>1. 制动可行性 accepts(0.055)<br/>2. 防停滞 & 进展可行性 (≥35% 最优进展)<br/>3. 密集扫描动态抗混叠 (M>48) & 静障脱困"}
    GATE -- "通过 (~60–85% 步)" --> OUT["执行 u_s1<br/>(2.09 ms / 478 Hz 单核)"]
    GATE -- "触发 S2 (~15–40% 步)" --> AST["C++17 sfn_astar 惰性触发<br/>局部可见前沿测地子目标 g*<br/>(0.027 ms, 22.5× 加速)"]
    OBS --> AST
    AST --> S2["System-2 神经热启动 Modal-MPPI<br/>64×2 采样 + C++ rollout 核<br/>+ 制动安全核验 certify_action_with_brake"]
    S1 -. "8 步动作块热启动" .-> S2
    S2 --> OUT
    S1 -. "消融分支: 64-d GRU / MLP" .-> VOR["TemporalVoRHead (架构消融)<br/>前沿候选评分 + 价值重规划 VoR"]
```

---

## 二、核心技术创新模块详解

### 1. 无量纲控制空间可行性场（DCSVF）与零极坐标缓存优化
- **物理核心**：将任意尺寸与动力学的机器人在 $(L, T^* = L/V)$ 尺度下映射到统一无量纲空间，在 $11 \times 11$ 速度指令网格 $(v^*, \omega^*) \in [-1, 1]^2$ 上并行前向积分制动停驻轨迹，构造 4 通道动作场 `[reach, cbf, backup_clearance, progress]`。因果消融（[fig2_mechanistic_ablations.png](figures/fig2_mechanistic_ablations.png)）证明，仅移除 `backup_clearance` 通道就会导致纯 System-1 在快速横穿与动态弯道上暴跌 **64.5–73.3 pp**。
- **推理加速**：在 [vor_network.py](../../../scale_free_nav/study/vor_network.py) 的 `UnifiedDCSVFPolicy` 中，当采用纯动作场路由（`context_route="field"`）时，预计算并缓存零输入极坐标卷积分支的恒定嵌入，消除每步冗余 1D-CNN 计算：单核前向推理从 `0.170 ms` 降至 **`0.093 ms`（1.83× 加速）**，数值输出与原实现保持比特级一致（最大绝对误差 `0.00e+00`）。

### 2. 零地图局部可见前沿 C++17 测地引导（`LocalGeodesicGuidance` + `sfn_astar`）
- **痛点根因**：在非凸 L 形弯道（如 `gate_bend`）中，当横穿侧道位于直线目标方向时，局部欧氏距离梯度会把 Cold MPPI 与无引导混合策略吸入侧道死胡同（导致 18/18 次失败全部超时）。
- **算法设计**（实现于 [guidance.py](../../../scale_free_nav/study/guidance.py) 与 [rect_kernels.cpp](../../../scale_free_nav/rect_kernels.cpp)）：
  - **惰性双速更新**：每步仅以 $O(M)$ 代价更新自车局部极坐标静态射线环与因果低通移动目标速度估计（`~0.04 ms`），**仅当 System-2 触发时**才调用 C++17 编译的 8 邻域堆优化 A*（`sfn_astar`，`45×45` 栅格，`0.027 ms`，较 Python 提速 **22.5×**，最大差异 `0.0e+00`）。
  - **已知空闲偏好代价场**：沿静态射线构建自由走廊并封闭命中墙面，对未观测阴影区施加 `1.90` 倍未知通行惩罚、对贴墙光晕施加 `0.35` 居中正则，使局部测地路径在完全无全局地图的情况下自动避开盲区死胡同、沿真实可见走廊平滑过弯。
  - **无缝接入 C++ MPPI 核**：在 [scale_free_mppi.py](../../../scale_free_nav/scale_free_mppi.py) 中新增可选 `guide_goal` 参数，在不回退 Python 慢路径的前提下直接由编译态 `native.rollout()` 引导采样轨迹。

### 3. 三层硬物理安全与进展可行性门控（`UnifiedScaleFreeController`）
实现于 [vor_network.py](../../../scale_free_nav/study/vor_network.py#L352-L545)，所有启发式或学习模块均不可越权否决物理安全底线：
1. **第一层（粗动作场制动底线）**：`accepts(channels, u_s1, nav, margin=0.055)` 检查 `u_s1` 所在动作场包络格点的四邻域最差制动余量。
2. **第二层（防近终点停滞与进展可行性检验）**：
   - 当距目标 `> 0.15 L` 且指令速度与当前速度均 `< 0.14` 时强制触发引导 S2，堵住原 `accepts()` 仅在 `> 0.65 L` 检查低速所遗留的近终点“零碰撞纯超时”盲区；
   - 基于同一 `11×11` 动作场的 `progress` 通道，若当前存在制动安全且进展 `> 0.15` 的可行动作，但 `u_s1` 进展低于最优安全进展的 **35%**，则触发 S2 接管——在保持弯道丝滑低 S2 触发率的同时，将 IR-SIM 8 赛道 3 种子均值从 `74.5%` 推升至 **`86.17%`**，将磁机器人 `orig100` 推升至 **`98.7% / 0% 碰撞`**！
3. **第三层（高密扫描动态抗混叠与静障脱困）**：
   - 针对 Jackal（720 射线）与磁机器人（96 射线）等 `M > 48` 的高分辨率传感器，若存在近距运动障碍射线，启用全分辨动态障碍多备份制动复核，消除 32 射线降采样带来的跨缝漏检（将 DynaBARN 严格到达率从 `60.0%` 提升至 **`90.22%`**）；
   - 当无动态风险且机器人连续 4 步停滞时，触发测地 S2 打破静态局部极小。

### 4. 反事实监督时序 VoR 网络（架构消融分支）
在 [vor_network.py](../../../scale_free_nav/study/vor_network.py) 中，我们在冻结的 192-d 动作场主干之上挂载了仅 64 维的轻量时序头 `TemporalVoRHead`（含 `GRUCell` 与无记忆 `MLP` 两种消融），结合严格因果的 8 维无量纲执行/进展/滞后历史向量，输出前沿候选排序得分与价值重规划预测 `[risk_logit, delta_prog, delta_cost]`，并通过 [collect_sr_data.py](../../../examples/collect_sr_data.py) 与 [train_sr_unified.py](../../../examples/train_sr_unified.py) 进行反事实（S1 步进 vs 引导 S2 步进）校准监督训练。
- **科学结论**：在结构化非凸赛道上，精确确定性门控主方案 `DCSVF-VFG`（`vfg_analytic`）以显著优势领先学习门控 `VFG-GRU`（+5.40 pp 弯道、+2.84 pp 8 赛道）；而在噪声密集无结构动态人群与 9.75 mm 极窄腔道中，`VFG-GRU` 凭借时序速度残差积分展现出互补优势（+1.04 pp 磁机器人 5 任务、+10.0 pp 9.75 mm 腔道）。

### 5. 置信度门控异步在线系统辨识（`ConfidenceGatedID`）
实现于 [study_sim2real_scaling.py](../../../examples/study_sim2real_scaling.py#L44-L126)：
- 将**快速命令队列延迟辨识**与**激励门控慢速制动参数更新**彻底解耦；
- 仅在检测到至少 2 次有效减速激励（$v^* > 0.25$ 且 $u_v^* < v^* - 0.18$）且贝叶斯后验制动标准差 $< 0.22\,a_{\text{brk},0}$ 时，按保守 30% 分位数更新制动模型，杜绝匀速巡航期因噪声导致的虚假制动漂移。

---

## 三、严格隔离的多域训练数据池与核心代码索引

| 训练数据池（与全部评测种子 `920000+` 完全隔离） | 采样种子区间 | 样本帧数 | 物理覆蓋重点 |
|---|---|---:|---|
| `runs/study/anchor.npz` | 原始训练分片（BARN-240 / DynaBARN-45 / Hard-DR） | 35,000 | 稠密静障、动态人群、宽域 $\Pi$ 锚点 |
| `runs/study/mix+target` | `631000–631895` | 116,987 | 动态横穿与高速切入 |
| `runs/study/sr_turns_guided` | `636000–636127`（严格 `0.025L` 扫掠过滤） | 74,733 | 局部测地引导的非凸弯道 / 绕桩 / 分流 |
| `runs/study/sr_moving_target` | `637000–637639`（纯 NumPy 无量纲，**零磁机器人仿真器数据**） | 21,994 | 移动目标追踪 + 动态圆障避让 |
| `runs/study/sr_cf_seq/cf_sequences.npz` | `638000–638159` | 12,866 步（200 序列） | 反事实 S1 vs 引导 S2 校准轨迹 |

**核心代码与测试入口：**
- C++17 内核（含 `sfn_astar` 与并行 `rollout`）：[rect_kernels.cpp](../../../scale_free_nav/rect_kernels.cpp)、[native.py](../../../scale_free_nav/native.py)
- 局部测地引导模块：[guidance.py](../../../scale_free_nav/study/guidance.py)
- 统一策略与三层门控控制器：[vor_network.py](../../../scale_free_nav/study/vor_network.py)
- 引导式 MPPI 适配：[scale_free_mppi.py](../../../scale_free_nav/scale_free_mppi.py)
- 多域数据采集与三粒种子联合训练：[collect_sr_data.py](../../../examples/collect_sr_data.py)、[train_sr_unified.py](../../../examples/train_sr_unified.py)
- 在线系统辨识与跨平台失效标度律：[study_sim2real_scaling.py](../../../examples/study_sim2real_scaling.py)
- 统计检验与四张矢量主图生成：[analyze_sr_next.py](../../../examples/analyze_sr_next.py)
- 单元测试（65/65 全通过）：[test_study_sr_unified.py](../../../tests/test_study_sr_unified.py)
