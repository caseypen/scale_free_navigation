# 三实体平台跨 102× 尺度真机验证协议与部署手册（6 mm 磁机器人 · AgileX Limo · AgileX Scout Mini）

> **2026-12-16 更新**　下文保留早期四方法部署设想。文中的机型、尺寸、性能目标和试验数量均需复核。当前版本请以[英文主稿](manuscript/MANUSCRIPT_DRAFT_EN.md)和[实机待办](manuscript/HARDWARE_TODO_ZH.md)为准。暂无实测结果。

> **定位与衔接**：本协议在既有双平台 Sim-to-Real 基础手册（[SIM_TO_REAL_PLAYBOOK_ZH.md](SIM_TO_REAL_PLAYBOOK_ZH.md)）之上，面向 **“单一 `2.28 MB` 冻结物理元先验 + `< 1 MB` 可热插拔安全适配器（`Safe-PPO`）全面超越各领域原生 SOTA”** 的顶刊主线，为三台实体平台——**周老师 6.0 mm 磁控微纳机器人**、**AgileX Limo（0.322 m）**、**AgileX Scout Mini（0.612 m）**——提供可直接进实验室执行的**配对真机评测矩阵、在线安全微调红线、统一日志协议与单核 CPU 实机部署命令**。

---

## 一、统一部署架构：1 个冻结元先验 + 3 个 `< 1 MB` 适配器（0% 遗忘）

在全部三台实体机器人上，主控节点仅部署**同一份冻结基础模型**与三份独立的轻量 $\Pi$-FiLM + 动作解码适配器（均通过 [examples/deploy_three_robot_adapter.py](../../../examples/deploy_three_robot_adapter.py) 导出并经 SHA-256 校验）：

| 组件 | 文件路径 | 参数量 | 磁盘体积 | 作用与遗忘属性 |
|---|---|---:|---:|---|
| **共享冻结元先验（Base）** | `runs/study/sr_unified/vfg_gru_s31.pt` | `564,778`（其中空间/极坐标卷积 `285,016` + VoR `31,236` 永久冻结） | **`2.28 MB`** | 跨 800× 尺度无量纲制动可行域表示，三机完全共享 |
| **MagRobot 适配器** | `runs/adapters/magrobot_s31_adapter.pt` | `248,496`（18 个 $\Pi$-FiLM + Head 张量） | **`~0.95 MB`** | 专精 6 mm 磁控仅前进动力学与两帧 `scan_arc` 估速抗噪 |
| **AgileX Limo 适配器** | `runs/adapters/limo_s31_adapter.pt` | `248,496`（同上） | **`~0.95 MB`** | 专精小型轮式高速非凸 S 弯与执行延迟/打滑补偿 |
| **AgileX Scout 适配器** | `runs/adapters/scout_s31_adapter.pt` | `248,496`（同上） | **`~0.95 MB`** | 专精大尺寸差速/滑移底盘零碰撞窄道穿越与载荷失配 |
| **三机总部署存储** | 1 Base + 3 Adapters | — | **`~5.13 MB`** | **热切换耗时 `< 2 ms`，跨机遗忘严格为 `0.00%`** |

---

## 二、三机硬件规格、控制接口与安全净空红线对齐表

为保证真机实验与论文仿真评测完全可比，三台实机严格锁定以下几何尺度、动力学约束、控制周期与安全判据：

| 参数项 | 周老师 6 mm 磁机器人 | AgileX Limo | AgileX Scout Mini |
|---|---|---|---|
| **物理尺寸 $L \times W$** | `6.0 × 3.0 mm`（尺度基准 `1×`） | `0.322 × 0.220 m`（`54×`） | `0.612 × 0.580 m`（`102×`） |
| **特征时间 $T^* = L / V$** | `2.25 s`（$V = 2.67\text{ mm/s}$） | `0.537 s`（$V = 0.60\text{ m/s}$） | `1.224 s`（$V = 0.50\text{ m/s}$） |
| **速度/角速约束** | $v \in [0, 2.67]\text{ mm/s}$（仅前进）, $\omega_{\max} = 2.0\text{ rad/s}$ | $v \in [-0.25, 0.60]\text{ m/s}$, $\omega_{\max} = 0.80\text{ rad/s}$ | $v \in [-0.20, 0.50]\text{ m/s}$, $\omega_{\max} = 0.50\text{ rad/s}$ |
| **本地感知流（零真值泄漏）** | 俯视相机轮廓提取 + 两帧圆弧估速 `scan_arc`（10–30 Hz） | 机载 2D LiDAR（EAI/RPLIDAR）+ 里程计/动捕（仅作位姿与评判） | 机载 2D/3D LiDAR 投影（100+ 线）+ 轮速/IMU 滤波速度 |
| **对标原生领域 SOTA** | 周老师原版纯外接圆 **`STTRL-DVO`**（3M 步，禁用 CBF 魔改） | 官方 **`BR-MPPI`** 与 **`EXACT-MPPI-BR V8.6`**（需 GPU） | 官方 **`BR-MPPI`** 与 **`EXACT-MPPI-BR V8.6`**（需 GPU） |
| **我方机载算力需求** | 宿主 PC **单核 CPU**（`~6.8 ms`） | 机载 Jetson/NUC **单核 CPU**（`~6.3 ms`，**无需 GPU**） | 机载工控机 **单核 CPU**（`~7.3 ms`，**无需 GPU**） |
| **论文严格通过净空标准** | 精确轮廓净空 $\ge 0.20\text{ mm}$ 且零重叠 | 精确矩形包络净空 $\ge 2.0\text{ cm}$ 且零接触 | 精确矩形包络净空 $\ge 2.0\text{ cm}$ 且零接触 |
| **实机安全急停围栏（硬件兜底）** | 线圈电流硬限幅 + 视场边界自动断磁 | 硬件急停遥控 + `4.0 cm` 低层急停拦截（计为碰撞/干预） | 硬件急停遥控 + `5.0 cm` 低层急停拦截（计为碰撞/干预） |

> **关键公平性原则**：硬件急停仅作物理保护兜底；任何一次触发硬件急停或人工接管的试验，在统计表中必须严格记为 **失败/安全干预（Failure / Safety Intervention）**，绝不剔除重跑。

---

## 三、分平台配对真机实验矩阵（严格 A/B 交替配对）

为消除电池电量下降、地面灰尘变化或电磁线圈温升带来的系统漂移，所有对照试验均采用 **ABBA 交替配对协议（Paired Alternating Blocks）**：同一套物理场地坐标与初始位姿下，先测方法 A、再测方法 B、再 B、再 A，并用激光定位标贴/投影基准格锁定每回合起点与障碍物位置。

### 实验 1：周老师 6.0 mm 磁机器人 vs. 原版 `STTRL-DVO`
- **对照方法（4 组）**：
  1. 原版纯外接圆 `STTRL-DVO`（3M 步权重）；
  2. `Ours 0-Shot + VFG`（完全冻结基础权重，零微调）；
  3. `Ours Safe-FT Pure Neural`（`0.95 MB` 适配器，**0% MPPI**，验证纯神经内化）；
  4. `Ours Safe-FT + VFG`（`0.95 MB` 适配器 + 物理门控测地 S2，主推模式）。
- **4 类锁定实机场景（每场景每方法 $n = 15$ 局，共 240 局）**：
  1. **M1 静态密集圆障（Schema-3 复刻）**：60 × 60 mm 腔道内布置 10 枚 3D 打印固定圆柱障碍（与仿真 Schema-3 同密度），考核到达率、最小净空与路径平滑度。
  2. **M2 动态障碍 / 移动目标追踪**：利用下方投影同步虚拟动态障碍或第二磁驱干扰体，检验纯本地 `scan_arc` 两帧圆弧估速下的实时避障与拦截能力。
  3. **M3 仿生分叉血管 / 窄迷宫（非凸拓扑）**：3D 打印微流控分叉通道与直角弯道（内宽 `~1.8–2.2 L`），重点对比 `STTRL-DVO` 局部卡死与我方 C++17 测地引导的一次绕通。
  4. **M4 跨尺度尺寸泛化（4.5 mm / 6.0 mm / 7.5 mm 三款磁体）**：不改任何模型权重，仅修改配置中的体长 $L$，验证同一控制器在真机不同尺寸磁体上的零标定泛化。
- **验收目标**：`Ours Safe-FT + VFG` 在 M1 达到 $\ge 95\%$ 零碰撞到达，在 M2/M3 上成功率较原版 `STTRL-DVO` 提升 $\ge 15\text{ pp}$，且 `Safe-FT Pure Neural`（0% MPPI）在 M1–M3 上整体不低于 `STTRL-DVO`。

### 实验 2：AgileX Limo（`0.322 × 0.220 m`）vs. `BR-MPPI` & `EXACT-MPPI-BR V8.6`
- **对照方法（4 组）**：
  1. 官方 `BR-MPPI`（`author_analytic`，外接便携 GPU 或有线回传 RTX 工作站）；
  2. `EXACT-MPPI-BR V8.6`（`proposed`，GPU 推理）；
  3. `Ours 0-Shot + VFG`（机载单核 CPU）；
  4. `Ours Safe-FT + VFG`（机载单核 CPU + `0.95 MB` Limo 适配器）。
- **4 类锁定实机场景（每场景每方法 $n = 12$ 局，共 192 局，场地 `5.0 × 4.0 m`）**：
  1. **L1 随机密集桩林（`cluttered_20` 复刻）**：场地内按锁定坐标贴标摆放 12–16 个泡沫柱/纸箱障碍（最小通道 `~0.55 m`），考核密集穿行成功率。
  2. **L2 非凸 S 型折返窄弯（`chicane_trap` 复刻）**：两道错位隔板形成必须先横移再拐弯的非凸 U/S 通道，直接验证原生 `MPPI-BR` 局部极小停滞 vs 我方零地图测地引导一次脱困。
  3. **L3 动态横穿与对向交汇（`dyn_crossing` 复刻）**：由第二台遥控/定速小车或行人按固定节奏横向切入主航道，考核动态避碰与最小净空。
  4. **L4 实机动力学失配（`hw_mismatch` 复刻）**：在 Limo 上挂载配重并在驱动节点注入 `100 ms` 通信排队延迟 + 低附着地面（光滑亚克力板/湿润PVC垫）制造转向滑移，直接验证 `Safe-FT` 适配器与 `ConfidenceGatedID` 对非理想实机特性的恢复能力。
- **验收目标**：`Ours Safe-FT + VFG` 在机载单核 CPU 控制周期 p50 `< 10 ms`（较 GPU `MPPI-BR V8.6` 快 `4×–6×`）的前提下，总体严格到达率领先 `MPPI-BR V8.6` $\ge 20\text{ pp}$，并在 L2 折返弯与 L4 失配场景展现决定性优势。

### 实验 3：AgileX Scout Mini（`0.612 × 0.580 m`）vs. `BR-MPPI` & `EXACT-MPPI-BR V8.6`
- **对照方法（4 组）**：同实验 2（替换 Scout `0.95 MB` 适配器，同步对比 `Ours Safe-FT Pure Neural` 单核 CPU 0% MPPI 模式）。
- **4 类锁定实机场景（每场景每方法 $n = 12$ 局，共 192 局，场地 `7.0 × 5.0 m`）**：
  1. **S1 大尺寸窄门与密集障碍（`cluttered` / `tight_door`）**：门宽仅比 Scout 宽 `25–35 cm`，验证精确矩形包络而非保守外接圆的高通过率与零刮擦。
  2. **S2 非凸急弯折返（`chicane` / `tight_chicane`）**：验证 Scout 滑移转向（skid-steer）低角速约束下的测地引导规划。
  3. **S3 动态横穿与中段载荷/地面突变**：测试中段切换 `15 kg` 配重或地毯 $\to$ 瓷砖过渡，验证 `ConfidenceGatedID` 在线延迟+制动辨识与 `Safe-FT` 适配器的零碰撞协同。
  4. **S4 实机在线安全微调演示（可选加分项）**：在实机上开启 `Safe-PPO` 影子/安全门控微调 20–30 个短回合（`< 5 min`），对比记录**适应期零碰撞/近零碰撞**与策略性能提升曲线，直接呼应论文 **Fig. 6a**。
- **验收目标**：`Ours Safe-FT + VFG` 在机载单核 CPU（`< 10 ms`）上维持 **0% 或 `< 3%` 实机碰撞/干预率**，严格到达率大幅领先 GPU `MPPI-BR V8.6`（目标 `+30 pp` 以上）。

### 实验 4：跨 100× 尺度预注册相图盲测（Scout $\leftrightarrow$ MagRobot）
沿用 [SIM_TO_REAL_PLAYBOOK_ZH.md](SIM_TO_REAL_PLAYBOOK_ZH.md) 第三阶段协议：在 AgileX Scout 上完成 $n = 40$ 局覆盖无量纲剩余制动裕量 $\Delta d^* \in [-0.4, +1.4]$ 与感知包龄 $\tau_{\text{obs}}^* \in [0, 0.5]$ 的动态横穿试验，拟合 2 参数逻辑回归生存边界并**立即冻结**，直接**零样本盲测预测 102× 更小、450× 更慢的 6 mm 磁机器人**的通过概率（及反向预测），报告实机跨平台 ROC-AUC、Brier 与 ECE，形成仿真-实机闭环的压轴科学规律。

---

## 四、统一实机遥测日志格式与统计检验规范

三台实机节点均按每回合写入一行标准 JSONL（存入 `runs/hardware_eval/<robot>/episodes.jsonl`），字段与仿真评测器完全对齐：

```json
{
  "robot_key": "scout",
  "adapter_sha256": "...",
  "method": "ours_safeft_vfg",
  "scenario": "S2_chicane",
  "pair_id": 7,
  "ab_order": "BA",
  "strict_arrival": true,
  "no_contact_arrival": true,
  "collision_or_estop": false,
  "timeout": false,
  "min_clearance_m": 0.048,
  "elapsed_s": 14.32,
  "path_length_m": 6.84,
  "s2_rate": 0.342,
  "ctrl_p50_ms": 6.85,
  "ctrl_p95_ms": 11.40,
  "est_delay_steps": 1,
  "obs_age_ms_p50": 18.2,
  "video_file": "videos/scout_S2_pair07_ours.mp4"
}
```

**统计报告标准**：
1. 按 `pair_id` 成对计算两方法到达率差值，使用 **10,000 次聚类配对 Bootstrap** 报告 95% 置信区间，并辅以精确 **McNemar 检验** $p$ 值；
2. 控制延迟单独记录 `p50 / p95 / p99 / max` 与超时率（超过 `50 ms` / `100 ms` 周期的占比），同时附带 `taskset` CPU 核心占用率与实机功耗记录；
3. 每次实机试验保留俯视/动捕同步录像与原始 rosbag/CSV，用于制作论文补充视频（Supplementary Movies S5–S7）。

---

## 五、一键导出 `< 1 MB` 适配器与真机前离线自检命令

进实验室部署前，先运行统一适配器打包与单核 CPU 端到端自检脚本（[examples/deploy_three_robot_adapter.py](../../../examples/deploy_three_robot_adapter.py)）：

```bash
# 1. 导出全部 3 台机器人的独立 <1 MB 适配器（默认 s31，加 --all-seeds 可导出全部 3 种子）并跑完整自检
python examples/deploy_three_robot_adapter.py --export-adapters --self-test

# 2. 在机载工控机/ROS2 节点中热切换加载（示例 Python API）：
#   from examples.deploy_three_robot_adapter import ThreeRobotAdapterRuntime
#   rt = ThreeRobotAdapterRuntime("runs/study/sr_unified/vfg_gru_s31.pt")
#   ctrl, profile = rt.build_controller("scout", adapter_path="runs/adapters/scout_s31_adapter.pt")
```

自检脚本将自动验证四项硬指标后才放行上机：
1. **体积与分区验证**：每份适配器严格为 `248,496` 参数（`< 1.00 MB` FP32），卷积主干 `285,016` 参数零改动；
2. **数值等价验证**：`[冻结 Base + <1 MB 适配器]` 与完整 `2.28 MB` 微调权重前向输出误差 `< 1e-5`；
3. **0.00% 跨机遗忘证明**：连续热切换 `magrobot → limo → scout → magrobot` 后，输出与初始 `magrobot` 完全按位一致（`max |Δ| == 0.00e+00`）；
4. **单核 CPU 延迟验收**：强制单线程下实测三机 Pure Neural S1 与 Full `DCSVF-VFG` 的 `p50 / p95` 推理耗时。
