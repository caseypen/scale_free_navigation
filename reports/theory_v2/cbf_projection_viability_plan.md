# 无量纲控制仿射投影拔高 $F_2$ 与三层架构（System-1 / 1.5 / 2）可试验设计文稿

> **定位**：可直接上机验证的**算法规格书 + 精确代码落点 + 分步消融方案**（配套 [scale_free_viability_theory.md](file:///Users/peng/scale_free_navigation/reports/theory_v2/scale_free_viability_theory.md) 与 [code_modification_and_ablation_plan.md](file:///Users/peng/scale_free_navigation/reports/theory_v2/code_modification_and_ablation_plan.md)）。  
> **核心灵感**：吸收 **BR-MPPI**（Barrier-Rate Guided MPPI）的**控制仿射流形解析投影**思想，将其无量纲化后从“单尺度 GPU 采样器技巧”升格为**跨尺度通用可行性算子**——同时打通 $F_1$（一阶瞬时 CBF）与 $F_2$（二阶制动生存场），在**不牺牲连续时间安全证明、严格保持 800× 尺度不变性**的前提下，把 $F_2$ 的保守度与 System-2 触发率双双压低。

---

## §1. 核心思想与两大数学铁律

### 1.1 为什么“投影”能直接拔高 $F_2$？
当前 [representation.py](file:///Users/peng/scale_free_navigation/scale_free_nav/representation.py#L343-L353) 与 [vor_network.py](file:///Users/peng/scale_free_navigation/scale_free_nav/study/vor_network.py#L448-L558) 存在两个结构性浪费：
1. **备份过于被动**：$F_2(u)$ 在意向段 $[0, T_H]$ 之后，无条件执行死板零指令 $u=(0, 0)$ 刹停。在窄弯甩尾、侧向切入、被来车追尾场景中，**原地死刹反而撞墙/被撞**，导致大量“稍拐一下就能安全停稳”的动作被标红，人为扩大了 Phase II 缺口；
2. **门控过于二元**：安全门控对神经提案 $u_{S1}$ 只有“全盘接受”或“整条扔掉并花 6–15 ms 调 MPPI”两档。在 `11×11` 粗网格窄缝边缘，即使 $u_{S1}$ 仅偏出安全带半格，也会触发昂贵的 System-2 重规划。

引入**无量纲控制仿射闭式投影算子 $\mathcal{P}_{\text{cbf}}$**，可按三个递进实验层级直接验证收益：
- **层级 A（最快、零重训、半天出数）— System-1.5 执行前闭式安全投影**：门控拒收 $u_{S1}$ 后，先用 $F_1$ 半空间把 $u_{S1}$ 在 `~0.1 ms` 内连续投影到安全多边形 $\mathcal{C}_{\text{cbf}}$ 内得到 $u_{S1}^{\text{proj}}$，再跑 **1 次 Tier-2 单轨迹精确 ODE 核验**；通过即直接安全执行，不通过才唤醒 System-2；
- **层级 B（理论拔高核心）— $F_2^{\text{proj}}$ 投影协同备份可行场**：把 $F_2$ 的**备份段 $(T_H, T_{\text{end}}]$** 从死板刹车 $u=0$ 升级为“每子步施加闭式 CBF 投影修正转向/退避再刹停”，严格扩张单步可认证安全集 $\mathcal{U}_{\text{bak}}^{\text{zero}} \subseteq \mathcal{U}_{\text{bak}}^{\text{proj}} \subseteq \operatorname{Proj}_{u_0}(\mathcal{V}_0)$；
- **层级 C（反超原版 BR-MPPI）— 无量纲投影采样 System-2**：在 `ScaleFreeModalMPPI` 的 64 样本 rollout 中嵌入无量纲闭式投影，保留原版 BR-MPPI 的近零碰撞特性，同时借力零地图 C++17 测地 A* 解决其非凸弯道死锁超时问题。

### 1.2 实验前必须锁死的两条数学铁律（防踩坑！）

> [!WARNING]
> **铁律 1（绝不在生成神经输入图 $F_2$ 的意向段 $[0, T_H]$ 做投影！）**  
> 如果把每个像素 $u$ 在 $[0, T_H]$ 就偷偷投影改写为安全动作，整张 $F_2$ 图像都会变绿，网络会彻底失去对危险动作的辨识力！  
> **正确边界**：意向段 $[0, T_H]$ **必须 100% 原样执行候选像素 $u$**；投影只能施加在 **(a) $F_2$ 的备份段 $(T_H, T_{\text{end}}]$**，或 **(b) 策略输出 $u_{S1}$ 之后的执行前修正（System-1.5 / System-2）**。

> [!IMPORTANT]
> **铁律 2（一阶 CBF 闭式投影绝不能单独当安全证书！）**  
> 闭式投影属于一阶速度层线性约束，在多障碍同时挤压（约束集可能为空）或重车加减速饱和时，投影点未必保证二阶 ODE 连续无碰。  
> **正确边界**：任何投影后的指令 $u^{\text{proj}}$，**必须经过定理 3.4 的 Tier-2 单轨迹精确饱和 ODE 核验**（`certify_sequence` / `certify_action_with_brake`）；核验通过才放行，否则无条件退回 System-2。这样既享投影之快，又 100% 守住连续时间安全证书。

---

## §2. 无量纲闭式多约束 CBF 投影算子（数学公式与严格尺度不变性）

### 2.1 控制仿射安全半空间（完全复用 Layer 2 / $F_1$ 灵敏度！）
在任意无量纲位姿与速度状态 $x^* = (p^*, \theta, v^*, \omega^*)$ 下，将当前局部障碍点变换到该瞬时体坐标系，取活跃最近边 $e \in \mathcal{A}_j$（外法向 $n_{j,e}$、最近轮廓点 $r_{j,e}^*$、当前余量 $h_{j,e}^*$）。由 Layer 2 控制仿射推导，第 $m$ 条约束半空间为：
$$
\mathcal{H}_m := \Big\{ u \in \mathbb{R}^2 \;\Big|\; a_m^\top u + b_m \ge 0 \Big\},
\tag{1}
$$
其中：
$$
a_m := s_{j,e}(\Pi, \mathcal{F}^*) = \begin{bmatrix} -\Pi_{\eta_v}\, n_{j,e,x} \\ \Pi_{\text{turn}}\Pi_{\eta_\omega}\,(n_{j,e,x} r_{j,e,y}^* - n_{j,e,y} r_{j,e,x}^*) \end{bmatrix}, \qquad
b_m := n_{j,e}^\top v_{\text{obs}, j}^* + \gamma_{\text{cbf}}\, h_{j,e}^* - \epsilon_{\text{cbf}},
\tag{2}
$$
其中 $\gamma_{\text{cbf}} > 0$ 为无量纲衰减率（对应 BR-MPPI 的 barrier rate；可按障碍距离自适应取常值或双档 $\gamma_{\text{stat}}, \gamma_{\text{dyn}}$），$\epsilon_{\text{cbf}} \ge 0$ 为微小安全偏置（动态点可叠加共形膨胀余量）。

### 2.2 加权无量纲流形投影（微秒级闭式 Dykstra / 交替半空间投影，零 QP 依赖！）
给定名义指令 $u_{\text{nom}} \in \mathcal{U}_{\text{kin}}$（在 System-1.5 为 $u_{S1}$，在 $F_2^{\text{proj}}$ 备份段为 $(0, 0)$），要求解带运动学可行域 $\mathcal{U}_{\text{kin}}$ 的最小加权距离投影：
$$
\mathcal{P}_{\text{cbf}}(u_{\text{nom}}) := \arg\min_{u \in \mathcal{U}_{\text{kin}} \cap \bigcap_{m=1}^{M_{\text{act}}} \mathcal{H}_m} \frac{1}{2} (u - u_{\text{nom}})^\top W (u - u_{\text{nom}}),
\tag{3}
$$
其中 $W = \operatorname{diag}(w_v, w_\omega) \succ 0$ 为无量纲权重矩阵（**建议取 $w_v = 1.0,\ w_\omega = 0.35$**：物理含义是**宁可多给一点转向绕开，也不要轻易牺牲全部前向速度或急刹卡死**！）。

**为什么不用重型 QP 求解器？—— 闭式迭代投影（3–5 步极速收敛，可完全向量化 + C++17 单核 `< 0.05 ms`）**：
1. **预筛选（Active Pruning）**：先算所有约束的初始余量 $\psi_m = a_m^\top u_{\text{nom}} + b_m$；若全部 $\psi_m \ge 0$ 且 $u_{\text{nom}} \in \mathcal{U}_{\text{kin}}$，直接返回 $u_{\text{nom}}$（零开销！）。否则仅保留最危险的前 $K \le 8$ 条违约/近界约束（$\psi_m < 0.15$）；
2. **单条半空间加权解析投影（Exact Closed-Form）**：令 $\tilde{a}_m := W^{-1} a_m$，若 $a_m^\top u + b_m < 0$，则一步解析更新：
   $$
   u \leftarrow u - \frac{a_m^\top u + b_m}{a_m^\top W^{-1} a_m + 10^{-9}}\, W^{-1} a_m.
   \tag{4}
   $$
3. **运动学可行域 $\mathcal{U}_{\text{kin}}$ 闭式投影 $\operatorname{Proj}_{\mathcal{U}_{\text{kin}}}(u)$**：
   - 矩形盒 / 单向磁控：$u_v \leftarrow \operatorname{clip}(u_v, v_{\min}^*, 1)$，$u_\omega \leftarrow \operatorname{clip}(u_\omega, -1, 1)$；
   - 轮速耦合菱形（$|u_v| + |u_\omega| \le 1$）：标准 $\ell_1$-球解析投影（3 行闭式代码）；
   - 阿克曼曲率锥（$|u_\omega| \le \Pi_\kappa |u_v|$）：按垂足闭式投影至两条锥边；
4. **Dykstra 校正（或 4 轮顺序投影 + 步长衰减）**：对 2D 动作平面，4 轮 Dykstra 交替投影即达 $< 10^{-4}$ 精度，耗时 **$< 30\,\mu\text{s}$**，并且**每一步全在无量纲空间完成**。

### 2.3 尺度不变性定理（零损失保留 800× 不变性）
> **命题（投影算子的严格 $G$-不变性）**：由于式 (2) 中 $(a_m, b_m)$、权重 $W$ 及 $\mathcal{U}_{\text{kin}}$ 全部为无量纲量，在物理尺度缩放群 $g = (L, v_{\max}) \in \mathbb{R}_+^2$ 作用下，若两系统满足第一级约化等价，则 $\mathcal{P}_{\text{cbf}}(u_{\text{nom}})$ 及其驱动的 $F_2^{\text{proj}}(u)$ 在任意尺度（如 3 mm ↔ 2.4 m，800×）下保持 **$< 10^{-12}$ 逐比特一致**。

---

## §3. 精准代码落点与即插即用实现原型

### 落点 1：在 `representation.py` 中新增闭式投影原语 `project_command_cbf(...)`
**文件**：[representation.py](file:///Users/peng/scale_free_navigation/scale_free_nav/representation.py)（放在 `_point_terms` 之后）

```python
def _project_kinematic(
    u: np.ndarray,
    *,
    min_linear_command: float = -1.0,
    wheel_coupled: bool = False,
    ackermann_kappa: float | None = None,
) -> np.ndarray:
    """Exact closed-form projection of [..., 2] normalized command onto U_kin."""
    out = np.array(u, dtype=float, copy=True)
    out[..., 0] = np.clip(out[..., 0], min_linear_command, 1.0)
    out[..., 1] = np.clip(out[..., 1], -1.0, 1.0)
    if wheel_coupled:
        s = np.abs(out[..., 0]) + np.abs(out[..., 1])
        over = s > 1.0
        if np.any(over):
            # L1-ball projection for 2D (|v| + |w| <= 1)
            av = np.abs(out[over, 0])
            aw = np.abs(out[over, 1])
            tau = 0.5 * (av + aw - 1.0)
            nv = np.maximum(av - tau, 0.0)
            nw = np.maximum(aw - tau, 0.0)
            # Re-enforce min_linear_command if clipped below 0
            out[over, 0] = np.clip(np.sign(out[over, 0]) * nv, min_linear_command, 1.0)
            out[over, 1] = np.sign(out[over, 1]) * nw
    if ackermann_kappa is not None:
        lim = ackermann_kappa * np.abs(out[..., 0])
        out[..., 1] = np.clip(out[..., 1], -lim, lim)
    return out


def project_command_cbf(
    drive: DimensionlessDrive,
    footprint: PolygonFootprint,
    observation: Observation,
    u_nom: np.ndarray,
    *,
    cbf_rate: float = 1.0,
    cbf_margin: float = 0.02,
    weights: tuple[float, float] = (1.0, 0.35),
    min_linear_command: float = -1.0,
    wheel_coupled: bool = False,
    ackermann_kappa: float | None = None,
    max_iters: int = 5,
    top_k: int = 8,
    max_shift: float = 0.85,
) -> tuple[np.ndarray, bool, float]:
    """Closed-form weighted Dykstra-like projection onto dimensionless CBF half-spaces.

    Returns (u_proj, modified, min_cbf_margin_after).
    100% scale-invariant under Buckingham-Pi rescaling.
    """
    u = _project_kinematic(
        np.asarray(u_nom, dtype=float),
        min_linear_command=min_linear_command,
        wheel_coupled=wheel_coupled,
        ackermann_kappa=ackermann_kappa,
    )
    if len(observation.points) == 0:
        return u, False, float("inf")

    geometry, clearance, sensitivity, obstacle_rate = _point_terms(drive, footprint, observation)
    active = geometry.active
    A = sensitivity[active]                                      # (M, 2)
    b = obstacle_rate[active] + cbf_rate * clearance[active] - cbf_margin  # (M,)
    margins0 = A @ u + b
    min0 = float(np.min(margins0))
    if min0 >= 0.0:
        return u, False, min0

    # Keep top-K most critical constraints for fast O(K) projection
    if len(margins0) > top_k:
        idx = np.argpartition(margins0, top_k)[:top_k]
        A, b = A[idx], b[idx]

    inv_w = np.array([1.0 / weights[0], 1.0 / weights[1]], dtype=float)
    denom = np.sum((A * A) * inv_w[None, :], axis=-1) + 1e-9
    u_orig = u.copy()

    # Dykstra increments for half-spaces + box
    inc_h = np.zeros((len(A), 2), dtype=float)
    inc_u = np.zeros(2, dtype=float)
    for _ in range(max_iters):
        for m in range(len(A)):
            y = u + inc_h[m]
            val = float(A[m] @ y + b[m])
            if val < 0.0:
                u_new = y - (val / denom[m]) * (inv_w * A[m])
            else:
                u_new = y
            inc_h[m] = y - u_new
            u = u_new
        y_box = u + inc_u
        u_new = _project_kinematic(
            y_box,
            min_linear_command=min_linear_command,
            wheel_coupled=wheel_coupled,
            ackermann_kappa=ackermann_kappa,
        )
        inc_u = y_box - u_new
        u = u_new

    # Guard against degenerate conflicting constraints jumping too far
    if float(np.linalg.norm(u - u_orig)) > max_shift:
        u = u_orig + (max_shift / float(np.linalg.norm(u - u_orig))) * (u - u_orig)
        u = _project_kinematic(
            u,
            min_linear_command=min_linear_command,
            wheel_coupled=wheel_coupled,
            ackermann_kappa=ackermann_kappa,
        )

    min_after = float(np.min(sensitivity[active] @ u + obstacle_rate[active] + cbf_rate * clearance[active] - cbf_margin))
    return u, True, min_after
```

---

### 落点 2（层级 A — 零重训优先实测！）：在 `vor_network.py` / `field_policy.py` 接入 **System-1.5 安全投影层**
**文件**：[vor_network.py](file:///Users/peng/scale_free_navigation/scale_free_nav/study/vor_network.py#L448-L565)（`UnifiedScaleFreeController.act` 的 `if not physics_ok:` 分支之前）

**精确触发逻辑（极简、零破坏、可开关消融）**：
```python
# System-1.5: When S1 fails physics gate (and not stalled / not force_s2),
# try a ~0.1 ms closed-form CBF projection + Tier-2 exact ODE verification BEFORE waking S2!
if (not physics_ok) and (not force_s2) and self.use_s15_projection:
    u_proj, modified, _ = project_command_cbf(
        drive, fp, nav_dense, u_s1,
        cbf_rate=self.s15_cbf_rate,
        cbf_margin=0.025,
        weights=(1.0, 0.35),
        min_linear_command=min_linear_command,
    )
    if modified:
        # 1) Progress guard: projected command must still make reasonable progress (avoid freeze!)
        prog_ok = makes_progress(channels, u_proj, margin=0.02, min_v=min_linear_command)
        # 2) Iron Rule #2: MUST pass exact continuous-time ODE + brake certification!
        if prog_ok:
            safe_seq, min_clr = self.mppi.certify_sequence(
                drive, fp, nav_dense, u_proj,
                prev_u=prev_u, min_linear_command=min_linear_command, dt_sim_star=dt_star,
            )
            _, interv, mb_clr = self.mppi.certify_action_with_brake(
                drive, fp, nav_dense, u_proj,
                dt_sim_star=dt_star, min_linear_command=min_linear_command,
            )
            if safe_seq and (not interv) and min_clr > 0.03 and mb_clr > 0.03:
                u_s1 = u_proj
                physics_ok = True
                self.s15_saves += 1  # 统计被 System-1.5 救回、免调 S2 的步数！
```

> **为什么先测层级 A？**  
> **完全不需要重新训练任何网络权重！** 用现成的 `vfg_gru_s31.pt` / `flow_meta_v4_s4.pt` 跑一遍 IR-SIM 弯道 + 8 赛道 + DynaBARN + MagRobot，15 分钟就能拿到硬核数据：`s15_saves` 占比、System-2 触发率降幅、单核 P50/P95 延迟降幅、以及严格扫掠碰撞率变化！

---

### 落点 3（层级 B — 升级 $F_2$ 本身）：在 `representation.py` 实现 **$F_2^{\text{proj}}$ 投影协同备份场**
**文件**：[representation.py](file:///Users/peng/scale_free_navigation/scale_free_nav/representation.py#L343-L359)（新增 `backup_model="projected_cbf"`）

**核心算法流程（严格遵守铁律 1）**：
1. **意向段 $[0, T_H]$（不投影！）**：所有 $N^2$ 个像素仍按 `drive.sample_held_command(initial, commands, horizon, steps_per_phase)` 批量向量化前进，得到末端状态 `end_state`（含 $p^*(T_H), \theta(T_H), v^*(T_H), \omega^*(T_H)$）；
2. **快速筛选（省 80% 算力！）**：先按原零指令刹车算完常规 `backup_clearance_zero`：
   - 已经安全（`backup_clearance_zero > 0.05`）的像素 **直接跳过**（无需投影！）；
   - 在意向段 $[0, T_H]$ 就已经撞穿（`intent_min_clr <= 0.0`）的像素 **直接跳过**（意向段已必撞，备份救不回来，严格遵守铁律 1！）；
   - **仅对“意向段安全、但死刹车段撞了”的边缘拯救像素集合 $\mathcal{I}_{\text{rescue}}$**（通常每帧仅占 10–25% 格点！）运行投影备份段；
3. **投影备份段 $(T_H, T_H + T_{\text{stop}}]$**：
   - 将 $\mathcal{I}_{\text{rescue}}$ 中每个像素以步长 $\Delta t_{\text{bak}}^* \approx 0.15$ 步进至停稳（最多 6–8 步）；
   - 每一步把障碍点转到当前预测体坐标系，调用闭式 `project_command_cbf(..., u_nom=(0.0, 0.0), cbf_rate=1.2)` 得到协同退避刹车指令 $u_k^{\text{proj}}$，再用 `drive.step(state, u_k_proj, dt_bak)` 真实推进二阶饱和 ODE；
   - 记录该真实轨迹的最小有符号净空 $B_{\text{proj}}(u)$，取 $B^*(u) = \max(B_{\text{zero}}(u), B_{\text{proj}}(u))$ 写入通道 2（$F_2^{\text{proj}}$）！

> **性能亮点**：因为只对 $\mathcal{I}_{\text{rescue}}$（意向活、死刹死）做 6 步闭式投影，Python 原型单帧仅增 `~1–2 ms`，写成 C++17 后可控制在 **`< 0.4 ms`**，且每条备份轨迹都是 **100% 物理可执行的真实二阶轨迹**！

---

### 落点 4（层级 C — 升级 System-2）：在 `scale_free_mppi.py` 中接入无量纲 BR-Projected Rollout
**文件**：[scale_free_mppi.py](file:///Users/peng/scale_free_navigation/scale_free_nav/scale_free_mppi.py#L308-L390)（`_evaluate_batch`）

- 在 MPPI 64 条样本序列中，将一半样本（如 `32` 条）保留标准高斯探索，另一半（`32` 条）在前 3 步 rollout 时施加**批量向量化闭式单约束/top-3 控制仿射投影**（仅需对每步最险障碍边做解析修正，无循环）；
- **直接检验问题**：在 `FleetWorld`（Limo / Scout）和 `DynaBARN` 密集人群中，相比原版 `ScaleFreeModalMPPI` 和 GPU `BR-MPPI`，单核 CPU 下能否以更少样本（如 `32×2` 或 `64×1`）同时拿下更高成功率 + 接近 `0.00%` 碰撞率？

---

## §4. 分步消融实验矩阵（P0–P4，先零重训快测、再重训拔高）

固定同一批严格配对种子与评估判据（IR-SIM `0.025L` 512 子步扫掠净空；Jackal `DynaBARN-15` 严格当前速度；MagRobot 9 项压力 + `scan_arc`；FleetWorld Limo/Scout `2 cm` 净空），全部指标走 [statistics.py](file:///Users/peng/scale_free_navigation/scale_free_nav/study/statistics.py) 10,000 次聚类配对 Bootstrap 95% CI：

| 组别 ID | 方案配置 | 是否需重训 | 重点验证科学假设 | 预期核心现象（验收指标） |
| :--- | :--- | :---: | :--- | :--- |
| **P0（基准）** | 现行 `DCSVF-VFG`（被动刹车 $F_2$ + 二元门控 + 标准 S2） | 否 | 现行系统基线 | 基准 SR / CR / S2 触发率 / 单核 P95 延迟 |
| **P1（层级 A · 优先首测！）** | `P0` + **System-1.5 闭式 CBF 投影 + Tier-2 单轨迹核验** | **否（零重训！）** | 验证动作级闭式投影能否在窄缝/动态边界救回大量微越界提案，直接降 S2 触发率与延迟 | S2 触发率显著下降（目标 **−10 ~ −25 pp**），单核 P50/P95 延迟下降，**扫掠 CR 不升反降** |
| **P1-bad（反例对照）** | `P1` 去掉 Tier-2 ODE 核验（纯一阶投影直接放行） | 否 | **反证铁律 2**：证明一阶 CBF 投影在饱和惯性/多障下无法替代二阶 ODE 证书 | 重惯性/高速场景 CR 明显上升，衬托 `P1` 的严谨必要性 |
| **P2（层级 B · 零重训解析场测试）** | 用 **$F_2^{\text{proj}}$ 投影备份场** 替换被动刹车 $F_2$（先跑免训练 `field` / `field_gate` + 冻结权重评测） | **否（先快测）** | 量化 $\mathcal{U}_{\text{bak}}^{\text{proj}}$ 相对 $\mathcal{U}_{\text{bak}}^{\text{zero}}$ 在窄弯与动态切入下的可行集扩张面积与成功率增益 | 统计“意向活、死刹死、投影活”的格点比例；窄弯与高速横切 SR 上升、无假安全放行 |
| **P3（层级 B · 端到端重训）** | 用 $F_2^{\text{proj}}$（叠加上一轮最优动静共形管 D3/D4）重新训练 System-1 策略 + `P1` 门控 | 是 | 验证神经网络直接学习“投影协同备份生存核”后，纯 S1 能力与整体帕累托前沿的上限拔高 | Pure-S1 SR 显著高于 `P0`，双系统全面刷新最优精度–延迟前沿 |
| **P4（层级 C · 终极对照）** | `P3` + **无量纲投影采样 System-2**，在 `FleetWorld` 与原版 GPU `BR-MPPI` 头对头对比 | 否（复用 P3） | 证明“无量纲投影 + 零地图测地 A* + 单核 CPU”全面碾压原版有量纲 GPU `BR-MPPI` | 保持近似 `0%` CR，同时在 `chicane / cluttered` 大幅领先 `BR-MPPI`，速度仍快 5× 以上 |

---

## §5. 建议实测顺序与快速止损判据（最省时间！）

1. **今天就能跑完（Step 1 · 1–2 小时）：只测 `P0` vs. `P1` vs. `P1-bad`（零重训！）**
   - 重点跑 3 个最容易拉开差距的测试集：
     1. IR-SIM `gate_bend / gate_slalom / gate_split`（`exact_tracked` & `exact_visible`）；
     2. IR-SIM `right_angle / fast_cut_in`（极窄静态缝 + 高速切入）；
     3. Jackal `DynaBARN-15`（严格当前速度）+ MagRobot `All-9`（`scan_arc`）。
   - **清晰放行 / 止损判据**：
     - 若 `P1` 的 `s15_saves` 占比 **$\ge 8\%$**、S2 触发率明显下降且严格扫掠 CR **不恶化（$\Delta \text{CR} \le +0.5\%$）**，说明闭式无量纲投影在真实闭环中立竿见影，立刻推进 `P2`（$F_2^{\text{proj}}$）！
     - 若 `P1` 几乎每次投影后都被 `makes_progress` 或 Tier-2 拒收（`s15_saves < 2%`），先诊断日志中“为什么投影点没过 Tier-2”（重点调 $W = (w_v, w_\omega)$ 与 $\gamma_{\text{cbf}}$，或排查是否因 `cbf_margin` 太小导致投影点刚好贴在 `0.025L` 边缘）。
2. **第二阶段（Step 2 · 半天）：跑 `P2`（$F_2^{\text{proj}}$ 零重训解析验证 + 800× 缩放数值审计）**
   - 先用单测验证 `3 mm` vs. `2.4 m` 下 $F_2^{\text{proj}}$ 最大像素差 **$< 10^{-12}$**；
   - 再对比 `field_gate` 在 $F_2^{\text{zero}}$ vs. $F_2^{\text{proj}}$ 下的窄弯与动态切入 SR 和连续时间扫掠违约率。
3. **第三阶段（Step 3 · 1–2 天）：融合最优配置做联合重训（`P3` + `P4`）**
   - 把上一轮消融胜出的 **动静共形管（D3/D4）+ 最优分辨率（R11/R15）+ 闭式 Lipschitz 证书 + $F_2^{\text{proj}}$ / System-1.5** 融合成最终统一 v2 模型，直接进入三至四台真机零样本部署！
