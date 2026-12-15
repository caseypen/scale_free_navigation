# 可复现实验台账、校验哈希与实机衔接路线（`CONTINUE_ZH.md`）

**最后更新**：2026-12-13（Wave 4 终版全一致回归已全部同步本地，65/65 单元测试通过，四张发表级矢量主图与统计表已冻结）。

---

## 一、冻结模型权重与 SHA-256 校验台账

| 权重文件 | 体积 | 用途与架构 | SHA-256 校验和 |
|---|---:|---|---|
| [vfg_gru_s31.pt](../../../runs/study/sr_unified/vfg_gru_s31.pt) | 2.2 MB | 统一主权重 Seed 31（`DCSVF-VFG` 主方案 & `VFG-GRU` 消融） | `032f1f5510ef3ebc21fc42f68adc45beceb09b8eab375379496266759b3df9f4` |
| [vfg_gru_s47.pt](../../../runs/study/sr_unified/vfg_gru_s47.pt) | 2.2 MB | 统一主权重 Seed 47（`DCSVF-VFG` 主方案 & `VFG-GRU` 消融） | `81ba68fe2f4becceb4e76a18567f257e650032bd477e110c5f9be3046b67633a` |
| [vfg_gru_s83.pt](../../../runs/study/sr_unified/vfg_gru_s83.pt) | 2.2 MB | 统一主权重 Seed 83（`DCSVF-VFG` 主方案 & `VFG-GRU` 消融） | `c0ddaad04f602f5d7134b7630c776d6b3605df5e0cfb1750308461dfb9cb17c1` |
| [vfg_mlp_s31.pt](../../../runs/study/sr_unified/vfg_mlp_s31.pt) | 2.2 MB | 无记忆 MLP VoR 消融 Seed 31 | `b3dc30ec77395af619f74040daf6d314e68dd918532b2434f5e0bbd7bfb42e34` |
| [vfg_mlp_s47.pt](../../../runs/study/sr_unified/vfg_mlp_s47.pt) | 2.2 MB | 无记忆 MLP VoR 消融 Seed 47 | `737d4286eb2745dd3c40f9ce76a6fe16e31b7a9e39238439bf6a1097497c97c3` |
| [vfg_mlp_s83.pt](../../../runs/study/sr_unified/vfg_mlp_s83.pt) | 2.2 MB | 无记忆 MLP VoR 消融 Seed 83 | `f9b38a9abcc6521d74fc4b09a48d3fcb3a9857bc2af69df9326c9f2e41375bf2` |
| [flow_meta_v4_s4.pt](../../../checkpoints/flow_meta_v4_s4.pt) | 2.6 MB | 前期 SOTA 基线（`Prior Hybrid v4`，16 步 Flow） | `9df54dd10e4b6a4a90dce74d14a784eadfebc48450815300b44405294cce9a50` |

---

## 二、严格不重叠的随机种子划分与本地落盘数据集清单

| 阶段 | 种子区间 | 本地路径（均已完成同步与完整性校验） | 规模 | 状态 |
|---|---|---|---|---|
| 训练池（动作场） | `631000–631895`, `636000–636127`, `637000–637639` + `anchor` | `runs/study/{anchor.npz, mix+target, sr_turns_guided, sr_moving_target}` | 248,714 帧 | 已冻结 |
| 训练池（反事实 VoR） | `638000–638159` | `runs/study/sr_cf_seq/cf_sequences.npz` | 200 序列 / 12,866 步 | 已冻结 |
| **评测 1：IR-SIM 复杂弯道** | `920000–920047`（salt `71023`） | `runs/study/sr_turn_{vfg_s*, gru_s*, mlp_s*, polar_s*, base, cold320}` | 432 局 × 14 方法 | Wave 4 终版 |
| **评测 2：IR-SIM 8 赛道留出** | `921000–921023`（salt `72019`） | `runs/study/sr_route_{vfg2_s*, base, cold320}` | 576 局 × 8 方法 | Wave 4 终版 |
| **评测 3A：磁机器人 5 任务** | `930000–930063` | `runs/study/sr_mag_{vfg_s*, mlp_s*, base}` | 320 局 × 9 方法 | Wave 4 终版 |
| **评测 3B：磁机器人 `orig100` & 尺度/腔道** | `0–99`, `2000+`, `2500+` | `runs/study/sr_extras/mag_schema_summary.json` | 2,100 局 | Wave 4 终版 |
| **评测 4A：Jackal BARN-10** | 官方 10 地图 | `runs/study/sr_extras_barn10/barn10_summary.json` | 80 局 | Wave 4 终版 |
| **评测 4B：Jackal DynaBARN-15** | `935000–935004` | `runs/study/sr_dyna_{vfg_s*, mlp_s*, base}` | 75 局 × 7 方法 | Wave 4 终版 |
| **评测 5A：异步在线系统辨识** | `940000–940023` | `runs/study/sr_online_id/episodes.jsonl` | 3,600 局 | 终版 |
| **评测 5B：跨平台失效标度律** | `945000–945399` | `runs/study/sr_scaling_law/{episodes.jsonl, summary.json}` | 800 局 | 终版 |
| **评测 5C：800× 物理不变性** | `950000–950023` | `runs/study/sr_scale800/{episodes.jsonl, summary.json}` | 720 局 | Wave 4 终版 |
| **评测 5D：单核 CPU 延迟** | 36 局乱序闭环（`taskset -c 4`） | `runs/study/sr_latency_1core/summary.json` | 11 方法 / ~3.1 万步 | Wave 4 终版 |

> **排除记录**：Wave 3 之前旧的 `sr_route_vfg_s*`、`sr_mag_gru_s*`、`sr_dyna_gru_s*` 属于加入防近终点停滞与进展可行性检验（`prog35_stop`）前的中间调试快照，已由同一份代码产出的 Wave 4 目录（`sr_turn_vfg_s*`、`sr_route_vfg2_s*`、`sr_mag_vfg_s*`、`sr_dyna_vfg_s*`、`sr_extras`、`sr_extras_barn10`、`sr_scale800`、`sr_latency_1core`）完整替代，不混入任何最终主表统计。

---

## 三、一键复现命令

```bash
cd <repo_root>
export PATH="$HOME/miniconda3/envs/mppi/bin:$PATH" PYTHONPATH=. OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg

# 1. 运行全套单元测试（应 65/65 全通过）
python -m pytest -q

# 2. 重新汇总全部 10,000 次聚类配对 Bootstrap 统计表并生成 4 张矢量主图
python -u -m examples.analyze_sr_next

# 3. 单独复现单核 CPU 实时延迟基准
taskset -c 4 python -u -m examples.study_sr_latency \
  --gru-ckpt runs/study/sr_unified/vfg_gru_s31.pt \
  --mlp-ckpt runs/study/sr_unified/vfg_mlp_s31.pt \
  --out runs/study/sr_latency_1core
```

---

## 四、实机启动前下一步里程碑（直接衔接 [SIM_TO_REAL_PLAYBOOK_ZH.md](SIM_TO_REAL_PLAYBOOK_ZH.md)）

1. **AgileX Scout（实验室动捕 + ROS2）**：执行阶段 0 的 60 秒 24 周期无障碍激励标定，录制真实动捕 + 轮速帧做阶段 1 离线回放审计，核实 `t_expose / t_cmd_send` 时钟同步与 `ConfidenceGatedID` 延迟收敛。
2. **周老师 6 mm 磁机器人（俯视视觉 + 磁场线圈）**：导出俯视追踪轮廓与时间戳流，离线核验本地 `scan_arc` 估速误差并标定撤场粘性滑行距离，确认无障碍开环前向 8 步停车误差 `< 0.05 L`。
3. **双平台预注册盲测**：严格冻结 `vfg_gru_s31.pt`（`vfg_analytic` 模式）不变，在两台实机上执行同构非凸 L 型弯道 + 跨尺度 $(\Delta d^*, \tau_{\text{obs}}^*)$ 相图实验，直接产出 *Science Robotics* 正文实机验证图（Figure 5/6）。
