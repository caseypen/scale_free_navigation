# Theory V2 审稿核查与 P0 计划

先读 [九页研究计划](P0_zh.pdf) 或 [Markdown 版](P0_zh.md)。第 2、3、7 页对应理论主张与反例。第 4 至 6 页是实验设计与已有消融，第 8 页对应系统辨识和实机预测，第 9 页给出排期。原计划及其历史复算保留如下。复算使用现有日志，另跑了三个小型检查脚本。没有改训练代码或控制器，也没有将档案重跑当成新验证集。

**2026-12-23 多轮廓复验**　[8 种子配对报告](shape_multi/README.md)与[交互图](shape_multi/index.html)汇总 24 张新底图、6,912 条策略轨迹和 13,824 条实体判分。后横梁 T 的精确输入相对等宽外框为 −4.82 个百分点，95% 区间跨零。可用[交接说明](shape_multi/AGY_HANDOFF.md)复核。本组结果与正式 P0-3 分开报告。

**2026-12-23 开发集**　[T 形与等外宽矩形的 40 局配对仿真](shape_plan/RESULTS.md)已完成。可打开[离线轨迹与输入场](shape_plan/index.html)，或查阅[逐局记录](shape_plan/results/summary.csv)和 [AGY 复核说明](shape_plan/AGY_HANDOFF.md)。该单种子实验单独报告，不计入 P0-3 正式样本。

## 证据和代码索引

路径以项目根目录为准。理论及研究文稿位于 `reports/theory_v2/`，仿真输出位于 `runs/theory_v2/`。本目录保存结果和复算脚本。Git 忽略了 `runs/`，从逐局记录重新计算需要本地仿真日志，部分检查还需要原始数据和权重。

| 报告 | 主要数据目录 | 检查入口 |
|---|---|---|
| [scale_free_viability_theory.md](../scale_free_viability_theory.md) 第 121–153、175–196、220–293、297–365 行 | 公式 2.5、3.3、4.3、5.2 及相关定理 | scale_free_nav/dynamics.py、representation.py、scale_free_mppi.py |
| [cbf_projection_viability_plan.md](../cbf_projection_viability_plan.md) 第 250 行 | 被动与投影两条备份 | scale_free_nav/representation.py 第 1094–1176、1272 行起 |
| [phase2_zero_retrain_results.md](../phase2_zero_retrain_results.md) | stage_a、dyn_ablation、dyn_ablation_scalar_min、dyn_ablation_lex | scale_free_nav/study/field_policy.py 第 88 行起、study/vor_network.py |
| [phase3_retrain_ablation_results.md](../phase3_retrain_ablation_results.md) | phase3/eval_episodes.jsonl | examples/study_theory_v2_phase3.py、scale_free_nav/representation.py 第 934 行起 |
| [s15_hocbf_results.md](../s15_hocbf_results.md)、[p2_proj_field_results.md](../p2_proj_field_results.md) | s15_ablation、p2_ablation | examples/study_theory_v2_s15.py、study_theory_v2_p2.py 第 232–325、420–440 行 |
| [step4_occlusion_results.md](../step4_occlusion_results.md)、[p4_fleet_results.md](../p4_fleet_results.md) | step4_occlusion、p4_fleet | examples/study_theory_v2_occlusion.py、study_theory_v2_p4_fleet.py |
| [unified_v2_final_report.md](../unified_v2_final_report.md) | p3_unified，包括 audit、adapt、fleet 和 adapt_fleet 四份逐局记录 | examples/study_theory_v2_p3_unified.py 第 104、698、762 行 |
| [scale_free_principle_brief_zh.html](../scale_free_principle_brief_zh.html)、[future-plan.md](../future-plan.md) | rl_s1_sota_runN350ema，分 irsim、fleet、zhou、jackal 四份记录 | examples/bench_theory_v2_final_sota.py 第 395–447、476–489、677–686 行 |
| [future-plan.md](../future-plan.md) 第 3 节的等预算实验 | final_v2/domains 与 p3_unified/dataset_v2.npz | examples/train_s1_rl_ppo.py 第 391、479 行附近，scale_free_nav/study/sensing.py 与 study/crossings.py |

## 如何解读结果

- [contrasts.csv](contrasts.csv) 列出 66 项逐局配对差。差值为第一组减第二组，单位为百分点。first_higher 和 second_higher 记录各指标的数值大小，碰撞、接管和规划频率的上升不自动代表改善。含 mixed 的行只用来核对旧汇总。不同模拟器的同名指标可能含义不同。
- 脚本逐对检查条件键集合、键唯一性及可用的场景哈希。hashed_pairs 是该对比带哈希字段的记录对数。没有哈希时只能核对任务键。按数值场景种子聚类，数值相同的不同任务也一起重采样。各抽中簇按原记录数加权。区间反映此种重采样约定下的存档差异，不能代替独立训练重复或新布局复验。
- [interactions.csv](interactions.csv) 中 P2 的定义是完整追踪下投影减被动，再减去可见点下投影减被动。Phase 3 的定义是纯 S1 下 R11_D3 减 R-V1，再减去双系统下同一差值。两者都按四组共有条件配对。后者的区间包含零。
- [p2_thresholds.csv](p2_thresholds.csv) 与 [图](p2_thresholds.png) 对相同记录使用不同净空下界阈值。阴影表示逐点区间，未校正多重比较。只到达的结果与阈值为零的结果在这批数据上恰好相同。主阈值 0.025 L 沿用原报告。L 为机器人参考体长。
- [audit.txt](audit.txt) 另含 Stage A、800 倍数值检查、RunN 日志清单、Jackal 失败分布及 P2 结局分解。RunN 的四个文件共 2,570 条，扣除 Jackal 的 270 条为 2,300 条。后者含额外估速组和没有两两配对的展示例，不能看作 2,300 个独立场景。
- [regression/tier1.txt](regression/tier1.txt) 是固定提案的旧版误放行复现。[regression/details.txt](regression/details.txt) 给出数组形状、权重摘要、膨胀上限、迎面反例和温度检查。[regression/phase.txt](regression/phase.txt) 是随机来车起点触及生成器上限的计数。这些检查不能替代修复后的验证。details 脚本在无图形界面环境可能输出后端选择提示。
- [执行清单](tasks.csv) 以依赖关系而非编号排序。[标定方案](calibration/SYSID_zh.md)、[采集建议](calibration/采集建议.md)和[实机记录模板](evaluation/hardware_trials_TEMPLATE.csv)可分别查看。模板没有填入任何实测值。

## 复算命令

复核所用项目版本为 `38256cb3ff76cf10817652b85d87797386c3a96b`，RunN EMA 权重的 SHA-256 为 `bda765e84ffb7a75f1b2eae3cbea69a8b1324696167a4c14981f92036d0c6b14`。从仓库根目录运行，先激活项目 Python 环境。下面的命令在 Git 忽略的 `outputs/` 中生成新结果，保留本目录中的存档。复算统计表需要 NumPy 和原始逐局日志，画图需要 Matplotlib 和 Noto Sans CJK 字体。三个回归脚本还依赖本地项目扩展及相应档案。

```bash
cd "$(git rev-parse --show-toplevel)"
d=reports/theory_v2/p0_review
out=outputs/theory_v2/p0_review
mkdir -p "$out"
export PYTHONPATH=".${PYTHONPATH:+:$PYTHONPATH}" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -B "$d/audit_v2.py" --output-dir "$out" > "$out/audit.txt"
for name in contrasts interactions p2_thresholds; do
    diff -u "$d/$name.csv" "$out/$name.csv"
done
python -B "$d/plot_thresholds.py" --output-dir "$out"
python -B "$d/regression/tier1.py"
python -B "$d/regression/phase.py"
python -B "$d/regression/details.py"
python -B "$d/calibration/check_profiles.py" --example
```

如需检查自己的实测参数，复制 [标定模板](calibration/calibration.csv) 到 `$out/calibration.csv`，填入测量结果后执行下列命令。该脚本只换算参数并标出裁剪，不执行辨识或下发控制。

```bash
python -B "$d/calibration/check_profiles.py" --csv "$out/calibration.csv"
```
