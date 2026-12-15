# 复核与复现

从项目根目录执行下列命令。所有新增源码都在当前仓库。第三方训练数据、权重、本机工作日志和登录信息没有打包进公开结果。完整的原始工作目录为本机 `runs/study/`。

## 仅核对统计结果

不需要访问服务器、原始世界文件或训练权重。使用 Python 3.10 及项目依赖，根目录在导入路径中。建议先输出到临时目录与随附表格对照。

```bash
export PYTHONPATH=. OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLBACKEND=Agg
python -m examples.summarize_evidence --out runs/check_tables
diff -u reports/simulation_study/tables/analysis.json runs/check_tables/analysis.json
python -m pytest -q
```

- `../source_data/manifest.csv` 逐项列出原始日志、归档内容 SHA-256、起始种子、数量和权重摘要。各 ZIP 中每个 JSONL 的第一行是配置，其余每行一个记录。程序会重验成员列表、摘要和行数，拒绝重复和未配对记录。并发耗时剔除。原始日志与便携数据格式不同，摘要不能互换。
- `conditions.csv` 是单臂，`contrasts.csv` 是 method 减 reference 的同场景配对差，比例乘 100 得百分比或百分点。场景标识含任务、分层、种子、外部运动、前进限制等。先对权重取平均，再按场景种子整组重采样 10,000 次。DynaBARN 改按地图重采样。区间为百分位数 2.5% 和 97.5%，未校正大量次要比较。少量训练种子只做敏感性检查。交叉重采样列与固定权重列不能互换。
- IR-SIM 的 success 为仿真器离散到达，clear_success 另要求步末全几何净空至少 0.025L。swept_clear 使用整个区间的插值净空下界，swept_free 要求下界大于 0。两者都要求已经到达。swept_possible 使用上界。几何审计不反向参与控制。DynaBARN 用其严格判据，磁仿真使用各自的终止条件。不同平台不能合并成一条成功率。
- success_time 的差值只取双方都成功的配对。IR-SIM 的 time_penalty 将失败记为 27 个特征时间，单位 T*=L/V。磁仿真和 DynaBARN 用秒。s2_step_rate 按总步数加权，s2 先算各回合触发比例。训练、标定、系统辨识序列和控制步均不增加独立场景数。
- `subgroups.csv` 可查各课程和训练种子。`timing.zip` 独立保存单核原始步耗时和摘要，组件和磁仿真仅有摘要。原始磁模块的门控计数存在问题，仅纳入修正后单独测量的结果。`traces.json` 为固定选择规则下的逐帧重放，不能用于计算总体效果。

## 已有原始日志时重新打包

```bash
python -m examples.export_study
python -m examples.summarize_evidence
python -m examples.export_latency
python -m examples.replay_study
python -m examples.figure_study
```

导出前会检查预期全因子组合、完整性、权重和输入哈希、场景配对及一次独立重复。部分导出请另外指定 `--report runs/partial`，避免覆盖完整清单。复盘时还需原始 BC 检查点。网页 `REPLAY_ZH.html` 可直接离线打开，无需安装依赖。

## 从头训练与仿真

请在新工作目录运行。脚本按项目根目录组织路径。默认从相邻的 `../EXACT-mppi` **读取** v4 的锚点池、s4/7/11/19/23 检查点与 `third_party/barn_official` 官方地图。可用环境变量 SFN_META 指向另一处 v4 元数据目录。未提供这些输入时仍能复核随附的便携数据。默认训练用 CUDA，原始 CPU 集群各自使用 PyTorch 2.13 或 2.15，编译加速还需 C++ 编译器。跨编译器、架构和数值库的闭环轨迹可能不同，应报告实际哈希。

1. 从 `reports/simulation_study/reproduction` 拷贝全部 shell 文件至新工作目录的 `runs/study/plans`。运行 `training_inputs.sh`，它会准备权重、480 条独立标定轨迹、两组各 1024 次教师尝试和 30 次早期训练。它不覆盖已有训练目录。继续运行 paired_mix、paired_target、rep_a、rep_b 四份脚本，得到 18 次头部配对训练和 69 次从头表征训练。详细参数和数据摘要随 `training.json` 提供。三个训练种子不是三套独立预训练。
2. 评估分组由 `examples/export_study.py` 的 BLOCKS 指定。下面的命令按组顺序执行，每一项均可单独运行。单台机器按 CPU 和内存降低脚本中的 --workers，不要让多个进程写同一结果。旧版日志须保留配置。训练资料和试验结果依赖不同，不能单独拷贝一个 JSONL 后声称可完整重跑。

```bash
mkdir -p runs/study/plans
cp reports/simulation_study/reproduction/*.sh runs/study/plans/
set -e
for tag in training_inputs paired_mix paired_target rep_a rep_b; do
  bash "runs/study/plans/$tag.sh"
done
bash runs/study/plans/distill_train.sh
bash runs/study/plans/routes_train.sh
for tag in $(python -c 'from examples.export_study import BLOCKS; print(*BLOCKS.values())'); do
  bash "runs/study/plans/$tag.sh"
done
```

3. 在机器空闲时单独执行 latency_full、matched、timing_cost 和 student_time。默认绑核 4，可按机器调整 SFN_CPU。环境观测、通信、仿真执行和模型加载不在所报控制器耗时中。最后运行上面的五条打包命令。闭环计时与共享观测计时的样本分布不同，不能直接相减。

## 追加的闭环动作蒸馏

全量从头复现还需在运行 BLOCKS 循环**之前**执行 `bash runs/study/plans/distill_train.sh`。该脚本先按编号保存教师回合，使用硬链接形成三个数据子集，只在同一个文件系统内操作。相同模型与输入可按回合接续。训练目标目录需是新目录，已有完整权重的组会跳过。蒸馏使用的 768 次教师尝试和每种筛选策略的具体索引另存 `source_data/demonstrations.json`，不计入独立测试。对应评估脚本为 distill_test。

## 重新排版

PDF 取自研究报告 Markdown、原始帧和配对统计表。安装可选的 markdown、playwright、系统 Chromium 或 Google Chrome 与 Noto CJK 字体后，执行 `python -m examples.render_study`。脚本检查每页底部留白。数字叙述为人工核对，改变实验后必须相应修改正文。

动态障碍物估速的运动和其他命中误差记录在 `velocity.csv`。point 是每回合平均向量误差再跨回合等权，单位 mm/s，diff 是减去原两帧差分的差值。pooled_rmse_mm_s 单独按射线命中汇总。示范源和动作监督来自 `examples/collect_turns.py`。原始教师、学生和 12 份蒸馏权重在本地工作目录，不跨机复用临时路径。


## 动作场学生和进度判断

先用 distill_train 收集教师在仿真中实际执行的指令，再用 routes_train 从头训练 5 种输入、每种 3 个种子。运行 routes_cut、routes_turn 和 frozen_student 后，progress_turn、progress_magrobot、progress_dynabarn 采用全新随机种子，无需再训练。各命令在上述 BLOCKS 循环中各执行一次。训练记录中的 field 表示动作场加辅助量，local 另移除制动通道。分析中 field_gate 是解析动作，progress_student 是学生加进度判断。旧版表征实验里的 polar 表示删除极坐标分支，和新实验的 polar 含义不同。

论文主图用 `python -m examples.figure_study` 从统计表生成。PDF 第五页的动作格点来自 `source_data/braking_grid.json`，取全程净空达标的首条示范的第 0、10、20 步。重放使用 `examples/study_replay.html` 模板，随附网页可直接打开。本机排版命令为 `PYTHONPATH=.:runs/study/tools python -m examples.render_study`。其他机器若已安装可选排版依赖，可直接运行模块。

## 内部交接包

在有原始权重的本机可执行 `python -m examples.package_study`。本地生成 `runs/study/publication_kit.zip`，同时写入同名 .sha256 文件。解压到新目录后可用 `sha256sum -c SHA256SUMS` 核对包内条目，再运行 [短示例](../resume_zh.md)。包内包含教师 s4、3 份闭环蒸馏学生和 15 份输入对照学生的模型及脱敏训练摘要。未包含历史训练锚点、整套训练轨迹与外部 BARN 地图。无需这些训练资料即可使用随附权重跑 IR-SIM 短示例或重算主表。所有文件用于组内研究，尚未对外发布。
