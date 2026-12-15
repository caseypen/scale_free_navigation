# 研究交接 · 给接手的模型或研究者

**任务边界** 继续在本仓库内做仿真、实验分析与中文报告。目标是判断跨尺度导航能否支撑 Science Robotics 等期刊的机制性贡献。用户有动捕、周的俯视系统、Scout 和磁机器人。速度视作可提供，保留观测范围、同步与误差的敏感性试验。尚未授权本轮运行真实机器人。不要发外部消息、上传数据、推送仓库或改写相邻 EXACT-mppi。请直接在本仓库维护 [结题报告](FINISHING_REPORT_ZH.md)、本文件、[设计记录](protocol_zh.md)及可复现实验。结果按证据写，保留负结果。

## 交接点　2026 年 12 月 13 日晚

本机和两个远端队列均结束，输出已回收到本仓库。最后两个日志为 `runs/study/progress_pull.log` 与 `runs/study/finalize_progress.log`。已完成 442 组、539,515 条记录和 144 份训练记录。统计表共 1,057 个条件、1,076 个对比，单核及组件计时摘要 178 条。61 项测试通过。**不需要重跑已有队列。** 后续会话不会自动启动，接手时先看 [研究快照](RESEARCH_SNAPSHOT_ZH.md)、[结题报告](FINISHING_REPORT_ZH.md) 和 [拟稿](MANUSCRIPT_ZH.md)。本地压缩包 `runs/study/publication_kit.zip` 含阶段成果、代码、原始教师与两组已训练的候选学生模型。它不含第三方地图、训练锚点和全部原始运行目录。

## 值得接着解决的问题

1. **进度与风险分开处理。** 磁仿真移动目标组手工进度规则减少超时，同时规划比例提高，碰撞也有上升。保留主版本 `s1_gate`。在新仿真生成相同起始观测的短时分支，让学生和规划器分别执行，比较净空、相对目标的接近速度和计算开销。尝试训练一个轻量网络预测何时重规划有净收益。标签只用训练分支的未来，线上只看已有场和时序。切勿在已用于选型的 907000 至 910000 批次继续调参数后称为独立测试。
2. **分离进度与信息瓶颈。** 在相同的局部观测上，比较原学生、原 hybrid、按固定比例触发的门控、已有进度法、学习门控与纯 MPPI。按布局、日程与权重配对，固定或分层报告真实计算时间。若转弯技能在等计算约束下仍保留，才将新增门控提升为主候选。
3. **等周老师提供资料后接入离线回放。** 先获得动捕与俯视时间戳、轨迹和驱动响应。将无量纲时延及能力值带入现有仿真，用一个平台预测另一平台。设计见 [周二提纲](ZHOU_BRIEF_ZH.md)。当前仅运行仿真。

## 代码与证据索引

| 研究问题 | 本地入口或模型 | 在 conditions.csv、contrasts.csv 查找的 panel |
|---|---|---|
| 学习闭环动作 | `examples/collect_turns.py`、`runs/study/student_strict/s31.pt` | distill_pooled_s1_gate、distill_fork_s1_gate |
| 同数据同架构制动通道 | `examples/train_routing.py`、`runs/study/route13/field_s31.pt`，去制动为 local_s31.pt | route_cut_s1、route_turn_s1、route_turn_s1_gate |
| 直接跨平台迁移 | `examples/study_magrobot.py`、`examples/study_dynabarn.py`，均加 --transfer | frozen_dynamic_goal、frozen_dynabarn |
| 进度条件 | `scale_free_nav/study/field_policy.py` 的 makes_progress，`progress_gate`，解析对照 `analytic_progress_gate` | progress_turn、progress_dynamic_goal、progress_dynamic、progress_dynabarn |
| 计时 | `examples/study_student_latency.py`，独立绑核和计时 | 单查 timing.zip 与 tables 下的时延表 |

31、47、83 是三份权重。学生独立执行用 `s1`，学生加规划用 `s1_gate`，均须指定对应检查点。命令行的 `field_gate` 是解析法。在路由试验中 field 是神经网络，local 移掉第 3 个输入通道。主候选模型的完整试跑命令见 [恢复说明](resume_zh.md)。统计中 success 与 swept_clear 分开。DynaBARN 和磁仿真沿用各自原生终点。脚本、源数据、训练摘要和绘图的依赖顺序在 [复现说明](reproduction/README_ZH.md)。

## 机器与断点

1. 从本仓库根目录检查 `git status --short`。初始版本为 `7a93c556c64768aa0ddce1fefa9b67ac32a0bdba`，新代码可能尚未提交。保留现有工作。运行记录和机器信息只在本机 `runs/study/progress_zh.md`，不要把私有主机地址、账号或密钥复制到可发表材料。
2. 对每台机器先核对 `ps -u "$USER" -o pid,etime,args | grep '[e]xamples.study_'` 及相关日志末尾。最后两批远端源码目录为 `~/scale_free_navigation_study_20261212_0205/eve13`，其中 runs 软链到上层同名目录。上层旧源码不完整，继续实验应将当前本地源码同步到另一个独立的新目录。每个批次的命令在本机 `runs/study/plans/批次名.sh`。禁止对同一输出目录同时重跑，切勿停止他人的进程。远程任务为独立进程，断开界面后可能仍在运行。机器重启后不会自动重启。不要假定会话仍有上一个模型的工具变量。
3. 本机 Python 位于 `$HOME/miniconda3/envs/mppi/bin`，远端位于 `$HOME/.venvs/dcsvf/bin`。加到 PATH 最前。执行以下命令检查数据完整性。若机器或 Python 版本不同，在新目录运行全批，不要混合残缺文件。

```bash
export PATH="$HOME/miniconda3/envs/mppi/bin:$PATH"
export PYTHONPATH=. OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg
python -m pytest -q
python - <<'PY'
from pathlib import Path
import json
for f in sorted(Path('runs/study').glob('*/episodes.jsonl')):
    p = f.parent/'config.json'
    if not p.exists():
        continue
    want = json.loads(p.read_text()).get('count')
    got = sum(row.endswith(b'\n') for row in f.open('rb'))
    print(f.parent.name, got, want, 'OK' if want == got else 'CHECK')
PY
```

4. 若今后有新任务，按批次回收已完成的远端目录，包括 config.json 与 episodes.jsonl 和日志。用 rsync 的相对路径功能，只拷本轮指定输出目录，勿使用 --delete。核对 sha256、行数、场景键、传感器、随机数、动作界限和课程。原脚本使用 --resume，自动检查顺序、部分行、参数和权重，允许改变并发数。见[恢复说明](resume_zh.md)。脚本不会判断控制逻辑是否变化，改变方法后换目录和种子。
5. 原始训练文件、实验日志和权重位于 git 忽略的 `runs/study`。新模型如在另一台机器上仅拿到 git clone，请索取归档的原始数据或按复现说明重新生成，不得虚构缺失数据。外部世界取自 `../EXACT-mppi/third_party/barn_official`，已有 v4 锚点原件在 `../EXACT-mppi/outputs/dcsvf/barn_flow_v4_meta/meta_anchor_buffer_v4.npz`。

## 代码地图

- `scale_free_nav/study/crossings.py` 与 `examples/collect_crossings.py` 定义合成课程和教师。两种分布各 1024 回合，训练 631000–632023。训练入口 `examples/train_crossings.py`，各模型参数、输入哈希和检查点哈希见 `runs/study/ft_*/s*.json`。新模型主要比较 BC 与 Flow、去可行性场、去极坐标、去显式动力学输入、从头训练与刹车样本重加权。微调种子 31、47、83 共用初始资产。
- `examples/study_irsim.py` 调用 `scale_free_nav/study/evaluation.py`。s1 为纯神经控制，warm 为强制网络提案后规划，hybrid 自适应，cold 无神经提案，reflex 只跟踪目标。sensing.py 定义传感器，risk.py 定义让行与减速，ledger.py 负责断点。课程在 `scale_free_nav/envs/irsim_courses.py`。
- `scale_free_nav/online_id.py` 和 `examples/study_identification.py` 负责离线激励与延迟辨识。闭环辨识用 study_irsim 的 estimators、drifts。MagRobot 入口 `examples/study_magrobot.py`，警告放置失败后走备用采样，自 840000 起通过 random.seed 固定，务必比较 scene_hash。DynaBARN 入口 `examples/study_dynabarn.py`。
- 重要规则是不要把训练池称作未见测试，辨识误差和导航成败分别统计，报告干预率与时间成本，避免用批量并发耗时作实时性承诺，保留局部观测与外部轨迹的区别。710xxx–719xxx 仅开发。试跑 pilot、iddev、mag_invalid、test_collect 有中断或配对问题，不能混入分析。

## 数据使用注意

以 [研究报告](FINISHING_REPORT_ZH.md)、[实验协议](protocol_zh.md) 和 [复现说明](reproduction/README_ZH.md) 为准，前期 12 月 12 日的快照仅用于追溯。如以后另开队列，按本地 `runs/study/progress_zh.md` 最后一节和对应日志核对。私有机器配置和训练权重不进入公开报告。两台机器均只可运行本项目仿真。任务完成以后不要循环重跑。

- 训练、评估和校准分开。用 `examples/export_study.py` 中的 BLOCKS 锁定范围，不能从 `runs` 递归搜索合并。未结束的组不能进分母。重算报告统计不需要私有服务器或训练数据。
- 改动论文主张时检查 `tables/contrasts.csv` 的同场景差值区间。跨权重时先在每个环境内平均。禁止把同一场景的不同策略、权重、时间帧和标定轨迹算作独立样本。
- 以受限观测、公平计算预算、完整几何的扫掠净空、命令和感知分别延迟为准。尺度一致性检查和磁模拟器迁移分别解释。确认已有模型的输入和动作下界后再做新仿真。
