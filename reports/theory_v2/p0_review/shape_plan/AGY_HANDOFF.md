# AGY 交接　等外宽 T 形对照

2026-12-23 · 仓库 `/home/pengchen/scale_free_navigation` · 基线 `9428fb3` · **Stage 0、40/40 闭环、独立判分及全新复跑全部完成。当前无待跑任务。**

用户希望用中文沟通，技术术语可保留英文。授权范围为 [原方案](README.md) 中的几何与单种子 smoke test。保留本地工作区供后续使用。本轮没有提交或推送，也未改原 217 个冻结源文件、主实验数据和权重。主文档 `reports/theory_v2/scale_free_principle_brief_zh.html` §5 末尾及上级 README 已加入入口。

## 先看这三份文件

- [RESULTS.md](RESULTS.md) 给出论文可用措辞、完整结果及局限。[index.html](index.html) 可离线打开，不依赖权重或服务器。默认展示 Hybrid 单侧柱的 G2 和 G4，可切换场景、组别、时间及 21 个输入场探针。
- [results/summary.csv](results/summary.csv) 列出 40 局。原始记录在 results/episodes/，每条为 `record` 加规范化 JSON 的 SHA-256。状态是 [x, y, yaw, v, ω]，命令是 [v_cmd, ω_cmd]。命令从 0 开始，状态多一个末端点。时间 t = 0.15 × 步号。sweep 是全程非负净空的区间，碰撞优先。
- [results/verification.json](results/verification.json) 含逐局独立判分、动作复算、相同输入组配对检查，以及 G2 轨迹上逐步换入 B、单层与同形状负对照的结果。主要比较为 G2（真实 T / 输入 T）与 G4（真实 T / 输入 B）。

## 无需模型的档案校验

在原始归档上先运行下列命令。SHA256SUMS 涵盖本目录脚本、文档、图表和逐局证据，排除清单自身。原始计时数据也在校验范围内。

```bash
cd /home/pengchen/scale_free_navigation
P=reports/theory_v2/p0_review/shape_plan
(cd "$P" && sha256sum --check --quiet SHA256SUMS)
```

## 完整复现与中断恢复

默认 Python 为 `/home/pengchen/miniconda3/envs/mppi/bin/python`，可用 SHAPE_PYTHON 指定。当前环境 Python 3.10.19、NumPy 2.2.6、SciPy 1.13.0、Shapely 2.1.2、PyTorch 2.13.0+cu130、JAX 0.6.2。使用 CPU、compiled 后端和单线程推理。不要用 Python -O 或 PYTHONOPTIMIZE 禁用断言。复现需要本地 `runs/theory_v2/p03_main_v2/20261222_01/` 的 freeze.json、weight_lock.json、formal/C101/ema_86.pt 和原源码。Stage 0 另读 `~/EXACT-mppi` 的 `0a7527b`，可用 EXACT_ROOT 指定该仓库。runs/ 和外部仓库不包含在这份归档里。

```bash
# 保持原始数据不动，在临时目录从零重跑几何、40 局、核验和可视化
bash "$P/reproduce.sh"

# 若原进程曾中断，仅补齐缺失回合，再重算独立判分与汇总
bash "$P/run.sh" smoke
bash "$P/run.sh" verify
bash "$P/run.sh" report

# 仅在需要重建全套证据时使用。会重写 Stage 0 和生成的报告文件
bash "$P/run.sh"

# 可选的训练分布审计，另需 BC 数据、attempt logs、全部 C 重置存档
PYTHONPATH=. /home/pengchen/miniconda3/envs/mppi/bin/python "$P/check_training_shapes.py" | diff - "$P/training_shapes.json"
```

- 原始实验锁的规范化内容哈希为 `0480869c9ef0bdf8c128a584c9283d458f64c54f44addfba58f5e106c5b0a312`。权重 SHA-256 为 `451b846b20cb948814e1c8f9a006e1c3b5cb21028180b09608b6bb245fa0e7f1`。若锁或回合校验报错，先核对源文件、环境和存档。不要删除原锁或原回合以绕过校验。重建缺失回合时计时及其哈希会变动。
- 已验证完整入口能复用全部 40 局。reproduce.sh 在空目录新跑的 40 局除计时外全部一致，Stage 0 JSON、fields.npz、锁、verification.json、交互页逐字节一致。原始训练形状复算也与存档相同。本目录 .gitignore 仅放行小型 results/fields.npz，避免提交时漏掉证据。
- 8 个 B 参考轨迹预检均通过，未删图。G1 至 G5 严格到达依次为 8、8、7、7、7，各 8 局。G3、G4 在同一 Hybrid 单侧柱图与同一移动圆盘碰撞，G5 在静态单侧柱低净空。1,659 步全部动作与状态重放误差为零，424,744 个姿态的另一套解析几何判分一致。
- 343 个 G2 原轨迹状态中，改用等外宽矩形有 282 步命令变化超过 10⁻⁶。相同 T 改用重叠矩形则均无变化。只接触的两矩形在内部接缝有快速 SDF 反例，当前采用单一八顶点环，底层实现问题仍在。禁止把结果写成任意新形状泛化或安全保证。

## 若之后获准扩大

保留这里的 4 张底图作为开发集。新实验另建路径、锁定新地图及横穿相位、使用 8 个训练种子并事先确定配对统计。独立修复与回归测试接缝问题时注意主实验源码锁。勿在旧锁下混跑新版本。旧矩形 SweepLog 与按车宽缩放地图的 BARN 不适合直接给 T 形判分。
