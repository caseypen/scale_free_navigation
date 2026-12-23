# AGY 交接　多轮廓配对实验 20261223_01

用户已授权在旧图 smoke test 后推进 8 个正式 C 种子的多形状仿真。使用中文沟通，保留英文术语。仓库为 ~/scale_free_navigation，基线 9428fb3。两轮材料均在本地工作区，未自动提交或推送。保留上级 README、Theory v2 HTML 和相邻 shape_plan 目录。原训练、控制器与 217 份冻结源码不变。

**已全部完成，无待跑任务。** [完整结果](README.md) · [交互图](index.html) · [独立复核](results/verification.json)。1,152 个主键、6,912 条策略轨迹、13,824 条实体判分，48 条网络重放全部一致。主比较 TT − TB 为 −4.82 个百分点 [−11.00, +1.89]，静态 +2.60，Hybrid −12.24。LL 的主要问题为超时，训练与测试的参考点相对主杆位置不同。不要沿用早期 40 局方向来表述普遍收益。更密的复核未替换锁定结果。跨机合并的一个中间速度值存在 5.55 × 10⁻¹⁷ 浮点差，命令及判分完全一致。见 results/replicas.json。

## 证据与实验锁

- [运行前方案](PROTOCOL.md) 固定 TT − TB 为唯一主比较。两域等权，静态占一半，早晚横穿各四分之一。正号代表精确输入的指标数值更大，碰撞率为负向指标。T 代表后横梁，F 代表前横梁 T。12 组以实际实体为首字母，策略所见轮廓为第二个字母。
- results/lock.json 规范化内容 SHA-256 为 `9614fa0b78b20ba0488dc6e7e9feba42d8548d2684c35b89bdc7444d4686b27a`，已在本机和 cpeng 复算一致。试跑仅使用旧图，两机 12 组试跑哈希相同。144 条 B 可行参考均通过，无删图。旧开发 40 局、原 P0-3 的 27,648 局和本实验分别报告。
- 每个场景种子对保存一条压缩记录，包括 6 条输入轨迹、3 条同状态替换的首命令序列、12 个实体判分。组内真实碰撞优先，时间为 n × 0.15。相同输入共用命令前缀，实体各自终止。控制器计算所需的观测只包含可见命中点和其速度。临界案例的更密检测是事后诊断，不替换原判分。
- 原始轨迹位于 runs/theory_v2/shape_multi/20261223_01/raw/，不随 Git 提交。归档 CSV、实验锁、聚合结果、轨迹样例、逐记录哈希与脚本位于本目录。results/record_hashes.txt 记录解压后 record 的规范化 JSON 哈希，非压缩文件本身的校验值。
- 复现需要相邻 shape_plan 中的 shape_common.py 和 scenes.py。旧图试跑还需 shape_plan/results/episodes/，训练暴露复核需 shape_plan/check_training_shapes.py 与原始 BC、PPO 日志。复跑策略需要 runs/theory_v2/p03_main_v2/20261222_01 下的 freeze.json、weight_lock.json、formal/C*/ema_86.pt。主机 mppi 与 cpeng 的 ~/.venvs/dcsvf 环境为 Python 3.10.19、NumPy 2.2.6、PyTorch 2.13.0+cu130、Shapely 2.1.2。可用 SHAPE_PYTHON 指定解释器，使用单线程 CPU 推理。

## 复核命令

```bash
cd ~/scale_free_navigation
P=reports/theory_v2/p0_review/shape_multi
O=runs/theory_v2/shape_multi/20261223_01
# 无需模型、服务器或模拟器，仅仅读归档
(cd "$P" && sha256sum --check --quiet SHA256SUMS)
python "$P/review.py"    # 仅需 NumPy

# 旧图开发核验、权重与源码检查、原锁核对
bash "$P/run.sh" trial pilot
bash "$P/run.sh" trial freeze

# 完整续跑。逐记录核对后跳过已有项，只补缺失。请先确认没有并行写入进程
bash "$P/run.sh" trial run --workers 8
bash "$P/run.sh" analyze
bash "$P/run.sh" audit replay
bash "$P/run.sh" independent all 10
bash "$P/run.sh" audit check
bash "$P/run.sh" exposure
bash "$P/run.sh" diagnose
bash "$P/run.sh" publish
```

完整复跑若使用不同 NumPy 版本，independent 输出中版本元数据与浮点尾数可能不同。优先在单独副本复算，保留原始 SHA256SUMS。锁不一致时核对输入文件与环境，禁止覆盖原锁。若后续扩大请使用新目录和新的预先方案。

## 分片与回收

运行主机在本地及 cpeng。两台服务器的新隔离目录均为 ~/shape_v2_20261223_01，SSH 地址参见本机 runs/study/progress_zh.md 第 14 行。主机的 run-0、1、3、7.log 四片与 cpeng 的 run-ps.log 共覆盖 24 张底图。cpeng 以低优先级另补后续块（extra.log 与 tail-blocks.log）。同一记录主键只计一次，不能加总两台机器的日志行数。使用 rsync --ignore-existing 仅拉取 *.json.gz，跳过 .tmp，再以规范化哈希验证。若无法连接服务器，所有步骤可在主机单独续跑。

pangolin 的 Python 为 3.12，NumPy 为 2.5.5，仅用于独立几何复算。该机需 run.sh、independent.py、results/lock.json、scale_free_nav/dynamics.py 与相同相对路径下的 raw/。在隔离目录运行上述 independent all 命令，拉回 $O/independent.json.gz 即可在主机执行 audit check。
