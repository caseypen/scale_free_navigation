# 恢复或试运行

本轮汇总已完成。研究决策和新实验优先级见 [接手说明](CONTINUATION_ZH.md)，全量依赖见 [复现说明](reproduction/README_ZH.md)。本机或内部分发包解压后，使用项目依赖和 C++ 编译器，从仓库根目录试跑六个小场景，每个场景运行原门控和进度门控各一次。默认不会修改论文数据。

```bash
export PYTHONPATH=. OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLBACKEND=Agg
python -m examples.study_irsim --start 908000 --n 2 --courses gate_split \
  --policies s1_gate progress_gate --sensors exact_tracked --backend compiled \
  --forward --padding 0.05 --sweep 512 --planner-salt 61317 --workers 2 \
  --ckpt runs/study/route13/field_s31.pt --out runs/demo_field --resume
```

每次评估保留 config.json、episodes.jsonl。恢复时使用原命令加 --resume。程序会核对权重哈希、PyTorch 版本、实验参数和已完成的每一行，仅运行未完成的回合。允许改变并行进程数。没有换行符的最后一行会单独备份并重算。不要同时启动两个相同输出目录的作业。使用新版本前启动的旧作业没有文件锁，先查日志和进程。若改变控制器逻辑应使用新输出目录。

训练按数据分块和模型种子分别保存产物。已完成的检查点无需重训。中断在单个模型内部时在新目录用相同 --seeds 参数重训该种子，优化器中间状态不单独保存。机器重启不会自动启动任何任务。
