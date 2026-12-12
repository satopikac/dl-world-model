# 新机器与 Codex 交接

最后状态为暂停训练。先看 [7 页报告](course-detailed.pdf)、[历史对话](CONVERSATION.md)、[实验日志](experiments.md)、[扩展协议](ab_evaluation.md)。历史聊天只作研究背景，原电脑的 D 盘路径按仓库根目录替换。新聊天不会自动继承旧线程。建议在仓库内给 Codex 发送以下消息。

> 请先读 HANDOFF.md、CONVERSATION.md、README.md 和 experiments.md，核对新机器环境与 W2_17 断点。主实验不要重跑。先报告检查结果，等我明确要求再恢复 A/B 训练。报告保留扩展结果空白至数据齐全。

## 已有内容

- 15 个正式模型、训练配置、每轮日志、原始预测、逐样本评测、统计图、报告与视频都已保存。主实验用 20,000 条轨迹，每条两个视图，测试与历史配对另算。原始轨迹和视频由种子生成。
- 扩展 A 为固定色，权重 1/2/5/10/20/50/100。P 和 W 是已有 1 和 10 两个端点。扩展 B 在随机配色下比较 5 种掩码。P/W 六份跨域评估已完成，results/ab* 只是部分结果。不要把它们当作完整 A/B。
- 新训练仅 W2_17 完成第 4 轮，下一轮为第 5 轮。runs/ab/W2_17/latest.pt 保留优化器及 CUDA 随机状态。无其他新增模型完训。代码快照及 SHA256 存在对应目录。
- 省去重复 ZIP、缓存、冒烟训练目录、已完成模型的中间优化器状态和可重建的大背景数组。重制视频前执行 python restore_backgrounds.py，再执行 python video.py。查看成片无需重建。

## 新机检查

原环境 Windows、Python 3.9.23、torch 2.8.0+cu129、numpy 1.21.5、matplotlib 3.5.1、Pillow 11.3.0。使用适配新 GPU 的 CUDA PyTorch，确认 torch.cuda.is_available()。旧 ps1 的解释器路径仅适合旧机。优先在已激活环境中直接运行 python。图表和视频还使用微软雅黑、FFmpeg。报告使用 Typst 0.14.2、宋体和黑体，运行 typst compile course-detailed.typ course-detailed.pdf。

1. 首次训练前 python check_migration.py 核验快照。python verify.py 和 python ab_verify.py 可在 CPU 上检查已有指标。不要对有哈希约束的文件做换行转换。
2. ab_train.py 会严格比较配置，包含 GPU 名和 torch 版本。若新机器不匹配，先备份 W2_17 到 runs 之外，确认代码哈希和训练超参数完全一致。保留原 config.json 副本，记录换机点和新硬件，仅在续跑工作副本的配置中同步 gpu、torch 两字段。换设备不承诺逐位相同。若版本、精度或 RNG 不兼容，使用独立目录重训并明确区分，不能覆盖旧断点。
3. 用户要求恢复后，从仓库根目录运行 python -u ab_train.py。默认顺序从 W2_17 续跑，共 30 个新增配置。完成后依次运行 python ab_finish.py 和 python ab_summary.py。不要在未启动训练时启动 --watch。全量应有 36 个模型种子目录，其中 6 个沿用主实验权重。
4. 核对指标后再更新 extensions.typ、discussion.typ 与摘要，重编译检查。原报告保留为基线。若新增未完成断点，提交时注意 .gitignore 默认排除 latest.pt，仅本次暂停的 W2_17 例外。
