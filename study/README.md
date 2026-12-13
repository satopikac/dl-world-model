# 看见碰撞之前

[双栏论文 PDF](report/main.pdf) · [Word](report/main.docx) · [Typst 源码](report/source/main.typ) · [项目介绍](项目介绍.md) · [视频](videos/) · [数据表](tables/)

输入碰撞前 6 帧，自回归外推 10 帧。论文记录了 10 万条训练轨迹、100 轮、种子 17 的 10 组主实验，以及 5 万条、50 轮、种子 29 和 43 的 20 组对照。仓库根目录保留原版 15 组实验。不同训练预算分开分析。

## 已核验结果

|模型|高速碰撞 FDE，GRU|高速碰撞 FDE，Transformer|
|---|---:|---:|
|全图像素 P|16.56|16.59|
|前景加权 W|2.77|2.95|
|自编码器 A|16.51|16.41|
|联合表征 J|17.47|15.54|
|背景一致性 J+|5.32|6.79|

表中为 10 万条条件下，1,000 条高速碰撞轨迹在两种背景上的平均末帧误差，单位为像素。使用预测表征拟合的独立岭回归读出。种子 17 下的差异不能推断架构普遍优劣。

![碰撞前后的位置误差](figures/scale100_contact.png)

曲线按第一帧接触后画面对齐，横轴下方给出各点样本量，阴影为按轨迹计算的逐点正态近似 95% 区间。背景 A，绿色为前景加权。边缘帧只包含部分轨迹。

![背景偏移与定位误差](figures/scale100_background.png)

每个点为同一模型在高速测试上的平均结果，含碰撞与擦肩。横轴为换背景时末位置偏移，纵轴为常规背景下的末帧误差。空心圆表示单次运行，菱形表示种子均值。另见[分布审计](figures/distribution.png)与[匹配静态线索后的分类](tables/classification.csv)。

## 视频

[六路同屏对比](videos/all-models.mp4)包括真实轨迹、用最后两帧真实坐标做的匀速外推、P、J、J+ 和 W。前两例按固定随机数种子 1212 抽取，接着按 GRU W 误差选择中位数、P90 和 P99 附近的样本。[逐例误差](videos/all-cases.csv)

![同屏预览](videos/all-models.png)

在本地打开 videos/compare.html 可同步查看[原生解码](videos/decoder.mp4)和[探针轨迹](videos/trajectories.mp4)。这两片使用同一批四个分位数案例。

## 从干净目录复现

在仓库根目录运行。建议 Python 3.12。训练使用 CUDA 和 PyTorch 2.11.0+cu128。分析使用 NumPy 与 Matplotlib，视频使用 Pillow、imageio-ffmpeg。数据和生成目录分离。原版 A/B 扩展不会自动启动。

```bash
python study/code/prepare.py /tmp/wm-run
python study/code/reproduce.py /tmp/wm-run --budget scale50 --arch gru --seed 29 --kind W
# 确认本机 CUDA 环境后，执行所选训练、评估和读出器导出
python study/code/reproduce.py /tmp/wm-run --budget scale50 --arch gru --seed 29 --kind W --execute
python study/code/distribution.py
```

scale100 为种子 17，scale50 的运行器支持 17、29、43。执行前会对生成脚本及已归档配置中的哈希进行核对。完整训练权重不随文档发布。逐场景指标与预测数组单独归档。表格按实验范围区分，results.csv、validation.csv、horizon.csv 对应大规模首批 10 组，small.csv 与 audit29_43.csv 对应最初两个小规模种子。汇总表中 study 和 arch 指预算与骨干，hit 为 1 表示碰撞，bg 为配对背景，速度单位为像素/帧。

论文排版使用仓库中的 blind-cvpr 社区模板，字体为 Times New Roman、Songti SC、Heiti SC。在 study/report/source 中运行 python compile.py，需安装 typst 0.15.2。图注和图内标注使用英文。
