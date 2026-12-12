#block(above:10pt,below:6pt,text(font:"SimHei",size:11pt)[参考文献])
#{
  set text(size:8.5pt,lang:"en",font:("Times New Roman","SimSun"))
  set par(first-line-indent:0pt,leading:0.38em,spacing:5pt,justify:false)
  let ref(n, authors, title, year, id) = block(breakable:false, width:100%,[
    \[#n\] #authors #title #year. #link("https://arxiv.org/abs/" + id)[arXiv:#id].
  ])
  ref(1, "A. Bardes et al.", "Revisiting Feature Prediction for Learning Visual Representations from Video.", 2024, "2404.08471")
  ref(2, "Q. Garrido et al.", "Intuitive Physics Understanding Emerges from Self-Supervised Pretraining on Natural Videos.", 2025, "2502.11831")
  ref(3, "B. Kang et al.", "How Far Is Video Generation from World Model: A Physical Law Perspective.", 2024, "2411.02385")
  ref(4, "L. Maes et al.", "LeWorldModel: Stable End-to-End Joint-Embedding Predictive Architecture from Pixels.", 2026, "2603.19312")
  ref(5, "M. Mathieu, C. Couprie, and Y. LeCun.", "Deep Multi-Scale Video Prediction beyond Mean Square Error.", 2015, "1511.05440")
  ref(6, "T.-Y. Lin et al.", "Focal Loss for Dense Object Detection.", 2017, "1708.02002")
  ref(7, "X. Shi et al.", "Deep Learning for Precipitation Nowcasting: A Benchmark and A New Model.", 2017, "1706.03458")
  ref(8, "M. Sun et al.", "MOSO: Decomposing MOtion, Scene and Object for Video Prediction.", 2023, "2303.03684")
  ref(9, "K. Shah et al.", "MV2MAE: Multi-View Video Masked Autoencoders.", 2024, "2401.15900")
  ref(10, "P. W. Battaglia et al.", "Interaction Networks for Learning about Objects, Relations and Physics.", 2016, "1612.00222")
  ref(11, "A. Hristov, A. Slavov, and V. Vasilev.", "When Does Latent Prediction Error Support Physical Surprise Claims in Video World Models?", 2026, "2611.01815")
  ref(12, "J. Hewitt and P. Liang.", "Designing and Interpreting Probes with Control Tasks.", 2019, "1909.03368")
}

#block(above:12pt,below:5pt,text(font:"SimHei",size:11pt)[复现索引])
#{
  set text(size:9pt)
  set par(first-line-indent:0pt,spacing:4pt)
  [*训练与评估。* 轨迹种子依次为 100 至 104。训练背景种子 300，读出与两组测试背景种子 302 至 304。按 train.py、evaluate.py、summarize.py 的顺序产生权重、逐样本误差和配对统计。]
  parbreak()
  [*结果追踪。* 表 2 和表 4 对应 summary.csv 与 effects.csv。表 3 由 history.py 与 plots.py 产生，速度判据见 bounce.csv。表 5 可由 hardware.py 从 15 份训练日志重建。]
  parbreak()
  [*版本说明。* 正文采用 CVPR 2025 双栏社区模板 blind-cvpr 0.7.0，针对中文调整字体与摘要。扩展实验仅列协议，未纳入正式结论。]
}
