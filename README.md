# 基于 GPR B-scan 的隧道二衬质量智能检测

这是面向硕士论文与工程 Demo 的项目骨架。它把“目标识别”和“物理厚度测量”放进同一条流水线，但不把两者混为一谈。

## 1. 先看懂整个脉络

```text
原始雷达数据
  -> 统一预处理（零点校正、去漂移、背景去除、增益、滤波）
  -> B-scan 与桩号/围岩等级/设计厚度建立对应关系
  -> 按连续区段切分数据集，完成五类 YOLO 标注
  -> YOLO11n 基线检测
  -> P2 + EMA + Wise-IoU v3 改进模型
  -> 缺陷框 + 界面/钢筋位置 + 雷达标定参数
  -> 实测厚度、保护层厚度与规范阈值比较
  -> 可视化、CSV/JSON 报告和批量 Demo
```

### 为什么不能只用一个 YOLO 框解决全部问题

五类输出仍按论文任务统一为：

| ID | 类别 | YOLO 负责什么 | 工程结论如何形成 |
|---:|---|---|---|
| 0 | `cavity` 空洞 | 定位明显空腔异常反射区 | 检测框、置信度、桩号范围 |
| 1 | `delamination` 脱空 | 定位界面连续强反射/分离区 | 检测框 + 界面连续性判断 |
| 2 | `non_compact` 不密实 | 定位杂乱、衰减、散射异常区 | 检测框 + 专家复核 |
| 3 | `lining_thickness_insufficient` 二衬厚度不足 | 学习异常区的图像模式，作为辅助识别 | 二衬上下界面距离换算为物理厚度，再和当前围岩等级的设计值比较 |
| 4 | `cover_thickness_insufficient` 保护层厚度不足 | 学习钢筋附近异常模式，作为辅助识别 | 衬砌表面到首排钢筋的距离换算后与设计值比较 |

因此最终结构是“检测 + 测量 + 规则判定”：YOLO 给出哪里可疑，测量模块回答实际多厚，规则模块回答是否不足。

## 2. 为什么采用 YOLO11n-P2-EMA-WIoU

不是因为 YOLO11 版本更新，而是它适合作为轻量、实时、易部署的基线，再针对 B-scan 的三个实际难点改进：

| 组件 | 针对的问题 | 作用 |
|---|---|---|
| YOLO11n | 需要批量检测与 Demo 部署 | 单阶段检测，训练/推理链路成熟，速度与参数量适合 RTX 5060 Ti |
| P2 检测层 | 小空洞、小范围脱空和钢筋响应在图中占比小 | 保留更高分辨率特征，提高小目标召回率；代价是计算量增加 |
| EMA 注意力 | 雷达条纹、强反射和背景噪声会淹没弱异常 | 强化跨通道与空间上的有效响应，抑制部分无关背景 |
| Wise-IoU v3 | 缺陷边界模糊、人工框存在不确定性 | 动态调节不同质量样本的回归梯度，减轻低质量框对训练的干扰 |

论文必须用消融实验验证这些作用，而不是预先宣称一定提高精度。建议顺序：Baseline、+P2、+EMA、+WIoU、三者组合，并至少报告 mAP50、mAP50-95、Precision、Recall、F1、参数量、FLOPs 和 FPS。

## 3. 项目目录

```text
.
├── app.py                         # Streamlit 批量 Demo
├── configs/
│   ├── gpr_dataset.yaml           # YOLO 数据集类别与路径
│   └── project.yaml               # 模型、雷达标定及判定阈值
├── datasets/gpr_defects/          # 数据不提交到 GitHub
│   ├── images/{train,val,test}
│   └── labels/{train,val,test}
├── scripts/
│   ├── check_dataset.py            # 训练前检查标签
│   ├── train.py                    # 基线/改进模型统一训练入口
│   └── predict.py                  # 单张或目录批量推理
├── src/gpr_detector/
│   ├── config.py                   # 配置读取
│   ├── pipeline.py                 # YOLO 推理结果标准化
│   └── thickness.py                # 时间-深度换算与阈值判定
└── tests/test_thickness.py         # 厚度公式最小测试
```

## 4. 数据集怎么做

推荐保留“完整连续 B-scan 原图”，同时生成固定宽度、带重叠的训练切片。切片不是重新定义工程区段；每张切片必须保留来源文件、起止桩号、围岩等级和标定参数。

最重要的防泄漏规则：同一连续区段产生的所有切片只能进入 train、val、test 中的一个集合。不要随机把相邻切片分到不同集合，否则测试精度会虚高。

YOLO 标签格式：

```text
class_id x_center y_center width height
```

五个坐标均按图像宽高归一化。对于厚度不足类，框住“连续不足区段”，不要只框一条很细的界面线；同时另存界面点或分割掩膜，供测量模块使用。

## 5. 从零运行

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt

python scripts/check_dataset.py --data configs/gpr_dataset.yaml
python scripts/train.py --variant baseline
python scripts/train.py --variant improved
python scripts/predict.py --weights runs/detect/improved/weights/best.pt --source path/to/bscan_folder
streamlit run app.py
```

`baseline` 默认读取官方 `yolo11n.pt`。`improved` 需要你项目中的 P2+EMA 模型 YAML；Wise-IoU v3 还要在训练代码对应的边界框损失注册点启用，脚本会在文件缺失时明确报错，不会悄悄退回基线。

## 6. 训练完成后你应该得到什么

1. 每张 B-scan 的五类检测框、类别和置信度。
2. 每个连续桩号区段的缺陷起止位置与长度。
3. 有标定参数和界面坐标时，输出二衬实测厚度与保护层厚度。
4. 将实测值与围岩等级对应的设计阈值比较，生成“正常/不足/需复核”。
5. 汇总混淆矩阵、PR/F1 曲线、mAP、速度和模型规模，用于论文对比与消融。

## 7. 建议学习顺序

1. 先运行 `tests/test_thickness.py`，理解像素/采样点如何变成米。
2. 看 `scripts/check_dataset.py`，确认模型到底吃什么数据。
3. 看 `scripts/train.py`，理解同一个入口如何切换基线和改进模型。
4. 看 `src/gpr_detector/pipeline.py`，理解预测框如何变成统一结果。
5. 最后看 `app.py`，理解模型选择、批量输入、展示和导出如何串起来。

## 8. 当前边界

此骨架已经明确了工程架构，但不会凭 B-scan 图片自动知道介电常数、时窗、桩号或围岩等级。这些必须来自雷达采集记录和设计资料。没有速度标定时只能报告像素厚度，不能把像素值当成真实厘米数。

