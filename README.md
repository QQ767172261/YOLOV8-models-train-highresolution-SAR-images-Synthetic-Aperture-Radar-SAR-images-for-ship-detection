


YOLOV8模型训练  高分辨率SAR图像合成孔径雷达(SAR)图像进行船舶检测数据集 深度学习在遥感和SAR图像中的目标检测领域的应用
@[toc]

小目标检测，SSDD数据集，YOLO格式。
SSDD (SAR船舶检测数据集)，专门用于使用合成孔径雷达(SAR)图像进行船舶检测。它包含从不同传感器收集的高分辨率SAR图像，并包括针对不同海洋环境中各种类型船舶的注释。数据集经常用于开发和评估机器学习模型，特别是在遥感和SAR图像中的目标检测领域。
数据集详情：
train:232
val:928
test:0
类别：
0: ship
![以下是关于 **SSDD (SAR船舶检测数据集)** 的详细信息整理，以表格形式呈现，便于理解、引用或用于科研项目申报。](https://i-blog.csdnimg.cn/direct/ebfaa9f88cb449e29a545d360fe23a52.png)


---

### ⛵ **SSDD (SAR船舶检测数据集) - YOLO格式**

| 项目 | 说明 |
|------|------|
| **数据集名称** | SSDD (SAR Ship Detection Dataset) |
| **影像类型** | 合成孔径雷达(SAR)图像 |
| **目标类别** | 船舶(ship) |
| **影像来源** | 不同传感器收集的高分辨率SAR图像 |
| **应用场景** | SAR图像中的小目标检测，尤其是海洋环境下的船舶检测 |
| **标注方式** | YOLO格式（中心点坐标x, y与宽度w、高度h，归一化值） |
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/94976883592b41558a13e1e4034c0aaf.png)

#### 数据集划分

| 集合 | 数量 | 描述 |
|------|------|------|
| **训练集(train)** | 232 | 用于模型训练的样本数量 |
| **验证集(val)** | 928 | 用于模型验证的样本数量 |
| **测试集(test)** | 0 | 当前数据集中没有提供专门的测试集 |

#### 类别定义

| ID | 类别名 | 描述 |
|----|--------|------|
| 0 | ship | 船舶，是该数据集中唯一的目标类别 |

---
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/3ca0de9f5c454f9fbd51fd0bd17de7c1.png)



- **images/**: 存放所有图像文件。
- **labels/**: 对应于每张图片的标签文件，记录了每个目标的位置和类别信息。格式为：`<object-class> <x_center> <y_center> <width> <height>`，其中`<x_center>` 和 `<y_center>` 是相对于图像宽度和高度的归一化中心点坐标，而`<width>` 和 `<height>` 则为目标框宽高相对于图像尺寸的归一化值。
- **dataset.yaml**: 包含数据集路径配置等信息的YAML文件。

---
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/75d6d7f1f04845caad607e442439e357.png)

### 🛠️ **使用建议**

- **数据预处理**: 确保所有图像和对应的标签文件正确地放置在上述建议的目录结构中，并检查所有标签文件是否符合YOLO格式要求。
- **模型训练**: 使用YOLOv5或其他YOLO版本时，根据`dataset.yaml`文件来指定训练和验证数据集的路径。
- **评估指标**: 关注mAP(mean Average Precision)等关键性能指标，尤其是在小目标检测方面表现如何。


![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/32ed75c55f81499b94e822da3763dca1.png)
 **SSDD (SAR Ship Detection Dataset)** 是一个在 **遥感领域** 非常经典的小目标检测数据集，特别适用于 **合成孔径雷达（SAR）图像中的船舶检测**。虽然训练集只有 232 张图像，但每张图像中可能包含多个小目标（船舶），非常适合使用 **YOLOv8** 等现代目标检测模型进行训练。

数据已标注为 **YOLO 格式**，可以直接训练。但由于 **样本少、小目标密集、SAR 图像噪声大**，需要特别优化训练策略。

---

## ✅ 一、环境准备（CUDA + Anaconda + Python + 依赖）

### 1. 安装 CUDA 驱动（GPU 加速）

```bash
nvidia-smi
```
确保 CUDA 可用（推荐 11.8 或 12.1）

---

### 2. 安装 Anaconda

下载地址：[https://www.anaconda.com/products/distribution](https://www.anaconda.com/products/distribution)

---

### 3. 创建 Python 虚拟环境

```bash
# 创建环境
conda create -n ssdd-yolo python=3.9

# 激活环境
conda activate ssdd-yolo
```

---

### 4. 安装必要依赖

```bash
# 安装 PyTorch（以 CUDA 11.8 为例）
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# 安装 Ultralytics YOLOv8
pip install ultralytics

# 安装 OpenCV 和其他工具
pip install opencv-python matplotlib pillow tqdm
```

✅ 验证安装：
```python
import torch
print(torch.cuda.is_available())  # 应输出 True
```

---

## ✅ 二、数据集结构（YOLO 格式）

### 文件目录结构

```
datasets/
└── ssdd/
    ├── images/
    │   ├── train/
    │   └── val/
    ├── labels/
    │   ├── train/
    │   └── val/
    └── data.yaml
```

> ⚠️ 注意：你的 `test:0`，所以只用 `train` 和 `val` 进行训练与验证。

---

### 1. 创建 `data.yaml`

在 `datasets/ssdd/` 下创建 `data.yaml`：

```yaml
# data.yaml
train: ../datasets/ssdd/images/train
val: ../datasets/ssdd/images/val

nc: 1
names: ['ship']
```

---

## ✅ 三、训练策略优化（针对 SSDD 特点）

| 问题 | 解决方案 |
|------|----------|
| **小目标密集** | 使用 `yolov8m/l` + `imgsz=640` 或 `1024` |
| **样本少（仅232张）** | 启用强数据增强（Mosaic, MixUp） |
| **SAR 图像噪声大、对比度高** | 关闭 `hsv_h/s`，保留 `hsv_v` 增强亮度变化 |
| **val 数量远大于 train** | 说明是跨场景验证，需提升泛化能力 |

---

## ✅ 四、训练代码（YOLOv8 官方预训练模型）

### 📌 `train.py` —— 针对小目标和 SAR 图像优化

```python
# train.py
from ultralytics import YOLO
import torch

# 检查 GPU
device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f"Using device: {device}")

# 推荐使用 yolov8m 或 yolov8l（小目标更强）
model = YOLO('yolov8m.pt')  # 可选: yolov8l.pt（显存足够）

# 开始训练
results = model.train(
    data='datasets/ssdd/data.yaml',     # 数据配置文件
    epochs=300,                          # 小数据集，多训练防止欠拟合
    imgsz=640,                           # 输入尺寸（可选 1024 提升小目标检测）
    batch=16,                            # 批次大小（根据显存调整）
    name='ssdd_yolov8m_sar',             # 实验名称
    device=device,                       # 使用 GPU
    workers=4,                           # 数据加载线程
    optimizer='AdamW',                   # 适合小数据集收敛
    lr0=0.001,                           # 初始学习率
    weight_decay=0.0005,
    patience=50,                         # 早停：50轮无提升则停止
    project='runs/ssdd',                 # 保存路径
    amp=True,                            # 自动混合精度（节省显存）
    close_mosaic=20,                     # 最后20轮关闭 Mosaic
    # --- 数据增强（关键！）---
    hsv_h=0.0,                           # SAR无颜色，关闭色相
    hsv_s=0.0,                           # 关闭饱和度
    hsv_v=0.4,                           # 保留明度增强（适合SAR高对比）
    translate=0.2,
    scale=0.5,
    fliplr=0.5,                          # 左右翻转（SAR对称）
    mosaic=1.0,                          # Mosaic增强（提升小目标）
    mixup=0.6,                           # MixUp增强（提升泛化）
    copy_paste=0.3,                      # Copy-Paste增强（模拟密集船）
    degrees=10.0,                        # 小角度旋转
)
```

📌 **关键参数说明**：
- `epochs=300`：小样本需多轮训练
- `mixup=0.6`, `copy_paste=0.3`：增强小样本泛化能力
- `imgsz=640` 或 `1024`：若显存允许，建议用 `1024` 提升小目标召回率
- `yolov8m/l`：比 `yolov8s` 更适合小目标

---

## ✅ 五、推理代码（检测新 SAR 图像）

### 📌 `predict.py`

```python
# predict.py
from ultralytics import YOLO

# 加载训练好的最佳模型
model = YOLO('runs/ssdd/ssdd_yolov8m_sar/weights/best.pt')

# 推理单张 SAR 图像
results = model.predict(
    source='sar_ship_test.png',          # 输入 SAR 图像
    save=True,                           # 保存带框图像
    conf=0.25,                           # 置信度阈值（SAR 噪声大，可略低）
    iou=0.45,
    show=False,
    project='runs/predict',
    name='ssdd_test',
    imgsz=640                            # 与训练一致
)

# 打印结果
for result in results:
    boxes = result.boxes
    print(f"共检测到 {len(boxes)} 艘船舶：")
    for box in boxes:
        cls_id = int(box.cls)
        conf = float(box.conf)
        print(f"  船舶置信度: {conf:.3f}")
```

---

## ✅ 六、评估模型性能（在 val 集上）

### 📌 `evaluate.py`

```python
# evaluate.py
from ultralytics import YOLO

# 加载训练好的模型
model = YOLO('runs/ssdd/ssdd_yolov8m_sar/weights/best.pt')

# 在验证集上评估
metrics = model.val(
    data='datasets/ssdd/data.yaml',
    split='val',
    imgsz=640,
    batch=16,
    conf=0.001,  # 低阈值用于完整评估
    iou=0.6,
    device='cuda' if torch.cuda.is_available() else 'cpu',
    project='runs/eval',
    name='ssdd_val'
)

# 输出关键指标
print(f"mAP@0.5:  {metrics.box.map:.4f}")
print(f"mAP@0.5:0.95: {metrics.box.map50_95:.4f}")
print(f"Precision: {metrics.box.p:.4f}")
print(f"Recall:    {metrics.box.r:.4f}")
```

---

## ✅ 七、SAR 图像训练优化建议

| 问题 | 建议 |
|------|------|
| 小目标（船舶） | 使用 `yolov8m/l` 或 `yolov8x`，`imgsz=1024` |
| 样本少（232） | 启用 `mixup`, `copy_paste` 增强 |
| SAR 噪声大 | 关闭 `hsv_h/s`，保留 `hsv_v` |
| val > train | 说明是跨区域验证，关注 `mAP` 和 `Recall` |
| 显存不足 | 使用 `yolov8s`，`batch=8`，`imgsz=640` |

---

## ✅ 八、训练结果分析

训练完成后，查看：
- `runs/ssdd/ssdd_yolov8m_sar/results.png`：loss 和 mAP 曲线
- `PR_curve.png`：查看 `ship` 类别的 Precision-Recall
- `confusion_matrix.png`：是否误检“海面”为船

---

## ✅ 总结

| 步骤 | 命令 |
|------|------|
| 环境 | `conda create -n ssdd-yolo python=3.9` |
| 安装 | `pip install ultralytics torch` |
| 训练 | `python train.py` |
| 推理 | `python predict.py` |
| 评估 | `python evaluate.py` |

![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/1421decd82934b21bc93590650236b10.png)

