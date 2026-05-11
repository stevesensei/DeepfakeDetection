# 基于生成对抗网络（GAN）的Deepfake视频检测与溯源取证技术研究

## 研究报告

---

**课题编号**：（待补充）

**完成单位**：（待补充）

**报告日期**：2026年5月

---

## 目录

1. [项目概述](#1-项目概述)
2. [整体技术架构](#2-整体技术架构)
3. [模型训练项目详细分析（Python）](#3-模型训练项目详细分析python)
   - 3.1 [项目结构与文件职责](#31-项目结构与文件职责)
   - 3.2 [核心模型：C_patch 分类器](#32-核心模型c_patch-分类器)
   - 3.3 [等化学习率层（Equalized Layers）](#33-等化学习率层equalized-layers)
   - 3.4 [ResNet-18 迁移学习分类器](#34-resnet-18-迁移学习分类器)
   - 3.5 [数据集处理 pipeline](#35-数据集处理-pipeline)
   - 3.6 [训练流程与超参数](#36-训练流程与超参数)
   - 3.7 [GAN 图像生成流程](#37-gan-图像生成流程)
   - 3.8 [模型导出与图像质量评估](#38-模型导出与图像质量评估)
4. [桌面应用项目详细分析（C# WinUI 3）](#4-桌面应用项目详细分析c-winui-3)
   - 4.1 [项目结构与文件职责](#41-项目结构与文件职责)
   - 4.2 [应用架构：MVVM 模式与依赖注入](#42-应用架构mvvm-模式与依赖注入)
   - 4.3 [ONNX Runtime 推理引擎](#43-onnx-runtime-推理引擎)
   - 4.4 [YOLO 人脸检测服务](#44-yolo-人脸检测服务)
   - 4.5 [视频分析服务](#45-视频分析服务)
   - 4.6 [图片检测功能](#46-图片检测功能)
   - 4.7 [UI 设计与交互](#47-ui-设计与交互)
   - 4.8 [检测历史记录](#48-检测历史记录)
5. [两项目集成与数据流](#5-两项目集成与数据流)
6. [实验结果与分析](#6-实验结果与分析)
   - 6.1 [训练结果](#61-训练结果)
   - 6.2 [模型鲁棒性评估](#62-模型鲁棒性评估)
7. [技术总结与创新点](#7-技术总结与创新点)
8. [后续工作展望](#8-后续工作展望)

---

## 1. 项目概述

### 1.1 研究背景

随着生成对抗网络（GAN）技术的快速发展，以 StyleGAN、BigGAN、DCGAN、SNGAN 为代表的图像生成模型能够产生极为逼真的虚假图像。这些技术被恶意利用时，可能被用于制造虚假新闻、身份伪造、证据篡改等，对个人隐私、社会秩序乃至国家安全构成严重威胁。因此，研发高效的 Deepfake 检测与溯源技术具有重要的现实意义。

### 1.2 研究目标

本课题旨在研究和实现一套完整的 Deepfake 视频检测与溯源取证技术体系，具体目标包括：

1. **检测**：判断给定图像或视频帧是否为 AI 生成（Deepfake）
2. **溯源**：识别生成该图像的 GAN 模型类型（如 StyleGAN、BigGAN、DCGAN、SNGAN、PGGAN、StarGAN 等）
3. **应用**：开发跨平台的桌面应用，提供易用的检测界面

### 1.3 技术路线

本项目采用"模型训练 + 桌面应用"的双项目架构：

- **模型训练项目**（Python / PyTorch）：负责 GAN 指纹分类器的训练、评估与导出
- **桌面应用项目**（C# / WinUI 3）：加载训练好的 ONNX 模型，提供用户友好的检测交互界面

---

## 2. 整体技术架构

```
┌─────────────────────────────────────────────────────────────┐
│                    模型训练项目（Python）                      │
│                                                             │
│  StudioGAN ──→ 生成GAN假图片                                  │
│       ↓                                                     │
│  数据集预处理（裁剪/缩放/切分）                                  │
│       ↓                                                     │
│  C_patch 分类器 / ResNet-18 ──→ 训练 → 评估                   │
│       ↓                                                     │
│  ONNX 导出 ──→ resnet_gan_classifier.onnx                   │
│       ↓                                                     │
│  YOLOv8 Face ONNX 导出                                      │
└──────────────────────┬──────────────────────────────────────┘
                       │ (ONNX 模型文件)
                       ▼
┌─────────────────────────────────────────────────────────────┐
│                    桌面应用项目（C# WinUI 3）                  │
│                                                             │
│  用户选择 图片/视频 ──→ FilePickerService                     │
│       ↓                                                     │
│  FaceDetectionService (YoloSharp) ──→ 人脸检测与裁切          │
│       ↓                                                     │
│  DetectionService (ONNX Runtime) ──→ 模型推理                │
│       ↓                                                     │
│  ViewModel 数据处理 ──→ UI 展示结果                           │
│  VideoService (FFMpegCore) ──→ 视频抽帧 → 逐帧分析           │
└─────────────────────────────────────────────────────────────┘
```

---

## 3. 模型训练项目详细分析（Python）

### 3.1 项目结构与文件职责

项目根目录：`E:\paper\DeepfakeDetection`

| 文件/目录 | 职责 |
|-----------|------|
| `equalized_layers.py` | 自定义网络层：等化学习率卷积/全连接、平均池化下采样 |
| `model.py` | `C_patch` 分类器网络定义，复现 GAN Fingerprints 论文架构 |
| `model_resnet.py` | ResNet-18 迁移学习分类器 |
| `dataset.py` | 数据集加载、预处理、训练/验证集划分 |
| `dataset_pre.py` | 图像中心裁剪预处理工具 |
| `dataset_scale.py` | 图像缩放工具（1024→512→256） |
| `stargan_split.py` | StarGAN 大图切分（1536×4096 → 256×256 tiles） |
| `train.py` | C_patch 模型训练脚本 |
| `train_resnet.py` | ResNet-18 迁移学习训练脚本 |
| `test.py` | C_patch 模型推理脚本 |
| `test_resnet.py` | ResNet-18 模型推理脚本 |
| `util.py` | 工具函数（日志、模型保存、平均统计器等） |
| `gen.py` | 调用 StudioGAN 批量生成 GAN 假图片 |
| `export_onnx.py` | 将 PyTorch 模型导出为 ONNX 格式 |
| `image_quality_val.py` | 图像质量退化鲁棒性评估 |
| `yolo_export.py` | YOLOv8 人脸检测模型 ONNX 导出 |
| `configs/` | StudioGAN 配置文件（SNGAN/BigGAN/DCGAN/StyleGAN2） |
| `checkpoints/` | StudioGAN 预训练权重 |
| `datasets/` | 训练数据集（real / StyleGAN / PGGAN / StarGAN） |
| `dist/` | 训练产出（ONNX 模型、检查点、日志、曲线图） |
| `misc/` | 辅助模型文件（yolov8n-face.pt / .onnx） |

### 3.2 核心模型：C_patch 分类器

`C_patch` 是复现自论文 *"GAN Fingerprints"* 的专用分类器架构，位于 `model.py`。

#### 3.2.1 设计原理

- **GAN Fingerprints 现象**：不同 GAN 架构在生成图像时，由于网络结构（上采样方式、激活函数、归一化策略等）的差异，会在图像中留下独特的统计特征（指纹）
- `C_patch` 通过精心设计的卷积网络提取这些细微的指纹特征，实现高精度的 GAN 类型识别
- 网络设计完全遵循原版 TensorFlow 实现，确保复现的忠实性

#### 3.2.2 网络结构

输入规格：`[batch, 3, 128, 128]`（RGB 图像）

```
res=7 (128×128):  Conv(3→16, 3×3) → LeakyReLU → Conv(16→32, 3×3) → LeakyReLU → AvgPool → [32, 64, 64]
res=6  (64×64):   Conv(32→32, 3×3) → LeakyReLU → Conv(32→64, 3×3) → LeakyReLU → AvgPool → [64, 32, 32]
res=5  (32×32):   Conv(64→64, 3×3) → LeakyReLU → Conv(64→128, 3×3) → LeakyReLU → AvgPool → [128, 16, 16]
res=4  (16×16):   Conv(128→128, 3×3) → LeakyReLU → Conv(128→256, 3×3) → LeakyReLU → AvgPool → [256, 8, 8]
res=3   (8×8):    Conv(256→256, 3×3) → LeakyReLU → Conv(256→512, 3×3) → LeakyReLU → AvgPool → [512, 4, 4]
res=2   (4×4):    Conv(512→512, 3×3) → LeakyReLU → Flatten → Dense(8192→512) → LeakyReLU → Dense(512→N_CLASS)
```

**关键参数**：

| 参数 | 默认值 | 含义 |
|------|--------|------|
| `fmap_base` | 1024 | 特征图基数 |
| `fmap_max` | 512 | 特征图上限 |
| `fmap_decay` | 1.0 | 特征图衰减系数 |
| `latent_res` | -1 | -1 = 全连接头 |
| `mode` | `postpool` | 先卷积后池化 |
| `switching_res` | 4 | 下采样策略切换分辨率 |
| `mbstd_group_size` | 0 | 不使用小批量标准差 |

**参数量**：`8,913,797`（约 8.9M）

#### 3.2.3 特征图数量计算

```python
def nf(stage, fmap_base=1024, fmap_decay=1.0, fmap_max=512):
    return min(int(fmap_base / (2.0 ** (stage * fmap_decay))), fmap_max)
```

| stage | 计算 | 结果 |
|-------|------|------|
| 6 | min(1024/64, 512) | 16 |
| 5 | min(1024/32, 512) | 32 |
| 4 | min(1024/16, 512) | 64 |
| 3 | min(1024/8, 512) | 128 |
| 2 | min(1024/4, 512) | 256 |
| 1 | min(1024/2, 512) | 512 |

### 3.3 等化学习率层（Equalized Layers）

位于 `equalized_layers.py`，是 StyleGAN 系列的核心技巧。

#### 3.3.1 EqualizedConv2d

**初始化策略对比**：

| 方法 | 权重初始化 | 标准差 |
|------|-----------|--------|
| 标准 He 初始化 | `N(0, gain/√fan_in)` | `gain/√fan_in` |
| 等化学习率 | `N(0, 1)` 再乘以 `wscale = gain/√fan_in` | `gain/√fan_in` |

两者数学上等价，但等化学习率在训练过程中保持了各层梯度尺度的一致性，使得不同层的学习速率更加均衡。

**反射填充**：使用 `F.pad(mode='reflect')` 替代 PyTorch 默认的零填充，减少边界伪影。

#### 3.3.2 EqualizedLinear

全连接层的等化学习率实现，与卷积层原理相同。

#### 3.3.3 Downscale2d

使用 `F.avg_pool2d(kernel_size=factor, stride=factor)` 实现下采样，精确复现 TensorFlow 的 `tf.nn.avg_pool`。

### 3.4 ResNet-18 迁移学习分类器

位于 `model_resnet.py`，使用 `torchvision.models.resnet18(weights=ResNet18_Weights.DEFAULT)`。

#### 3.4.1 微调策略

| 策略 | 说明 | 适用场景 |
|------|------|---------|
| `full` | 全部参数参与训练 | 数据充足时 |
| `freeze_all` | 冻结 backbone，只训练 FC 层 | 数据量少时 |
| `freeze_partial` | 冻结到 layer4 之前，训练 layer4+FC | 折中方案 |

#### 3.4.2 参数分组优化

```python
def get_param_groups(self, lr_backbone, lr_fc):
    # backbone 使用较低学习率 (0.0001)
    # FC 层使用较高学习率 (0.001)
```

#### 3.4.3 训练配置

```
分辨率: 224×224（符合 ResNet 默认输入尺寸）
归一化: ImageNet 标准 (mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])
损失函数: CrossEntropyLoss（可选类别权重加权）
优化器: Adam (lr=0.001 FC, lr=0.0001 backbone)
学习率调度: CosineAnnealingLR (T_max=epochs, eta_min=1e-6)
梯度裁剪: max_norm=1.0
Batch Size: 32
Epochs: 50
```

### 3.5 数据集处理 Pipeline

#### 3.5.1 数据集组织

```
datasets/
├── real/          ← 真实相机拍摄图片
├── StyleGAN/      ← StyleGAN2 生成图片
├── PGGAN/         ← PGGAN/ProGAN 生成图片
└── StarGAN/       ← StarGAN 生成图片
```

每个子目录名即为类别标签，共 **4 类**（基于实际训练结果）。

#### 3.5.2 数据预处理（dataset.py）

**训练集增强**：
```
Resize(224, 224) → RandomHorizontalFlip(p=0.5) → RandomAffine(degrees=15, translate=0.1, scale=0.9~1.1) 
→ ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2) → ToTensor → Normalize(ImageNet)
```

**验证集**：
```
Resize(224, 224) → ToTensor → Normalize(ImageNet)
```

#### 3.5.3 数据预处理工具

- **`dataset_pre.py`**：中心裁剪（固定坐标 89,121，裁剪 128×128），用于对原始数据集做对齐预处理
- **`dataset_scale.py`**：将 1024×1024 的大图先中心裁切 512×512，再最近邻缩放到 256×256
- **`stargan_split.py`**：将 StarGAN 的 1536×4096 大图按 256×256 网格切分，跳过边缘列，每张图生成 64 个 tile

#### 3.5.4 数据加载流程

```python
full_dataset = GANImageDataset(data_root)  # 扫描所有子目录
n_val = int(n_total * val_ratio)           # 20% 验证集
indices = torch.randperm(n_total)          # 随机划分
train_loader = DataLoader(train_subset, shuffle=True, pin_memory=True, drop_last=True)
val_loader = DataLoader(val_subset, shuffle=False, pin_memory=True)
```

### 3.6 训练流程与超参数

#### 3.6.1 训练超参数

| 参数 | C_patch | ResNet-18 |
|------|---------|-----------|
| Epochs | 100 | 50 |
| Batch Size | 32 | 32 |
| Learning Rate | 0.001 | 0.001 (FC) / 0.0001 (backbone) |
| Optimizer | Adam (β₁=0.0, β₂=0.99) | Adam |
| LR Scheduler | 无 | CosineAnnealingLR |
| Gradient Clipping | 无 | max_norm=1.0 |
| Validation Split | 20% | 20% |
| Input Resolution | 128×128 | 224×224 |

#### 3.6.2 训练循环核心逻辑

```python
# 每个 epoch
for images, labels in train_loader:
    optimizer.zero_grad()
    logits = model(images.to(device))
    loss = criterion(logits, labels.to(device))
    loss.backward()
    if grad_clip > 0:
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
    optimizer.step()
    # 记录 loss 和 accuracy

# 验证
with torch.no_grad():
    for images, labels in val_loader:
        logits = model(images.to(device))
        loss = criterion(logits, labels.to(device))
        # 记录 loss 和 accuracy
```

#### 3.6.3 模型保存策略

| 文件 | 保存时机 |
|------|---------|
| `best_model.pth` | 验证准确率创新高时 |
| `checkpoint_epoch_XXXX.pth` | 每 10 个 epoch |
| `final_model.pth` | 训练结束时 |

检查点内容：
```python
{
    'epoch': int,
    'model_state_dict': dict,        # 模型参数
    'optimizer_state_dict': dict,    # 优化器状态
    'best_val_acc': float,
    'num_classes': int,
    'class_to_idx': dict,            # 类别映射
    'config': dict,                  # 训练配置
    'model_type': str,               # 模型类型
    'fine_tune': str,                # 微调策略
    'resolution': int
}
```

### 3.7 GAN 图像生成流程

位于 `gen.py`，调用 StudioGAN 框架生成各类型 GAN 假图片。

#### 3.7.1 支持的 GAN 模型

| 模型 | 配置文件 | 检查点目录 |
|------|---------|-----------|
| SNGAN | `configs/SNGAN.yaml` | `checkpoints/sngan/` |
| BigGAN | `configs/BigGAN.yaml` | `checkpoints/biggan/` |
| StyleGAN2 | `configs/StyleGAN2.yaml` | `checkpoints/stylegan2/` |
| DCGAN | `configs/DCGAN.yaml` | `checkpoints/dcgan/` |

#### 3.7.2 生成参数

- **每类数量**：10,000 张
- **Batch Size**：20
- **图片尺寸**：128×128（经后处理 resize）

#### 3.7.3 后处理

```python
# 1. 展平目录结构：将子目录中的 png 文件全部移到根目录
# 2. 统一缩放到 128×128
resize = T.Resize((128, 128))
```

#### 3.7.4 GAN 架构配置说明

**SNGAN**（谱归一化 GAN）：
```
DATA: ImageNet, 128×128, 1000 classes
MODEL: 判别器使用谱归一化 (spectral normalization)
LOSS: Hinge loss
OPTIMIZATION: G lr=5e-5, D lr=2e-4, β₁=0.0
```

**BigGAN**（大规模 GAN）：
```
MODEL: BigResNet backbone, 条件批归一化, 注意力机制
Z_DIM: 120, G_SHARED_DIM: 128
OPTIMIZATION: G lr=5e-5, D lr=2e-4, 200k steps
```

**StyleGAN2**（风格化 GAN）：
```
MODEL: StyleGAN2 backbone, 条件 AdaIN, 路径长度正则化
Z_DIM: 512, W_DIM: 512
STYLEGAN: 映射网络 2 层, 风格混合概率 0.9
OPTIMIZATION: G lr=0.0025, D lr=0.0025, β₂=0.99
```

**DCGAN**（深度卷积 GAN）：
```
DATA: ImageNet, 32×32
MODEL: DeepConv backbone
OPTIMIZATION: 200k steps
```

### 3.8 模型导出与图像质量评估

#### 3.8.1 ONNX 导出（export_onnx.py）

**导出配置**：
```
Opset Version: 14
Dynamic Axes: batch_size (dynamic batching)
Constant Folding: enabled
Input Name: "input"
Output Name: "output"
```

**导出产物**：
| 文件 | 大小 | 描述 |
|------|------|------|
| `resnet_gan_classifier.onnx` | 108 KB | ONNX 模型结构 |
| `resnet_gan_classifier.onnx.data` | 42.6 MB | ONNX 模型权重 |
| `resnet_gan_classifier_labels.json` | 75 B | 标签映射 |
| `resnet_gan_classifier_meta.json` | 401 B | 元信息（归一化参数等） |

**验证流程**：
```python
# 1. onnx.checker.check_model() 检查 ONNX 合法性
# 2. onnxruntime 推理 vs PyTorch 推理，比较输出差异
# 3. onnxsim 简化模型结构
```

#### 3.8.2 图像质量鲁棒性评估（image_quality_val.py）

设计 10 种图像退化组合，模拟现实场景中的图像质量下降：

| 退化类型 | 描述 |
|----------|------|
| `Original` | 无退化（基准） |
| `JPEG_q95` | JPEG 压缩 quality=95 |
| `JPEG_q65` | JPEG 压缩 quality=65 |
| `JPEG_q35` | JPEG 压缩 quality=35 |
| `Scale_0.75` | 缩放到 75% |
| `Scale_0.5` | 缩放到 50% |
| `GaussianNoise` | 高斯噪声 σ=25 |
| `BlockDrop` | 随机丢失 1~3 个块（最大 15% 面积） |
| `JPEG65+Scale075+Noise` | 组合退化 |
| `JPEG35+Scale05+Drop` | 组合退化 |
| `JPEG95+Noise+Drop` | 组合退化 |

**评估指标**：各类退化下的检测准确率（Accuracy）和预测概率分布。

#### 3.8.3 YOLO 人脸检测模型导出（yolo_export.py）

使用 `ultralytics` 库加载预训练的 `yolov8n-face.pt`（YOLOv8 nano 人脸检测模型），导出为 ONNX 格式供 C# 应用侧使用。

**模型规格**：
- 输入：640×640 RGB 图像
- 输出：人脸边界框（x, y, w, h, confidence）
- ONNX 文件大小：~12.7 MB

---

## 4. 桌面应用项目详细分析（C# WinUI 3）

### 4.1 项目结构与文件职责

项目根目录：`E:\Projects\DeepfakeDetection.App`

```
DeepfakeDetection.App.slnx          # 解决方案文件
DeepfakeDetection/
├── App.xaml / App.xaml.cs           # 应用入口 + DI 容器配置
├── MainWindow.xaml / .cs            # 主窗口 + 导航框架
├── app.manifest                     # 应用清单
├── Package.appxmanifest             # MSIX 打包清单
├── DeepfakeDetection.csproj         # 项目文件 (.NET 10)
│
├── Pages/                           # UI 页面
│   ├── VideoDetectionPage.xaml/.cs  # 视频检测页面
│   ├── ImageDetectionPage.xaml/.cs  # 图片检测页面
│   ├── HistoryPage.xaml/.cs         # 历史记录页面
│   └── AboutPage.xaml/.cs           # 关于页面
│
├── ViewModels/                      # 视图模型 (MVVM)
│   ├── VideoDetectionViewModel.cs   # 视频检测逻辑
│   ├── ImageDetectionViewModel.cs   # 图片检测逻辑
│   ├── HistoryViewModel.cs          # 历史记录逻辑
│   ├── AsyncRelayCommand.cs         # 异步命令实现
│   ├── RelayCommand.cs              # 同步命令实现
│   ├── VideoChartBar.cs             # 图表柱状数据模型
│   └── TimeLabelItem.cs             # 时间标签数据模型
│
├── Service/                         # 服务层
│   ├── DetectionService.cs          # ONNX 推理服务
│   ├── FaceDetectionService.cs      # 人脸检测服务
│   ├── VideoService.cs              # 视频分析服务
│   ├── FilePickerService.cs         # 文件选择服务
│   └── IFilePickerService.cs        # 文件选择接口
│
├── Models/
│   └── DetectionRecord.cs           # 检测记录数据模型
│
├── Converters/
│   └── BoolToVisibilityConverter.cs # 布尔→可见性转换器
│
└── Assets/Models/                   # 模型文件
    ├── resnet_gan_classifier.onnx            # GAN 分类器 ONNX 模型
    ├── resnet_gan_classifier.onnx.data       # 权重数据
    ├── resnet_gan_classifier_labels.json     # 标签映射
    ├── resnet_gan_classifier_meta.json       # 元信息
    └── yolov8n-face.onnx                    # YOLO 人脸检测模型
```

### 4.2 应用架构：MVVM 模式与依赖注入

#### 4.2.1 框架选型

| 组件 | 选择 | 版本 |
|------|------|------|
| UI 框架 | WinUI 3 (Windows App SDK) | 2.0.1 |
| MVVM 工具包 | CommunityToolkit.Mvvm | 8.4.2 |
| 依赖注入 | Microsoft.Extensions.DependencyInjection | 11.0.0-preview |
| 目标框架 | .NET 10 + Windows 10 SDK | 10.0.19041 |
| 最低支持 | Windows 10 1809 | 10.0.17763 |

#### 4.2.2 依赖注入容器配置（App.xaml.cs）

```csharp
private static IServiceProvider ConfigureServices()
{
    var services = new ServiceCollection();
    
    // Services (单例)
    services.AddSingleton<DetectionService>();
    services.AddSingleton<FaceDetectionService>();
    services.AddSingleton<VideoService>();
    services.AddSingleton<IFilePickerService, FilePickerService>();
    
    // ViewModels (瞬态)
    services.AddTransient<VideoDetectionViewModel>();
    services.AddTransient<ImageDetectionViewModel>();
    services.AddTransient<HistoryViewModel>();
    
    // Pages
    services.AddTransient<VideoDetectionPage>();
    
    return services.BuildServiceProvider();
}
```

#### 4.2.3 MVVM 模式实现

**ViewModel 基类**：继承 `CommunityToolkit.Mvvm.ComponentModel.ObservableObject`，提供 `SetProperty` 方法自动触发属性变更通知。

**命令绑定**：
- `AsyncRelayCommand`：封装异步操作，自动管理执行状态和 `CanExecute`
- `RelayCommand`：封装同步操作

**数据绑定**：XAML 通过 `{Binding PropertyName}` 和 `{x:Bind PropertyName}` 绑定到 ViewModel 属性。

#### 4.2.4 页面导航

`MainWindow.xaml` 使用 `NavigationView` 控件实现四页面导航：

| 页面 | 标签 | 图标 | 描述 |
|------|------|------|------|
| 视频检测 | `VideoDetectionPage` | 🎬 (E714) | 视频上传与分析 |
| 单一图片检测 | `ImageDetectionPage` | 🖼 (E8B9) | 单张图片检测 |
| 检测历史记录 | `HistoryPage` | 📜 (E81C) | 历史结果查看 |
| 关于 | `AboutPage` | ℹ (E946) | 版本与鸣谢信息 |

**导航切换**：通过 `MainWindow.xaml.cs` 中的 `NavView_SelectionChanged` 事件处理，根据 `NavigationViewItem.Tag` 导航到对应页面，支持过渡动画。

**主题切换**：底部 `ToggleButton` 实现日间/夜间模式切换，使用 `MicaBackdrop` 云母背景效果。

### 4.3 ONNX Runtime 推理引擎

位于 `Service/DetectionService.cs`，封装了完整的 ONNX 模型加载和推理流程。

#### 4.3.1 模型初始化

```csharp
public DetectionService()
{
    // 从 Assets/Models 目录加载 ONNX 模型
    string modelPath = Path.Combine(modelsPath, "resnet_gan_classifier.onnx");
    _session = new InferenceSession(modelPath);
    
    // 加载标签映射
    string labelsJson = File.ReadAllText(labelsPath);
    _labels = JsonNode.Parse(labelsJson)...
    
    // 获取模型输入名称
    _inputName = _session.InputMetadata.Keys.First();
}
```

#### 4.3.2 图像预处理（PreprocessImageAsync）

使用 Windows `BitmapDecoder` API 进行图像解码和缩放：

```csharp
// 1. 打开文件流
using IRandomAccessStream stream = await imageFile.OpenAsync(FileAccessMode.Read);
BitmapDecoder decoder = await BitmapDecoder.CreateAsync(stream);

// 2. 缩放到 224×224（线性插值）
var transform = new BitmapTransform { ScaledWidth = 224, ScaledHeight = 224 };

// 3. 获取 BGRA 像素数据
PixelDataProvider pixelData = await decoder.GetPixelDataAsync(...);
byte[] bytes = pixelData.DetachPixelData();

// 4. 转换 BGRA → RGB + Normalize (ImageNet)
for (int y = 0; y < 224; y++)
    for (int x = 0; x < 224; x++)
    {
        int idx = (y * 224 + x) * 4;
        byte b = bytes[idx], g = bytes[idx+1], r = bytes[idx+2];
        data[0*224*224 + y*224 + x] = (r/255f - 0.485f) / 0.229f;  // R channel
        data[1*224*224 + y*224 + x] = (g/255f - 0.456f) / 0.224f;  // G channel
        data[2*224*224 + y*224 + x] = (b/255f - 0.406f) / 0.225f;  // B channel
    }
```

#### 4.3.3 推理执行

```csharp
public async Task<(bool IsFake, string PredictedLabel, double Confidence)> PredictAsync(StorageFile imageFile)
{
    float[] inputData = await PreprocessImageAsync(imageFile);
    var inputTensor = new DenseTensor<float>(inputData, new[] { 1, 3, 224, 224 });
    
    var inputs = new List<NamedOnnxValue>
    {
        NamedOnnxValue.CreateFromTensor(_inputName, inputTensor)
    };
    
    using var results = _session.Run(inputs);
    float[] output = results.First().AsEnumerable<float>().ToArray();
    
    // Softmax 手动实现（数值稳定性）
    float maxVal = output.Max();
    float[] exps = output.Select(v => MathF.Exp(v - maxVal)).ToArray();
    float sum = exps.Sum();
    float[] probs = exps.Select(e => e / sum).ToArray();
    
    // 判断是否为 Deepfake
    int predIdx = Array.IndexOf(probs, probs.Max());
    string predictedLabel = _labels[predIdx];
    bool isFake = predictedLabel != "real" && probs[predIdx] >= ConfidenceThreshold;
    
    return (isFake, predictedLabel, probs[predIdx] * 100.0);
}
```

**置信度阈值**：`ConfidenceThreshold = 0.20`（20%），低于该阈值即使预测为 fake 也判为不确定。

### 4.4 YOLO 人脸检测服务

位于 `Service/FaceDetectionService.cs`，使用 **YoloSharp** 库加载 ONNX 模型进行人脸检测。

#### 4.4.1 模型加载

```csharp
public FaceDetectionService()
{
    string modelPath = Path.Combine(AppContext.BaseDirectory, "Assets", "Models", "yolov8n-face.onnx");
    _predictor = new YoloPredictor(modelPath);
}
```

#### 4.4.2 人脸检测与裁切

```csharp
public async Task<StorageFile?> DetectAndCropAsync(StorageFile imageFile)
{
    // 1. 加载图像（ImageSharp）
    using var image = await Image.LoadAsync<Rgb24>(stream);
    
    // 2. YOLO 推理
    var result = await _predictor.PoseAsync(image);
    if (result.Count == 0) return null;  // 未检测到人脸
    
    // 3. 获取最大人脸框
    var first = result.First();
    var box = first.Bounds;
    
    // 4. 方形扩展裁切（以人脸中心为中心，取 max(w,h) 为边长）
    float centerX = box.X + box.Width / 2f;
    float centerY = box.Y + box.Height / 2f;
    float side = Math.Max(box.Width, box.Height);
    
    // 5. 边界检查
    int x = (int)Math.Max(0, centerX - side / 2f);
    int y = (int)Math.Max(0, centerY - side / 2f);
    
    // 6. 执行裁切并保存为临时 PNG
    using var cropped = image.Clone(ctx => ctx.Crop(cropRect));
    string cropPath = Path.Combine(tempDir, $"face_crop_{Guid.NewGuid()}.png");
    await cropped.SaveAsPngAsync(fs);
    
    return await StorageFile.GetFileFromPathAsync(cropPath);
}
```

**关键设计**：
- 仅检测最大人脸（`result.First()`）
- 方形裁切保证输入比例一致
- 临时文件存储在 `{AppDir}/temp/`，推理完成后清理
- 图像尺寸 ≥ 256×256 才启用人脸检测（否则直接分类整图）

### 4.5 视频分析服务

位于 `Service/VideoService.cs`，使用 **FFMpegCore** 库进行视频帧提取与分析。

#### 4.5.1 FFmpeg 配置

```csharp
string? ffmpegPath = Environment.GetEnvironmentVariable("FFMPEG_PATH");
if (!string.IsNullOrEmpty(ffmpegPath))
    GlobalFFOptions.Configure(new FFOptions { BinaryFolder = ffmpegPath });
```

支持通过环境变量 `FFMPEG_PATH` 自定义 FFmpeg 路径。

#### 4.5.2 视频采样策略

```
每秒采样 3 帧（第 0s, 0.33s, 0.67s）
对于每个帧：
  如果分辨率 ≥ 256×256：
    先做 YOLO 人脸检测 → 裁切人脸
  否则：
    直接使用整帧
  执行 GAN 分类器推理
```

**采样参数**：
- 采样间隔：1 秒
- 每秒帧数：3 帧（时间偏移：0, 1/3, 2/3 秒）
- 总分析帧数 = duration × 3

#### 4.5.3 逐秒聚合

```csharp
var secondGroups = frameResults.GroupBy(f => (int)f.Timestamp);
var secondAverages = secondGroups.Select(g => new SecondResult
{
    Second = g.Key,
    AverageFakeProbability = g.Average(f => f.FakeProbability),
    Frames = g.ToList()
}).ToList();
```

#### 4.5.4 视频级判决

```csharp
double overallAvgFakeProb = frameResults.Average(f => f.FakeProbability);
double maxFakeProb = frameResults.Max(f => f.FakeProbability);
bool isVideoFake = overallAvgFakeProb > 50.0;  // 平均 AI 概率 > 50% 判为 Deepfake
```

#### 4.5.5 数据模型

```csharp
FrameAnalysis { Timestamp, IsFake, PredictedLabel, FakeProbability }
SecondResult  { Second, AverageFakeProbability, List<FrameAnalysis> Frames }
VideoAnalysisResult { 
    OverallAverageFakeProbability,   // 整体平均 AI 概率
    MaxFakeProbability,              // 最高峰值概率
    TotalFrames,                     // 分析帧数
    IsFake,                          // 是否 Deepfake
    DetectedLabels,                  // 检测到的 GAN 类型
    SecondResults                    // 逐秒结果
}
```

### 4.6 图片检测功能

位于 `ViewModels/ImageDetectionViewModel.cs`，处理单张图片的检测流程。

#### 4.6.1 检测流程

```
用户点击上传 → FilePickerService.PickImageAsync() → 获取 StorageFile
    ↓
LoadImageAsync() → 加载到 BitmapImage 预览显示
    ↓
DetectAsync()：
  1. 获取图像尺寸 (Properties.GetImagePropertiesAsync)
  2. 如果 ≥ 256×256 → FaceDetectionService.DetectAndCropAsync()
     - 检测到人脸 → 使用裁切后人脸
     - 未检测到人脸 → 返回"未检测到人脸"（非 Deepfake）
  3. DetectionService.PredictAsync() → 模型推理
  4. 更新 UI 显示结果
```

#### 4.6.2 UI 显示内容

| 字段 | 描述 |
|------|------|
| 检测状态 | 安全（绿色）/ 危险（红色）/ 未检测到人脸（橙色） |
| AI 伪造概率 | 百分比形式 |
| 模型置信度 | 百分比形式 |
| 检测耗时 | 毫秒 |

### 4.7 UI 设计与交互

#### 4.7.1 布局设计

采用两栏布局：
- **左栏（3/5 宽度）**：视频/图片展示区域，支持点击上传
- **右栏（2/5 宽度）**：检测结果信息卡片 + 概率图表

#### 4.7.2 视频检测页面特色

**概率时间轴柱状图**：
- 每根柱子代表 1 秒的平均 AI 概率
- 颜色编码：绿色（<30%）→ 黄色（30%~60%）→ 红色（>60%）
- 可横向滚动查看长视频
- Y 轴标注 0%/50%/75%/100%
- 鼠标悬停显示 Tooltip（时间 + 概率）
- X 轴自动分布 5 个时间标签

**媒体播放器**：使用 `MediaPlayerElement` 嵌入视频播放，支持标准播放控制（播放/暂停/进度条/全屏）。

#### 4.7.3 图片检测页面特色

- 16:9 图片预览容器
- 自适应缩放（`Stretch="Uniform"`）
- 实时显示检测耗时

#### 4.7.4 状态与视觉反馈

| 状态 | 文字 | 颜色 |
|------|------|------|
| 等待上传 | "等待上传" | 灰色 |
| 分析中 | "正在分析..." | 灰色 |
| 检测到 Deepfake | "⚠ Deepfake（GAN类型）" | 红色 |
| 未检测到 | "✓ 未检测到 Deepfake" | 绿色 |
| 未检测到人脸 | "未检测到人脸" | 橙色 |
| 检测失败 | "检测失败" | 橙色 |

#### 4.7.5 主题与视觉风格

- 使用 WinUI 3 原生 `MicaBackdrop` 云母背景
- 支持日间/夜间模式切换
- `NavigationView` 左侧导航栏
- 圆角卡片式信息展示
- Segoe Fluent Icons 图标体系

### 4.8 检测历史记录

位于 `ViewModels/HistoryViewModel.cs`，当前使用模拟数据展示。

#### 4.8.1 数据模型

```csharp
DetectionRecord {
    FileName,      // 文件名
    TimeText,      // 检测时间
    ResultText,    // "Deepfake" / "真实"
    ResultColor,   // 红 / 绿
    Glyph,         // 图标 (视频/图片)
    Probability,   // AI 概率
    FileType,      // "视频" / "图片"
    MetaText       // 组合信息
}
```

#### 4.8.2 功能

- **列表展示**：每条记录包含图标、文件名、时间、概率、结果标签
- **清空历史**：`ClearCommand`
- **刷新**：`RefreshCommand`（重新生成模拟数据）
- **空状态提示**：无记录时显示"暂无检测记录"

---

## 5. 两项目集成与数据流

### 5.1 模型导出流程

```
Python 训练项目                              C# 应用项目
                    │
train_resnet.py     │     Assets/Models/
    │               │         ├── resnet_gan_classifier.onnx
    └── export_onnx.py ─────→├── resnet_gan_classifier.onnx.data
                    │         ├── *_labels.json
yolo_export.py      │         ├── *_meta.json
    └── ONNX ───────→        └── yolov8n-face.onnx
                    │
```

### 5.2 数据预处理对齐

两项目必须保证预处理完全一致：

| 步骤 | Python (训练/推理) | C# (应用推理) |
|------|-------------------|---------------|
| Resize | `transforms.Resize(224, 224)` | `BitmapTransform { ScaledWidth=224, ScaledHeight=224 }` |
| Normalize Mean | `[0.485, 0.456, 0.406]` | `{ 0.485f, 0.456f, 0.406f }` |
| Normalize Std | `[0.229, 0.224, 0.225]` | `{ 0.229f, 0.224f, 0.225f }` |
| Channel Order | RGB (CHW) | BGRA → RGB 转换 |
| Data Type | float32 [0,1] → Normalized | byte [0,255] → /255 → Normalized |

### 5.3 标签映射一致性

Python 侧 `class_to_idx.json`：
```json
{"PGGAN": 0, "StarGAN": 1, "StyleGAN": 2, "real": 3}
```

C# 侧 `resnet_gan_classifier_labels.json`：
```json
{"0": "PGGAN", "1": "StarGAN", "2": "StyleGAN", "3": "real"}
```

C# 侧以 `predictedLabel != "real"` 作为 Deepfake 判断依据。

### 5.4 完整端到端流程

```
Python 训练
  ├── 准备数据（真实图片 + GAN 生成图片）
  ├── 训练分类器（ResNet-18 / C_patch）
  ├── 评估模型（验证集准确率、鲁棒性测试）
  └── 导出 ONNX + YOLO 模型

C# 应用
  ├── 用户启动应用
  ├── MainWindow 加载 → DI 注入所有服务
  ├── 用户选择功能（视频检测 / 图片检测）
  ├── FilePickerService 打开文件
  ├── FaceDetectionService 检测人脸 → 裁切
  ├── DetectionService ONNX 推理
  └── ViewModel 更新 UI → 显示结果
```

---

## 6. 实验结果与分析

### 6.1 训练结果

#### 6.1.1 ResNet-18 迁移学习训练记录

训练配置：`dist/config.json`

```
分辨率: 224×224
微调策略: full（全部参数参与训练）
Epochs: 50
Batch Size: 32
学习率: 0.001 (FC) / 0.0001 (Backbone)
调度器: CosineAnnealingLR (eta_min=1e-6)
梯度裁剪: max_norm=1.0
类别数: 4（PGGAN, StarGAN, StyleGAN, real）
```

#### 6.1.2 准确率曲线

**训练集准确率**（50 epochs）：
- Epoch 1: 91.06%
- Epoch 10: 98.58%
- Epoch 20: 99.54%
- Epoch 30: 99.85%
- Epoch 40: 99.92%
- Epoch 50: **99.98%**

**验证集准确率**（50 epochs）：
- Epoch 1: 96.48%
- Epoch 10: 96.71%
- Epoch 20: 99.25%
- Epoch 30: 99.30%
- Epoch 40: 99.47%
- Epoch 50: **99.53%**

**最佳验证准确率**：`99.53%`（Epoch 50）

#### 6.1.3 损失曲线

- 训练损失：从 0.213 降至 **0.0006**
- 验证损失：从 0.092 降至 **0.028**（轻微波动，泛化良好）

#### 6.1.4 过拟合分析

- 训练/验证准确率差距：~0.45%（训练 99.98% vs 验证 99.53%）
- 无严重过拟合迹象
- 验证损失在第 30~50 epoch 趋于平稳（0.027~0.048 之间波动）

#### 6.1.5 学习率调度

- 初始：~1e-4
- Cosine 衰减至：1e-6（最终）

#### 6.1.6 批次级别分析

50 epochs 共约 24,000 个 batch step：
- 批次准确率从 ~70% 快速上升至接近 100%
- 批次损失呈指数下降趋势
- 无异常尖峰或震荡

### 6.2 模型鲁棒性评估

#### 6.2.1 真实图片检测结果

测试图片：4 张真实图片（`real.jpg`, `real2.jpg`, `real3.jpg`, `real4.png`）

| 退化类型 | Real Acc | 问题 |
|----------|----------|------|
| Original | 4/4 | - |
| JPEG_q95 | 3/4 | 1 张误判为 StarGAN |
| JPEG_q65 | 3/4 | 1 张误判为 StarGAN |
| JPEG_q35 | 3/4 | 1 张误判为 StarGAN |
| Scale_0.75 | 3/4 | 1 张误判为 StarGAN |
| Scale_0.5 | 3/4 | 1 张误判为 StarGAN |
| GaussianNoise | 4/4 | 全部正确 |
| BlockDrop | 2/4 | 2 张误判 |
| JPEG65+Scale075+Noise | 4/4 | 全部正确 |
| JPEG35+Scale05+Drop | 2/4 | 2 张误判为 StarGAN |
| JPEG95+Noise+Drop | 4/4 | 全部正确 |

#### 6.2.2 假图片检测结果

测试图片：15 张 GAN 生成图片（含 PGGAN、StyleGAN 等）

| 退化类型 | Fake Acc | 主要误判模式 |
|----------|----------|-------------|
| Original | 15/15 | 全部正确 |
| JPEG_q95 | 15/15 | 全部正确 |
| JPEG_q65 | 15/15 | 全部正确 |
| JPEG_q35 | 14/15 | 1 张 real 被误判为 StyleGAN |
| Scale_0.75 | 15/15 | 全部正确 |
| Scale_0.5 | 15/15 | 全部正确 |
| GaussianNoise | 10/15 | 5 张 PGGAN 被误判为 real |
| BlockDrop | 15/15 | 全部正确 |
| JPEG65+Scale075+Noise | 11/15 | 4 张被误判为 real |
| JPEG35+Scale05+Drop | 8/15 | 7 张误判（严重退化） |
| JPEG95+Noise+Drop | 11/15 | 4 张误判为 real |

#### 6.2.3 鲁棒性结论

1. **原始图像**：4 类分类准确率 **~100%**（验证集 99.53%）
2. **轻度退化**（JPEG_q95, Scale_0.75）：准确率略降，但仍保持较高水平
3. **中度退化**（JPEG_q65, JPEG_q35, GaussianNoise）：部分误判，GaussianNoise 对假图影响最大
4. **重度组合退化**（JPEG35+Scale05+Drop）：假图准确率降至 53%，模型鲁棒性在此场景下降明显
5. **误判模式**：倾向于将退化后的假图误判为 `real`，将退化后的真图误判为 `StarGAN`

---

## 7. 技术总结与创新点

### 7.1 技术总结

1. **双项目架构**：采用"Python 模型训练 + C# 桌面应用"分离架构，训练与部署职责清晰
2. **多模型支持**：实现了 C_patch 专用分类器和 ResNet-18 迁移学习两种方案
3. **端到端流程**：从 GAN 图像生成 → 数据集构建 → 模型训练 → ONNX 导出 → 桌面应用推理，形成完整闭环
4. **人脸检测预处理**：集成 YOLOv8 人脸检测，聚焦面部区域进行 Deepfake 分析
5. **视频逐帧分析**：每秒 3 帧采样 + 人脸检测 + GAN 分类 + 概率聚合

### 7.2 技术创新点

1. **GAN 指纹溯源能力**：不仅检测真假，还能识别具体的 GAN 生成模型类型（PGGAN / StarGAN / StyleGAN），实现溯源取证
2. **等化学习率复现**：精确复现了 TensorFlow 版的 Equalized Learning Rate 初始化策略，确保与原始 GAN Fingerprints 论文一致
3. **跨平台 ONNX 部署**：训练模型通过 ONNX 格式导出的 C# 应用，支持 Windows 原生桌面应用的高速推理
4. **鲁棒性评估体系**：设计了 10 种图像退化组合的评估方案，全面测试模型在实际场景中的表现
5. **WinUI 3 现代化 UI**：采用 Windows 最新原生 UI 框架，Mica 云母效果、暗色模式、流畅设计体系

### 7.3 使用的关键技术栈

| 领域 | 技术 | 用途 |
|------|------|------|
| 深度学习框架 | PyTorch 2.0+ | 模型训练与推理 |
| 模型导出 | ONNX / onnxruntime | 跨平台模型部署 |
| 目标检测 | YOLOv8 (Ultralytics / YoloSharp) | 人脸检测 |
| GAN 生成 | StudioGAN | 生成训练数据 |
| 桌面 UI | WinUI 3 / Windows App SDK 2.0 | 应用界面 |
| 编程模式 | MVVM / CommunityToolkit.Mvvm | UI 架构 |
| 视频处理 | FFMpegCore | 视频帧提取 |
| 图像处理 | ImageSharp / Pillow / BitmapDecoder | 图像预处理 |
| 依赖注入 | Microsoft.Extensions.DependencyInjection | 服务管理 |

---

## 8. 后续工作展望

### 8.1 模型改进

- [ ] **增加 GAN 类型**：引入更多 GAN 架构（如 Diffusion Model、VQGAN、DALL-E 等）
- [ ] **改进模型架构**：尝试 Vision Transformer（ViT）、ConvNeXt 等更先进的 backbone
- [ ] **对抗训练**：引入对抗样本训练提高模型鲁棒性
- [ ] **模型集成**：多模型集成投票提高准确率
- [ ] **轻量化**：模型蒸馏/剪枝，减少 ONNX 模型大小

### 8.2 数据集扩展

- [ ] **扩大规模**：每类 GAN 生成更多样本（10,000+）
- [ ] **真实场景数据**：包含经过压缩、裁剪、篡改的真实 Deepfake 视频
- [ ] **跨数据集验证**：在 FF++、DFDC、Celeb-DF 等公开数据集上验证

### 8.3 应用功能增强

- [ ] **实时检测**：支持摄像头实时视频分析
- [ ] **批量处理**：多文件/多目录批量检测
- [ ] **结果导出**：支持 CSV、PDF 等格式的报告导出
- [ ] **ONNX 模型版本管理**：支持模型热切换和版本对比
- [ ] **真实历史记录**：集成 SQLite/JSON 持久化存储
- [ ] **音频检测**：扩展支持 Audio Deepfake 检测
- [ ] **渐进式 Web 版本**：使用 ONNX Runtime Web 构建浏览器端版本

### 8.4 部署与运维

- [ ] **MSIX 打包**：Windows Store 发布
- [ ] **自动更新**：集成 Windows App SDK 的自动更新机制
- [ ] **性能优化**：GPU 推理加速（DirectML / CUDA）
- [ ] **日志系统**：结构化日志 + Crash 上报

---

## 附录

### A. 项目 Git 提交记录

**模型训练项目**（`E:\paper\DeepfakeDetection`）：
```
6194d51 back
9ed5c9c back
f5a57c2 back
0d28ec7 back
```

**桌面应用项目**（`E:\Projects\DeepfakeDetection.App`）：
```
cefdf94 可以交差了
3b275bd 基本完工
8eed8f9 基本完成
8c365d0 ffmpeg
0019282 状态恢复
af25ea9 bugged
bc05880 检测修改
f843583 hyw
136cc97 mvvm
ef4d9df test
4e754a7 Initial
```

### B. 依赖清单

**Python 项目**（`requirements.txt`）：
```
torch>=2.0.0
torchvision>=0.15.0
Pillow>=9.0.0
numpy>=1.21.0
tqdm>=4.60.0
matplotlib
ultralytics
```

**C# 项目**（`DeepfakeDetection.csproj` NuGet 包）：
```
CommunityToolkit.Mvvm 8.4.2
FFMpegCore 5.4.0
Microsoft.Extensions.DependencyInjection 11.0.0-preview
Microsoft.ML.OnnxRuntime 1.25.1
Microsoft.WindowsAppSDK 2.0.1
YoloSharp 6.1.0
```

### C. 模型文件清单

| 文件 | 位置 | 大小 |
|------|------|------|
| `resnet_gan_classifier.onnx` | `dist/` | 108 KB (+ 42.6 MB weight data) |
| `resnet_gan_classifier.onnx` | `Assets/Models/` | 108 KB (+ 42.6 MB) |
| `yolov8n-face.onnx` | `misc/` 和 `Assets/Models/` | 12.7 MB |
| `best_model.pth` | `dist/` | 128 MB |
| `final_model.pth` | `dist/` | 128 MB |
| 5 个 epoch 检查点 | `dist/` | 各 128 MB |

---

*报告完*
