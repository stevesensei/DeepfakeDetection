# GAN 指纹分类器 — 项目详细讲解

> 本文档面向人工智能领域几乎零基础的读者，从最基本的概念讲起，逐步深入到每一行代码的细节。

---

## 目录

1. [项目总览：我们在做什么？](#1-项目总览我们在做什么)
2. [前置知识速补](#2-前置知识速补)
   - 2.1 [什么是 GAN？](#21-什么是-gan)
   - 2.2 [什么是分类器？](#22-什么是分类器)
   - 2.3 [什么是卷积神经网络（CNN）？](#23-什么是卷积神经网络cnn)
   - 2.4 [训练是什么意思？](#24-训练是什么意思)
   - 2.5 [TensorFlow 与 PyTorch](#25-tensorflow-与-pytorch)
3. [项目文件结构与职责](#3-项目文件结构与职责)
4. [equalized_layers.py — 基础构建模块](#4-equalized_layerspy--基础构建模块)
   - 4.1 [为什么要自己写层？](#41-为什么要自己写层)
   - 4.2 [EqualizedConv2d 逐行讲解](#42-equalizedconv2d-逐行讲解)
   - 4.3 [EqualizedLinear 逐行讲解](#43-equalizedlinear-逐行讲解)
   - 4.4 [Downscale2d 逐行讲解](#44-downscale2d-逐行讲解)
5. [model.py — 分类器网络主体](#5-modelpy--分类器网络主体)
   - 5.1 [原始 TF 架构回顾](#51-原始-tf-架构回顾)
   - 5.2 [nf 函数：特征图数量的计算规则](#52-nf-函数特征图数量的计算规则)
   - 5.3 [C_patch 类逐段讲解](#53-c_patch-类逐段讲解)
   - 5.4 [网络结构可视化](#54-网络结构可视化)
6. [dataset.py — 数据加载](#6-datasetpy--数据加载)
   - 6.1 [数据集的组织方式](#61-数据集的组织方式)
   - 6.2 [扫描与构建样本列表](#62-扫描与构建样本列表)
   - 6.3 [GANImageDataset 类](#63-ganimagedataset-类)
   - 6.4 [数据预处理：Resize、翻转、归一化](#64-数据预处理resize翻转归一化)
   - 6.5 [训练集与验证集的划分](#65-训练集与验证集的划分)
7. [utils.py — 工具函数](#7-utilspy--工具函数)
8. [train.py — 训练脚本](#8-trainpy--训练脚本)
   - 8.1 [命令行参数](#81-命令行参数)
   - 8.2 [训练循环详解](#82-训练循环详解)
   - 8.3 [验证循环详解](#83-验证循环详解)
   - 8.4 [模型保存策略](#84-模型保存策略)
9. [test.py — 推理脚本](#9-testpy--推理脚本)
   - 9.1 [单张图片分类](#91-单张图片分类)
   - 9.2 [目录批量分类](#92-目录批量分类)
10. [从零开始运行项目](#10-从零开始运行项目)
11. [常见问题解答](#11-常见问题解答)

---

## 1. 项目总览：我们在做什么？

### 问题背景

现在有一批图片，有的来自真实相机拍摄（"真实图片"），有的来自不同的 GAN（生成对抗网络）模型生成（"假图片"）。不同 GAN 生成图片时，会在图片中留下独特的"指纹"痕迹——就像不同品牌的相机会在照片上留下不同的噪点模式一样。

### 我们的目标

构建一个**多分类器**，输入一张 128×128 的图片，输出这张图片最可能来自哪个源头。分类类别包括：

| 类别          | 说明             |
| ----------- | -------------- |
| `real/`     | 真实图片           |
| `StyleGAN/` | StyleGAN 生成的图片 |
| `DCGAN/`    | DCGAN 生成的图片    |
| `SNGAN/`    | SNGAN 生成的图片    |
| `BigGAN/`   | BigGAN 生成的图片   |

### 技术路线

我们复现了论文 *"GAN Fingerprints"* 中的分类器网络 `C_patch`，将原始的 TensorFlow 实现改写为 PyTorch 实现。核心原则是**严格复现**——网络结构、权重初始化方式、激活函数、下采样方法等都和原版一一对应。

---

## 2. 前置知识速补

### 2.1 什么是 GAN？

**GAN（Generative Adversarial Network，生成对抗网络）** 是一种能"造假"的 AI 模型。它由两部分组成：

- **生成器（Generator）**：负责生成假图片，试图骗过判别器
- **判别器（Discriminator）**：负责判断一张图片是真的还是假的

经过大量训练后，生成器能产生非常逼真的假图片。但不同架构的 GAN（如 DCGAN、SNGAN、StyleGAN 等）生成的图片有各自独特的统计特征——这就是所谓的"指纹"。

### 2.2 什么是分类器？

分类器是一个函数 `f(图片) → 类别`。在我们的场景中：

```
输入：一张 128×128 的 RGB 图片（3个颜色通道）
输出：5 个分数（分别对应 5 个类别的"可能性"）
```

分数最高的那个类别就是预测结果。这些未归一化的分数叫做 **logits**，经过 softmax 可以变成概率值。

### 2.3 什么是卷积神经网络（CNN）？

CNN 是处理图片最常用的网络结构。它的核心操作是**卷积**——用一个小窗口（叫"卷积核"或"滤波器"）在图片上滑动，提取局部特征。

**关键概念一览：**

| 概念                 | 通俗解释                  |
| ------------------ | --------------------- |
| 卷积层（Conv2d）        | 用小窗口扫描图片，提取边缘、纹理等局部特征 |
| 池化层（Pool）          | 缩小图片尺寸，保留最重要的信息       |
| 全连接层（Linear/Dense） | 将所有特征综合起来，输出最终判断      |
| 激活函数（LeakyReLU）    | 给网络加入非线性，让它能学习复杂关系    |
| 特征图（Feature Map）   | 卷积层的输出，可以理解为一层"特征检测器" |

**为什么需要缩小图片？** 初始图片 128×128 太大了，包含太多细节。通过多次"卷积+池化"，图片尺寸逐渐缩小（128→64→32→16→8→4），但每层的特征图数量增加（3→16→32→64→128→256→512），相当于从"看细节"变成"看整体"。

### 2.4 训练是什么意思？

**训练 = 让分类器从数据中学习**。过程如下：

1. 从数据集中取一批图片和它们的正确标签
2. 把图片送入分类器，得到预测结果
3. 用**损失函数**（我们用的是交叉熵损失）衡量预测和真实标签的差距
4. 用**优化器**（我们用的是 Adam）根据差距调整网络参数
5. 重复以上步骤很多次，直到预测越来越准

**关键术语：**

| 术语                 | 含义                   |
| ------------------ | -------------------- |
| Epoch              | 把整个训练集遍历一遍           |
| Batch              | 一次处理的图片数量（如 32 张）    |
| 学习率（Learning Rate） | 每次调参的步长大小            |
| 损失函数               | 衡量"预测多离谱"的数学公式       |
| 过拟合                | 模型在训练集上表现好、但在新数据上表现差 |
| 验证集                | 不参与训练的数据，用来检测是否过拟合   |

### 2.5 TensorFlow 与 PyTorch

原始代码用 **TensorFlow**（Google 开发）写的。我们需要改写成 **PyTorch**（Meta 开发）。两者都是深度学习框架，但写法不同：

| 对比项    | TensorFlow (原版)            | PyTorch (我们)             |
| ------ | -------------------------- | ------------------------ |
| 网络定义方式 | 函数式（先用公式定义计算图，再运行）         | 面向对象（定义一个 `nn.Module` 类） |
| 数据格式   | NCHW（批次、通道、高、宽）            | NCHW（相同）                 |
| 会话机制   | 需要 `tf.Session()` 来运行      | 直接执行，无需会话                |
| 权重初始化  | `use_wscale`（Equalized LR） | 我们手动复现了相同的初始化方式          |
| 下采样    | `tf.nn.avg_pool`           | `nn.AvgPool2d`           |
| 卷积填充   | `REFLECT` 模式               | `nn.ReflectionPad2d`     |

---

## 3. 项目文件结构与职责

```
DeepfakeDetection/
├── datasets/                  # 数据目录
│   ├── real/                  # 真实图片（手动放入 .jpg/.png 文件）
│   ├── BigGAN/                # BigGAN 生成的图片
│   ├── DCGAN/                 # DCGAN 生成的图片
│   ├── SNGAN/                 # SNGAN 生成的图片
│   ├── StyleGAN/              # StyleGAN 生成的图片
│   └── train/face/            # (原始数据，不参与分类)
├── equalized_layers.py        # 自定义网络层（严格复现 TF 的 wscale）
├── model.py                   # C_patch 分类器网络定义
├── dataset.py                 # 数据集加载与预处理
├── utils.py                   # 工具函数（保存模型、日志等）
├── train.py                   # 训练脚本（入口）
├── test.py                    # 推理/测试脚本
├── requirements.txt            # Python 依赖包列表
└── teach.md                    # 本文档
```

**各文件职责一句话总结：**

| 文件                    | 一句话说明                                                     |
| --------------------- | --------------------------------------------------------- |
| `equalized_layers.py` | 定义了三种自定义层：带反射填充+wscale 初始化的卷积层、带 wscale 初始化的全连接层、平均池化下采样层 |
| `model.py`            | 用上面定义的层，按照原论文架构，组装出完整的 C_patch 分类网络                       |
| `dataset.py`          | 负责从磁盘读取图片，分配标签，做预处理，然后交给训练脚本使用                            |
| `train.py`            | 把数据喂给模型，计算损失，更新参数，循环往复直到模型学好                              |
| `test.py`             | 加载训练好的模型，对新的图片做分类判断                                       |
| `utils.py`            | 一些被多个脚本共用的辅助函数                                            |

---

## 4. equalized_layers.py — 基础构建模块

### 4.1 为什么要自己写层？

PyTorch 自带 `nn.Conv2d`、`nn.Linear` 等层，为什么要自己定义？

**原因：原始 TensorFlow 代码使用了一种叫 "Equalized Learning Rate"（等化学习率）的权重初始化策略，PyTorch 没有内置这种策略。**

普通做法：用 `nn.init.kaiming_normal_` 初始化权重，标准差 = `√(2/fan_in)`。

wscale 做法：先用 `N(0, 1)` 初始化权重（标准差=1 的正态分布），然后乘以 `wscale = gain / √(fan_in)`。

数学效果上，两种方法产生的权重的标准差相同，都是 `gain / √(fan_in)`。但 wscale 的意义在于：它在训练期间保持了各层梯度的尺度一致，使得不同层的学习速率更加均衡。这是 StyleGAN 系列工作的核心技巧。

**另一个原因：反射填充。** 原始 TF 代码在卷积时使用 `REFLECT` 模式填充边界，而 PyTorch 默认使用零填充（zero padding）。反射填充在边界处能减少伪影，对于 GAN 指纹这种细微特征很重要。

### 4.2 EqualizedConv2d 逐行讲解

```python
class EqualizedConv2d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, gain=np.sqrt(2), use_wscale=True):
```

**参数说明：**

| 参数             | 含义           | 示例值                           |
| -------------- | ------------ | ----------------------------- |
| `in_channels`  | 输入特征图的通道数    | 3（RGB图片）/ 32（中间层）             |
| `out_channels` | 输出特征图的通道数    | 16 / 64 / 512                 |
| `kernel_size`  | 卷积核的大小       | 3（3×3卷积）/ 1（1×1卷积）            |
| `gain`         | He 初始化中的增益系数 | √2（ReLU/LeakyReLU 后） / 1（输出层） |
| `use_wscale`   | 是否使用等化学习率    | True                          |

```python
        fan_in = in_channels * kernel_size * kernel_size
        self.wscale = gain / np.sqrt(fan_in)
```

`fan_in` 是"扇入数"——一个输出神经元连接多少个输入神经元。对于卷积层，`fan_in = 输入通道数 × 核高 × 核宽`。

`wscale` 就是等化学习率的缩放系数。例如一个 3→16 的 3×3 卷积：

- `fan_in = 3 × 3 × 3 = 27`
- `wscale = √2 / √27 ≈ 0.272`

```python
        self.weight = nn.Parameter(torch.randn(out_channels, in_channels, kernel_size, kernel_size))
        self.bias = nn.Parameter(torch.zeros(out_channels))
```

`nn.Parameter` 告诉 PyTorch："这些是需要被优化的参数"。PyTorch 会自动计算它们的梯度。

权重的形状是 `[out_channels, in_channels, H, W]`，这是 PyTorch 卷积权重的标准格式。

```python
    def _reset_parameters(self):
        if self.use_wscale:
            nn.init.normal_(self.weight, mean=0.0, std=1.0)  # 先用 N(0,1) 初始化
            with torch.no_grad():
                self.weight.mul_(self.wscale)                  # 再乘以 wscale
        else:
            std = self.gain / np.sqrt(self.in_channels * self.kernel_size ** 2)
            nn.init.normal_(self.weight, mean=0.0, std=std)   # 直接用 He 初始化
        nn.init.zeros_(self.bias)                               # 偏置初始化为 0
```

`with torch.no_grad():` 表示"这次操作不要记录到梯度计算图中"。`mul_` 是原地乘法。

```python
    def forward(self, x):
        if self.kernel_size > 1:
            x = F.pad(x, (1, 1, 1, 1), mode='reflect')  # 反射填充
        return F.conv2d(x, self.weight, bias=self.bias, stride=1, padding=0)
```

**前向传播过程：**

1. 如果卷积核大于 1×1，先对输入做**反射填充**（在四周各填充1个像素，用镜像反射填充）
2. 然后做标准卷积运算（padding=0 因为已经手动填充了）

**为什么用 `F.pad` 而不是 `Conv2d` 的 `padding` 参数？** 因为 PyTorch 的 `Conv2d(padding=1)` 使用零填充，而原始代码用的是反射填充。所以我们要先手动用反射方式填充，再做无填充（padding=0）的卷积。

### 4.3 EqualizedLinear 逐行讲解

全连接层（也叫线性层、密集层）的 wscale 复现逻辑和卷积层几乎一样：

```python
class EqualizedLinear(nn.Module):
    def __init__(self, in_features, out_features, gain=np.sqrt(2), use_wscale=True):
```

| 参数             | 含义                                 |
| -------------- | ---------------------------------- |
| `in_features`  | 输入特征数（如 8192 = 512通道 × 4 × 4 空间尺寸） |
| `out_features` | 输出特征数（如 512 或 num_classes）         |
| `gain`         | 增益（隐藏层用 √2，最终输出层用 1）               |

```python
        fan_in = in_features
        self.wscale = gain / np.sqrt(fan_in)
```

全连接层的 `fan_in` 就是输入维度，比卷积层更简单。

```python
    def forward(self, x):
        if x.dim() > 2:
            x = x.view(x.size(0), -1)  # 展平：[batch, C, H, W] → [batch, C*H*W]
        return F.linear(x, self.weight, bias=self.bias)
```

如果输入是多维的（比如从卷积层出来的 `[batch, 512, 4, 4]`），先展平成 `[batch, 8192]`，再做矩阵乘法。这对应原 TF 代码中 `dense` 函数内的 `tf.reshape(x, [-1, np.prod([d.value for d in x.shape[1:]])])`。

### 4.4 Downscale2d 逐行讲解

```python
class Downscale2d(nn.Module):
    def __init__(self, factor=2):
        super().__init__()
        self.factor = factor

    def forward(self, x):
        if self.factor == 1:
            return x
        return F.avg_pool2d(x, kernel_size=self.factor, stride=self.factor, padding=0)
```

这是对原 TF 代码中 `downscale2d` 的精确复现：

```python
# 原 TF 代码:
return tf.nn.avg_pool(x, ksize=[1,1,factor,factor], strides=[1,1,factor,factor], padding='VALID')
```

两者完全等价：用 2×2 的窗口做平均池化，步长也是 2，效果是将图片的长宽各缩小一半。比如从 128×128 变成 64×64。

**为什么用池化而不是步长卷积？** 原论文选择了这种方式来下采样，我们严格遵循。

---

## 5. model.py — 分类器网络主体

### 5.1 原始 TF 架构回顾

原版 `C_patch`（在 `networks.py` 中）的关键参数：

```python
C_im = EasyDict(func='networks.C_patch', fmap_base=1024, fmap_max=512, latent_res=-1, mode='postpool', switching_res=4)
```

| 参数                 | 值            | 含义                   |
| ------------------ | ------------ | -------------------- |
| `fmap_base`        | 1024         | 特征图数量的基础值            |
| `fmap_max`         | 512          | 特征图数量的上限             |
| `latent_res`       | -1           | -1 表示最终使用全连接层（而非全卷积） |
| `mode`             | `'postpool'` | 先卷积再池化（而非先池化再卷积）     |
| `switching_res`    | 4            | 在什么分辨率切换下采样策略        |
| `use_wscale`       | True         | 使用等化学习率              |
| `mbstd_group_size` | 0            | 不使用小批量标准差层           |

### 5.2 nf 函数：特征图数量的计算规则

```python
def nf(stage, fmap_base=1024, fmap_decay=1.0, fmap_max=512):
    return min(int(fmap_base / (2.0 ** (stage * fmap_decay))), fmap_max)
```

这个函数决定了网络每一层有多少个特征图（通道数）。`stage` 从高层到低层递减：

| stage | 计算                | 结果（fmap_base=1024, fmap_max=512） |
| ----- | ----------------- | -------------------------------- |
| 6     | min(1024/64, 512) | **16**                           |
| 5     | min(1024/32, 512) | **32**                           |
| 4     | min(1024/16, 512) | **64**                           |
| 3     | min(1024/8, 512)  | **128**                          |
| 2     | min(1024/4, 512)  | **256**                          |
| 1     | min(1024/2, 512)  | **512**                          |

**直观理解：** 随着图片尺寸缩小（分辨率降低），特征图数量增加——这是 CNN 的经典设计。低分辨率时"看整体"，需要更多通道来捕捉高级语义。

### 5.3 C_patch 类逐段讲解

#### 初始化参数

```python
class C_patch(nn.Module):
    def __init__(self, num_channels=3, resolution=128, label_size=0,
                 fmap_base=1024, fmap_decay=1.0, fmap_max=512,
                 latent_res=-1, mode='postpool', switching_res=4,
                 use_wscale=True, mbstd_group_size=0, fused_scale=False):
```

| 参数              | 默认值          | 含义                 |
| --------------- | ------------ | ------------------ |
| `num_channels`  | 3            | 输入图片通道数（RGB=3）     |
| `resolution`    | 128          | 输入图片分辨率            |
| `label_size`    | 0（运行时设为类别数）  | 输出类别数              |
| `latent_res`    | -1           | 潜在空间分辨率。-1 表示用全连接头 |
| `mode`          | `'postpool'` | 下采样模式              |
| `switching_res` | 4            | 切换分辨率的阈值           |

#### 关键的 log2 计算

```python
self.resolution_log2 = int(np.log2(resolution))    # 128 → 7
self.latent_res_log2 = 2 if latent_res == -1 else int(np.log2(latent_res))  # -1 → 2
self.switching_res_log2 = int(np.log2(switching_res))  # 4 → 2
```

在使用 128×128 图片、`latent_res=-1`、`switching_res=4` 的配置下：

- `resolution_log2 = 7`（因为 2⁷ = 128）
- `latent_res_log2 = 2`（因为 2² = 4，即最终的 4×4 特征图）
- `switching_res_log2 = 2`（因为 2² = 4）

#### 构建 block 的核心循环

```python
for res in range(resolution_log2, latent_res_log2 - 1, -1):
    # res 取值: 7, 6, 5, 4, 3, 2
```

对于每个分辨率级别 `res`（从 7 到 2），有两种情况：

**情况 1：`res > latent_res_log2`（即 res > 2，对应 res=7,6,5,4,3）**

此时判断是否需要做卷积：

```python
if (mode == 'postpool' and res > switching_res_log2) or \
   (mode == 'predownscale' and res <= switching_res_log2):
```

当 `mode='postpool'` 且 `res > 2` 时，条件为 True（因为 switching_res_log2=2）。所以 res=7,6,5,4,3 都要走卷积路径：

```
Conv0(3×3) → LeakyReLU → Conv1(3×3) → LeakyReLU → AvgPool(2×2)
```

**情况 2：`res <= latent_res_log2`（即 res=2，对应 4×4）**

此时进入最终分类头：

```
Conv0(3×3) → LeakyReLU → Flatten → Dense1 → LeakyReLU → Dense2(输出)
```

其中 `Dense1` 输出维度是 `max(nf(1), label_size) = max(512, num_classes)`，`Dense2` 输出维度是 `label_size = num_classes`。

**注意 `gain=1.0`：** 最终的 `Dense2` 层使用 `gain=1.0` 而不是默认的 `√2`，因为它后面没有激活函数，不需要 He 初始化的增益。

### 5.4 网络结构可视化

以 `label_size=5`（5 个类别）为例，完整网络结构如下：

```
输入: [batch, 3, 128, 128]

res=7 (128×128):
  EqualizedConv2d(3→16, k=3)    → [batch, 16, 128, 128]
  LeakyReLU(0.2)                → [batch, 16, 128, 128]
  EqualizedConv2d(16→32, k=3)   → [batch, 32, 128, 128]
  LeakyReLU(0.2)                → [batch, 32, 128, 128]
  AvgPool(2×2)                  → [batch, 32, 64, 64]

res=6 (64×64):
  EqualizedConv2d(32→32, k=3)   → [batch, 32, 64, 64]
  LeakyReLU(0.2)                → [batch, 32, 64, 64]
  EqualizedConv2d(32→64, k=3)   → [batch, 64, 64, 64]
  LeakyReLU(0.2)                → [batch, 64, 64, 64]
  AvgPool(2×2)                  → [batch, 64, 32, 32]

res=5 (32×32):
  EqualizedConv2d(64→64, k=3)   → [batch, 64, 32, 32]
  LeakyReLU(0.2)                → [batch, 64, 32, 32]
  EqualizedConv2d(64→128, k=3)  → [batch, 128, 32, 32]
  LeakyReLU(0.2)                → [batch, 128, 32, 32]
  AvgPool(2×2)                  → [batch, 128, 16, 16]

res=4 (16×16):
  EqualizedConv2d(128→128, k=3) → [batch, 128, 16, 16]
  LeakyReLU(0.2)                 → [batch, 128, 16, 16]
  EqualizedConv2d(128→256, k=3)  → [batch, 256, 16, 16]
  LeakyReLU(0.2)                 → [batch, 256, 16, 16]
  AvgPool(2×2)                   → [batch, 256, 8, 8]

res=3 (8×8):
  EqualizedConv2d(256→256, k=3)  → [batch, 256, 8, 8]
  LeakyReLU(0.2)                 → [batch, 256, 8, 8]
  EqualizedConv2d(256→512, k=3)  → [batch, 512, 8, 8]
  LeakyReLU(0.2)                 → [batch, 512, 8, 8]
  AvgPool(2×2)                   → [batch, 512, 4, 4]

res=2 (4×4), 分类头:
  EqualizedConv2d(512→512, k=3)  → [batch, 512, 4, 4]
  LeakyReLU(0.2)                 → [batch, 512, 4, 4]
  Flatten                        → [batch, 8192]
  EqualizedLinear(8192→512)      → [batch, 512]
  LeakyReLU(0.2)                 → [batch, 512]
  EqualizedLinear(512→5, gain=1) → [batch, 5]

输出: [batch, 5]  (5 个类别的 logits)
```

**总参数量：8,913,797**

---

## 6. dataset.py — 数据加载

### 6.1 数据集的组织方式

我们的数据目录结构：

```
datasets/
├── real/          ← 真实图片
│   ├── img001.jpg
│   ├── img002.jpg
│   └── ...
├── BigGAN/        ← BigGAN 生成
│   ├── biggan_001.png
│   └── ...
├── DCGAN/         ← DCGAN 生成
│   └── ...
├── SNGAN/         ← SNGAN 生成
│   └── ...
└── StyleGAN/      ← StyleGAN 生成
    └── ...
```

**关键规则：**

- 每个直接子文件夹名就是类别名
- 只扫描子文件夹下的直接图片文件，不递归进入更深层的子目录
- 支持的图片格式：`.jpg`, `.jpeg`, `.png`, `.bmp`, `.tiff`, `.webp`
- 空目录会被自动跳过（不会成为类别）

### 6.2 扫描与构建样本列表

```python
def scan_dataset(data_root):
    classes = sorted([
        d for d in os.listdir(data_root)
        if os.path.isdir(os.path.join(data_root, d)) and
        len(find_image_files(os.path.join(data_root, d))) > 0
    ])
    class_to_idx = {cls_name: idx for idx, cls_name in enumerate(classes)}
```

这段代码做的事情：

1. 列出 `data_root` 下的所有子目录
2. 过滤掉没有图片的空目录（比如还没放图片的 `real/` 目录）
3. 按字母顺序排序，确保类别编号是稳定的
4. 构建 `class_to_idx` 映射，如 `{'BigGAN': 0, 'DCGAN': 1, 'SNGAN': 2, 'StyleGAN': 3}`

**为什么排序很重要？** 因为下次运行时如果目录顺序变了，类别编号也会变，模型就对不上了。排序保证了确定性。

### 6.3 GANImageDataset 类

```python
class GANImageDataset(Dataset):
    def __init__(self, data_root, transform=None):
```

`GANImageDataset` 继承自 PyTorch 的 `Dataset` 类，需要实现两个方法：

- `__len__`：返回数据集中图片总数
- `__getitem__`：给定索引，返回一对 `(图片张量, 标签整数)`

```python
    def __getitem__(self, index):
        img_path, label = self.samples[index]
        img = Image.open(img_path).convert('RGB')  # 确保是 RGB
        if self.transform is not None:
            img = self.transform(img)               # 应用预处理
        return img, label
```

**`.convert('RGB')`** 很重要——有些图片可能是灰度图或有 Alpha 通道（RGBA），我们需要统一转成 RGB 三通道。

### 6.4 数据预处理：Resize、翻转、归一化

```python
def get_transforms(split='train', resolution=128):
    if split == 'train':
        return transforms.Compose([
            transforms.Resize((128, 128)),           # 缩放到 128×128
            transforms.RandomHorizontalFlip(p=0.5),  # 50% 概率水平翻转（数据增强）
            transforms.ToTensor(),                   # HWC [0,255] → CHW [0,1]
            transforms.Normalize(                    # [0,1] → [-1,1]
                mean=[0.5, 0.5, 0.5],
                std=[0.5, 0.5, 0.5]
            ),
        ])
```

**每一步的作用：**

1. **Resize(128, 128)**：原文要求输入是 128×128 的正方形图片
2. **RandomHorizontalFlip(p=0.5)**：数据增强——以 50% 的概率左右翻转图片。对应原 TF 代码中的 `lr_mirror_augment=True`。这样同一张图片在训练中有两种变体，让模型学到"翻转不变性"
3. **ToTensor()**：将 PIL 图片转为 PyTorch 张量，同时把像素值从 [0, 255] 缩放到 [0, 1]，维度从 HWC 变为 CHW
4. **Normalize([0.5], [0.5])**：把 [0, 1] 变成 [-1, 1]。公式是 `(x - mean) / std = (x - 0.5) / 0.5 = 2x - 1`。这对应原 TF 代码中的 `drange_net = [-1, 1]`

**验证集不使用随机翻转**，因为验证要稳定可复现。

### 6.5 训练集与验证集的划分

```python
def get_data_loaders(data_root, batch_size=32, resolution=128, val_ratio=0.2, num_workers=4, seed=1000):
```

- 按比例 `val_ratio=0.2`（20%）随机划分验证集
- 使用固定随机种子 `seed=1000` 确保划分可复现
- 返回 `(train_loader, val_loader, num_classes, class_to_idx)`

**为什么需要验证集？** 训练数据用来调整参数，验证数据用来检测模型是否过拟合。如果训练准确率很高但验证准确率很低，说明模型只是在"背答案"而不是"理解规律"。

---

## 7. utils.py — 工具函数

这个文件包含一些被多个脚本共用的辅助函数：

### adjust_dynamic_range

```python
def adjust_dynamic_range(data, drange_in, drange_out):
```

将数值范围从 `drange_in` 线性映射到 `drange_out`。例如从 [0, 255] 映射到 [-1, 1]：

```
scale = (1 - (-1)) / (255 - 0) = 2/255
bias = -1 - 0 * 2/255 = -1
result = data * 2/255 - 1
```

### AverageMeter

```python
class AverageMeter:
```

一个简单的滑动平均器，用来跟踪训练过程中的平均损失和准确率。用法：

```python
meter = AverageMeter()
meter.update(loss_value, batch_size)
print(meter.avg)  # 打印平均值
```

### save_checkpoint / load_checkpoint

```python
def save_checkpoint(state, filepath):
    torch.save(state, filepath)

def load_checkpoint(filepath, device='cpu'):
    return torch.load(filepath, map_location=device)
```

保存/加载训练状态。`state` 字典通常包含：

- `epoch`：当前训练到第几轮
- `model_state_dict`：模型参数
- `optimizer_state_dict`：优化器状态
- `best_val_acc`：最佳验证准确率
- `num_classes`：类别数
- `class_to_idx`：类别映射
- `config`：训练配置

### setup_logger

```python
def setup_logger(name, log_file=None, level=logging.INFO):
```

创建一个日志记录器，同时输出到控制台和日志文件。训练过程中所有进度信息都会被记录。

---

## 8. train.py — 训练脚本

### 8.1 命令行参数

```bash
python train.py --data_root datasets --output_dir results --epochs 100 --batch_size 32 --lr 0.001
```

| 参数                | 默认值        | 说明                  |
| ----------------- | ---------- | ------------------- |
| `--data_root`     | `datasets` | 数据目录路径              |
| `--output_dir`    | `results`  | 输出目录（模型和日志）         |
| `--epochs`        | 100        | 训练总轮数               |
| `--batch_size`    | 32         | 每批图片数               |
| `--lr`            | 0.001      | 学习率                 |
| `--val_ratio`     | 0.2        | 验证集比例               |
| `--seed`          | 1000       | 随机种子                |
| `--resume`        | None       | 从哪个 checkpoint 恢复训练 |
| `--resolution`    | 128        | 图片分辨率               |
| `--fmap_base`     | 1024       | 特征图基础数量             |
| `--fmap_max`      | 512        | 特征图最大数量             |
| `--latent_res`    | -1         | 潜在分辨率（-1=全连接头）      |
| `--mode`          | `postpool` | 下采样模式               |
| `--switching_res` | 4          | 分辨率切换阈值             |
| `--gpu`           | 0          | GPU 编号（-1 表示 CPU）   |

### 8.2 训练循环详解

```python
def train_one_epoch(model, train_loader, criterion, optimizer, device, epoch, logger):
    model.train()  # 切换到训练模式（启用 Dropout 等，虽然本模型没有 Dropout）
    for batch_idx, (images, labels) in enumerate(train_loader):
        images = images.to(device)    # 把数据搬到 GPU
        labels = labels.to(device)

        optimizer.zero_grad()          # 清空上一步的梯度
        logits = model(images)         # 前向传播：图片 → 模型 → 预测值
        loss = criterion(logits, labels)  # 计算损失
        loss.backward()                # 反向传播：计算梯度
        optimizer.step()               # 更新参数：用梯度调整权重

        preds = logits.argmax(dim=1)   # 取预测类别
        correct = (preds == labels).float().sum().item()
        batch_acc = correct / labels.size(0)
```

**这是深度学习训练的核心循环，每一步的含义：**

1. `optimizer.zero_grad()`：PyTorch 会累积梯度，每次更新前需要清零
2. `model(images)`：把一批图片送入网络，得到预测结果
3. `criterion(logits, labels)`：计算预测和真实标签之间的差距
4. `loss.backward()`：通过链式法则，从损失函数反向计算每个参数的梯度
5. `optimizer.step()`：根据梯度更新模型参数

### 8.3 验证循环详解

```python
def validate(model, val_loader, criterion, device):
    model.eval()  # 切换到评估模式
    with torch.no_grad():  # 不计算梯度，节省内存和时间
        for images, labels in val_loader:
            logits = model(images)
            loss = criterion(logits, labels)
            preds = logits.argmax(dim=1)
            ...
```

**`model.eval()` 和 `model.train()` 的区别：** 对于我们这个模型没有本质区别（因为模型里没有 Dropout 或 BatchNorm），但这是 PyTorch 的好习惯——有些层在训练和推理时行为不同。

**`torch.no_grad()`** 告诉 PyTorch 不需要计算梯度，因为验证时只做前向传播，不更新参数。这样可以节省大量内存。

### 8.4 模型保存策略

训练脚本采用两种保存策略：

1. **最佳模型**（`best_model.pth`）：每当验证准确率创新高时保存
2. **定期检查点**（`checkpoint_epoch_00XX.pth`）：每 10 个 epoch 保存一次
3. **最终模型**（`final_model.pth`）：训练结束时保存

每个保存文件包含：

```python
{
    'epoch': 50,                     # 当前 epoch
    'model_state_dict': {...},       # 模型参数
    'optimizer_state_dict': {...},    # 优化器状态
    'best_val_acc': 0.92,            # 最佳验证准确率
    'num_classes': 5,                 # 类别数
    'class_to_idx': {...},            # 类别映射
    'config': {...},                 # 训练配置
}
```

**为什么保存这么多信息？** 因为如果需要恢复训练，不仅需要模型参数，还需要优化器的动量状态、当前 epoch、类别映射等信息。

---

## 9. test.py — 推理脚本

### 9.1 单张图片分类

```bash
python test.py --model_path results/best_model.pth --input_path test_image.png
```

流程：

1. 加载训练好的模型和类别映射
2. 读取图片，转为 RGB，Resize 到 128×128
3. 归一化到 [-1, 1]
4. 送入模型得到 logits
5. 对 logits 做 softmax 得到概率
6. 输出预测类别和所有类别的概率

### 9.2 目录批量分类

```bash
python test.py --model_path results/best_model.pth --input_path datasets/StyleGAN
```

遍历目录下所有图片，对每张图片分类，最后统计各类别的占比。这对应原 TF 代码 `util_scripts.py` 中的 `classify` 函数。

---

## 10. 从零开始运行项目

### 步骤 1：准备数据

将真实图片放入 `datasets/real/`，各类 GAN 生成的图片分别放入对应目录。确保目录结构如下：

```
datasets/
├── real/
│   ├── 0001.jpg
│   ├── 0002.jpg
│   └── ...
├── BigGAN/
│   ├── 0001.png
│   └── ...
├── DCGAN/
│   └── ...
├── SNGAN/
│   └── ...
└── StyleGAN/
    └── ...
```

### 步骤 2：安装依赖

```bash
# 激活虚拟环境（项目已配置）
# 依赖已预装：torch, torchvision, Pillow, numpy, tqdm
```

### 步骤 3：开始训练

```bash
python train.py --data_root datasets --output_dir results --epochs 100 --batch_size 32 --lr 0.001
```

### 步骤 4：查看训练进度

训练日志会同时显示在控制台和 `results/train.log` 文件中。你会看到类似这样的输出：

```
Dataset: 50000 images, 5 classes
  [0] BigGAN: 10000 images
  [1] DCGAN: 10000 images
  [2] SNGAN: 10000 images
  [3] StyleGAN: 10000 images
  [4] real: 10000 images
Model: C_patch
Total parameters: 8,913,797
Epoch [1/100] Train Loss: 1.5234 Acc: 0.3512 | Val Loss: 1.4123 Acc: 0.3856
Epoch [2/100] Train Loss: 1.1234 Acc: 0.5123 | Val Loss: 1.0567 Acc: 0.5432
...
```

### 步骤 5：测试模型

```bash
# 单张图片
python test.py --model_path results/best_model.pth --input_path test_image.png

# 批量测试
python test.py --model_path results/best_model.pth --input_path datasets/StyleGAN
```

### 步骤 6：从断点恢复训练

```bash
python train.py --data_root datasets --output_dir results --resume results/checkpoint_epoch_0050.pth
```

---

## 11. 常见问题解答

### Q1: 为什么 Equalized Learning Rate 重要？

普通初始化方法（如 Kaiming/He 初始化）虽然让每层权重的初始分布良好，但在训练过程中，不同层的学习速率可能差异很大。Equalized Learning Rate 通过在初始化时统一缩放权重，使所有层在训练初期获得相似的梯度尺度，从而让优化器对所有层的"关注程度"更均衡。这在深层网络（如本项目的 30 层网络）中尤其重要。

### Q2: 为什么用反射填充而不是零填充？

零填充在图片边界处引入了不连续性（从某个像素值突然变成 0），而反射填充用镜像值填充，保持了边界的连续性。对于 GAN 指纹这种依赖高频细节的任务，边界处理的差异可能影响分类精度。

### Q3: 为什么 LeakyReLU 的负半轴斜率是 0.2？

这是原论文的选择。LeakyReLU(0.2) 意味着当输入为负时，输出是输入的 0.2 倍。这避免了 ReLU 的"神经元死亡"问题（当输入恒为负时，神经元完全失活）。0.2 是 GAN 相关论文中常用的经验值。

### Q4: `latent_res=-1` 是什么意思？

当 `latent_res=-1` 时，网络在 4×4 的特征图后不再继续做卷积+池化，而是将 4×4×512 的特征展平成 8192 维向量， 再通过两个全连接层输出最终分类结果。这对应原 TF 代码中的**全连接头**模式。

如果 `latent_res` 设为正值（如 4），则最终会用 1×1 卷积输出一个空间特征图，而不是全连接层。

### Q5: 为什么验证集和训练集的预处理不同？

训练集使用 `RandomHorizontalFlip`（随机水平翻转），这是一种数据增强技术，相当于让每张图片有正反两种版本，增加了训练数据的多样性，有助于减轻过拟合。

验证集不用翻转，因为验证的目的是在固定条件下评估模型性能，随机性只会增加方差，让评估结果不稳定。

### Q6: 如果类别图片数量非常不平衡怎么办？

当前实现没有处理类别不平衡问题。如果某些类别图片很少，可以考虑：

1. **过采样**：对少数类图片多采样几次
2. **加权损失**：在 `CrossEntropyLoss` 中设置 `weight` 参数，给少数类更大的权重
3. **数据增强**：对少数类做更多的随机翻转、颜色扰动等

这些可以在 `dataset.py` 和 `train.py` 中扩展实现。

### Q7: 训练需要多久？

取决于硬件和数据量。以 8,913,797 个参数的模型在单 GTX 1080 Ti 上为例：

- 每张图片大约 5ms（前向+反向）
- 每个 batch（32张）约 160ms
- 每轮 50,000 张图片约 50 个 batch，约 8 秒
- 100 个 epoch 约 13 分钟

以上是估算值，实际取决于 GPU 型号和数据量。

### Q8: 如何理解输出 logits 和 softmax 概率的关系？

`model(x)` 输出的是 **logits**（未归一化的原始分数），可以是任意实数。通过 `softmax(logits)` 可以将其转换为概率值（0 到 1 之间，总和为 1）。

在训练时，`CrossEntropyLoss` 内部会自动做 softmax，所以直接传 logits 即可。

在测试时，如果想看概率，需要手动做 softmax：

```python
probs = torch.softmax(logits, dim=1)
```

某个类别的 logit 值越大，对应的概率就越高，模型就越认为图片属于该类别。

---

**文档完毕。祝学习顺利！**