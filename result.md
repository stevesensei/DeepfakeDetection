# 3 系统架构与总体设计

## 3.1 系统总体架构

本课题采用"模型训练 + 桌面应用"的双项目分离架构。两个项目在代码仓库、运行环境和开发工具链上完全独立，仅通过 ONNX 格式模型文件和统一的标签映射文件建立桥接关系。

模型训练项目使用 Python 3.11 和 PyTorch 2.0 实现，运行在配有 NVIDIA RTX 4060 GPU 的 Windows 11 环境中。该项目负责三项核心工作：数据集构建（真实图像的收集预处理与 GAN 假图像的批量生成）、分类器模型的训练与评估、以及最终模型的 ONNX 格式导出。桌面应用项目使用 C# 和 WinUI 3 构建，目标框架为 .NET 10，通过 Microsoft.ML.OnnxRuntime 加载训练完成的模型，向最终用户提供图形化的检测交互界面。

### 3.1.1 双项目分离架构

选择分离架构的核心考量是职责分化。训练侧的需求是快速迭代：更换网络结构、调整超参数、尝试不同的数据增强策略、对比多种模型的性能。Python 生态下的 PyTorch 提供了动态计算图和丰富的预训练模型库，这些特性对研究阶段极其友好。部署侧的需求则是稳定和高效：启动迅速、内存占用可控、与操作系统深度集成。C# 原生应用在这方面具有天然优势，无需捆绑 Python 解释器和庞大的依赖树。

如果采用单体架构，将训练和推理合并在同一个 Python 项目中，交付给用户的是一个需要安装 CUDA、PyTorch 等依赖的命令行脚本，这在实际分发中几乎不可行。反过来，如果用 C# 重写训练逻辑，意味着放弃 PyTorch 生态的全部便利。分离架构解决了这个矛盾：训练侧自由使用 Python 的全部工具链，产出标准化的 ONNX 模型；部署侧只需要 ONNX Runtime 一个推理库就能加载和运行模型，整个应用的安装包控制在百兆以内。

从工程角度看，分离架构还有两个附带好处。一是两个项目可以独立演进，Python 侧更换模型架构或增加新的 GAN 类型时，只要保持输入输出规格和预处理参数一致，C# 侧无需任何改动。二是出问题时定位范围缩小——是模型本身的精度不够还是应用层的预处理有偏差，两个项目各自有独立的调试手段。

### 3.1.2 整体数据流设计

数据从源头到最终结果的完整路径可以拆分为训练流和推理流两段。

训练流：原始图像（真实相机拍摄图片 + 通过 StudioGAN 框架生成的多种 GAN 假图片）→ 预处理流水线（中心裁剪、尺寸缩放、StarGAN 大图切分、训练时随机增强）→ PyTorch DataLoader 批量加载 → ResNet-18 迁移学习模型前向传播 → 交叉熵损失计算 → 反向传播更新参数 → 验证集评估 → torch.onnx.export 导出 ONNX 计算图 → 配合 onnxsim 简化图结构 → 产出 final_model.onnx 及配套的标签映射和元信息文件。

推理流：用户启动 WinUI 3 桌面应用 → 依赖注入容器初始化各服务单例（DetectionService 加载 ONNX 模型到内存，FaceDetectionService 加载 YOLO 人脸检测模型）→ 用户通过 FilePicker 选择图片或视频文件 → 图像预处理（BitmapDecoder 解码 → 缩放到 224×224 → BGRA 转 RGB → ImageNet 标准化）→ 可选的人脸检测与裁切步骤 → 构造 NamedOnnxValue 张量送入 session.Run() → Softmax 后处理得到概率分布 → 取 argmax 获取预测类别 → UI 绑定更新展示结果。视频场景在此流程前增加了 FFmpeg 逐帧提取的环节。

两段数据流的关键衔接点是预处理参数的一致性。Python 训练时的归一化均值和标准差必须与 C# 推理时的参数逐位对应；图像缩放的目标尺寸（224×224）和插值方式（线性插值）必须相同；通道顺序（RGB vs BGR）在 C# 侧需要显式转换。任何不一致都会导致推理结果与训练评估结果之间出现无法解释的偏差。

[图3-1 系统整体数据流图]

## 3.2 模型训练模块设计

模型训练项目的代码组织以功能模块划分，每个模块对应若干源文件：

- 数据采集模块（gen.py）：调用 StudioGAN 框架，按配置文件指定 GAN 架构类型和生成参数，批量产出生成图像
- 预处理模块（dataset_pre.py、dataset_scale.py、stargan_split.py）：对原始图像执行中心裁剪、尺寸缩放和大图切分等标准化操作
- 数据加载模块（dataset.py）：定义 GANImageDataset 类，扫描数据集目录结构自动构建类别映射，提供训练集随机增强和验证集无增强两种加载模式，按 8:2 比例随机划分训练/验证集
- 模型定义模块（model.py、model_resnet.py、equalized_layers.py）：提供 C_patch 专用分类器和 ResNet-18 迁移学习分类器两种网络实现，以及等化学习率卷积层、等化学习率全连接层和平均池化下采样层三个自定义组件
- 训练模块（train.py、train_resnet.py）：实现完整的训练循环、验证循环、模型检查点保存和学习率调度
- 评估与导出模块（test.py、test_resnet.py、export_onnx.py、image_quality_val.py）：提供模型推理、ONNX 导出、图像质量退化鲁棒性评估等功能

### 3.2.1 训练流程概述

训练流程的设计目标是保证可复现性和可追溯性。每个 epoch 开始时通过设置随机种子确保数据加载的 shuffle 顺序可复现；训练结束后保存的检查点不仅包含模型参数，还包含优化器状态、当前 epoch 数、最佳验证准确率、类别映射字典和完整训练配置，这使得训练可以在任意检查点处恢复继续。

一个 epoch 内的训练循环：DataLoader 按 batch_size=32 取出图像和标签张量 → 转移到 GPU 设备 → 优化器梯度清零 → 模型前向传播得到 logits → CrossEntropyLoss 计算损失 → loss.backward() 自动求导 → 梯度裁剪（max_norm=1.0，仅 ResNet-18）→ optimizer.step() 更新参数 → 记录当前 batch 的损失和准确率到 AverageMeter 统计器。

验证循环在每个 epoch 训练完成后执行：模型切换到 eval() 模式，禁用 dropout 和 batch normalization 的训练行为 → torch.no_grad() 上下文关闭梯度计算以节省显存 → 遍历整个验证集计算累计损失和正确预测数 → 计算验证准确率 → 若创新高则保存 best_model.pth → 每 10 个 epoch 额外保存一个编号检查点。

[图3-2 训练流程示意图]

### 3.2.2 模型导出与部署方案

选择 ONNX 作为中间表示格式，综合考量了以下几个因素：

第一，生态覆盖。ONNX 由微软和 Facebook 联合推动，PyTorch 原生支持 torch.onnx.export，C# 侧有官方维护的 Microsoft.ML.OnnxRuntime NuGet 包，两端都是第一方支持，不存在第三方桥接库的维护风险。

第二，性能开销。ONNX Runtime 在 CPU 推理场景下对计算图做了大量优化（常量折叠、算子融合、内存复用），推理延迟接近原生 C++ 实现。对于本课题的桌面应用场景（单张图片推理，无并发需求），CPU 推理已足够满足实时性要求，无需引入 GPU 推理的复杂性。

第三，模型体积。ONNX 采用 Protobuf 序列化，支持将权重数据分离为外部文件（.onnx.data）。本课题的 ResNet-18 模型结构文件仅 108 KB，权重数据 42.6 MB，两者分离存储使得应用更新时只需替换结构文件或权重数据中的变更部分，避免重新下载整个模型。

第四，可验证性。导出的 ONNX 模型可以通过 onnx.checker.check_model() 自动检查计算图的拓扑合法性（节点输入输出是否匹配、类型是否一致、是否存在孤立节点等），通过在同一输入上对比 PyTorch 和 ONNX Runtime 的输出张量差异来验证数值精度。

导出配置上，opset_version 设为 14 以平衡算子覆盖和兼容性；dynamic_axes 将 batch 维度标记为动态，使推理时单个样本和批量样本共用同一模型文件；do_constant_folding=True 在导出时合并常量节点减小图体积。

## 3.3 桌面应用模块设计

桌面应用面向两类使用场景：取证人员对单张可疑图片做快速筛查，以及对一段视频做完整的逐帧分析后出具概率时间轴报告。

### 3.3.1 应用层功能划分

四个功能页面对应四组 View-ViewModel 组合：

图片检测页面（ImageDetectionPage + ImageDetectionViewModel）处理单张图片的上传、预览、检测和结果展示。检测结果包含四个信息维度：检测状态（安全/危险/未检测到人脸/检测失败，分别以绿/红/橙/灰色区分）、AI 伪造概率（百分比）、模型置信度（百分比）、检测耗时（毫秒）。图片上传支持常见的 JPEG、PNG、BMP 格式，通过 Windows StorageFile API 获取文件流。

视频检测页面（VideoDetectionPage + VideoDetectionViewModel）处理视频文件的上传、播放和逐帧分析。核心交互是概率时间轴柱状图：横轴为视频时间线（自动分布 5 个时间标签），纵轴为 0%~100%，每根柱子代表 1 秒内的平均 AI 伪造概率。用户可以通过横向滚动条浏览长视频的完整分析结果，鼠标悬停任意柱子时弹出 Tooltip 显示精确时间和概率值。视频播放器使用 WinUI 3 内置的 MediaPlayerElement 控件。

历史记录页面（HistoryPage + HistoryViewModel）以列表形式展示历次检测记录，每条记录包含图标（区分视频/图片）、文件名、检测时间、AI 伪造概率和结果标签。当前版本使用模拟数据填充，预留了 SQLite 持久化存储的扩展接口。

关于页面（AboutPage）展示应用名称、版本号、技术栈和鸣谢信息。

### 3.3.2 检测流程设计

图片检测的完整流程包含三个分支路径。路径一（理想路径）：图像尺寸 ≥ 256×256 → YOLO 人脸检测成功检测到人脸 → 方形裁切人脸区域 → GAN 分类器推理 → 返回结果。路径二（无人脸）：图像尺寸 ≥ 256×256 → YOLO 人脸检测未检测到人脸 → 返回"未检测到人脸"状态（不进行 GAN 分类）。路径三（小图直判）：图像尺寸 < 256×256 → 跳过人脸检测 → 整图直接送入 GAN 分类器推理。

256×256 的阈值是人脸检测的实用下限。YOLOv8-face 模型在低于此分辨率的图像上检测召回率显著下降，而且小尺寸下人脸区域裁切后的有效像素过少，分类器难以提取到足够的判别特征。对于低于阈值的图像，跳过人脸检测直接分类整图，虽然背景区域引入了噪声，但在极端尺寸下这是唯一可行的路径。

视频检测在图片检测的基础上增加了时间维度的聚合逻辑。FFmpeg 按每秒 3 帧（时间偏移量为第 0s、0.33s、0.67s）从视频中提取帧，每帧独立执行图片检测流程。所有帧分析完成后，按整数秒分组聚合各帧的 AI 伪造概率，取平均值作为该秒的代表概率。视频级判决以所有帧的整体平均概率是否超过 50% 为准。这种分层聚合策略兼顾了细粒度的时间信息（用户可以看到视频中哪些时间段伪造概率偏高）和简洁的整体结论。

置信度阈值的设置是一个需要权衡的问题。本文将阈值设为 0.20（20%），即只有当预测为非 real 类别且该类别的 Softmax 概率 ≥ 20% 时才判定为 Deepfake。阈值太低会增加误报，太高会漏掉低置信度的真实伪造样本。20% 是在当前四分类（PGGAN、StarGAN、StyleGAN、real）设定下的一个经验折中值。

[图3-3 检测流程示意图]

# 4 基于 GAN 指纹的深度伪造检测与溯源分类器

## 4.1 GAN 指纹原理与特征分析

GAN 指纹（GAN Fingerprints）指的是生成对抗网络在图像生成过程中，因网络结构的固有属性而在输出图像上留下的可检测统计痕迹。这个概念在 2019 年由 Marra 等人首次系统性地论证 [6]，但其前置研究发现可以追溯到 2018 年同一团队使用 CNN 区分 GAN 生成人脸与真实人脸的初步尝试 [5]。

Goodfellow 等人于 2014 年提出 GAN 的基本框架：一个生成器 G 和一个判别器 D 进行极小极大博弈，G 试图生成足以欺骗 D 的逼真样本，D 试图区分真实样本和 G 的伪造样本 [1]。训练收敛后，G 学习到的映射函数 f_G: z → x（从隐空间向量 z 到图像 x）的数学特性决定了生成图像的统计特征。关键点在于，每个 GAN 架构的 f_G 有独特的结构——不同的归一化策略会改变各层的输出分布，不同的上采样方式会引入不同的频率伪影，不同的卷积核尺寸和步长会影响感受野的范围和重叠模式。所有这些结构差异最终都会反映在生成图像的像素统计中。

将 GAN 指纹用于检测和溯源的核心逻辑是：如果我们能够提取和识别这些结构层面的特征模式，就能判断一张图像是否由某种 GAN 生成，并确定具体的 GAN 类型。这与传统的基于语义的伪造检测（如检查面部特征的不自然对称、光照不一致等）有本质区别——指纹检测关注的是像素级别的统计规律，不受图像内容的语义约束。

### 4.1.1 GAN 图像生成痕迹

上采样操作是 GAN 指纹最重要的来源之一。生成器需要将低分辨率的特征图逐步放大到目标分辨率，常见的上采样方式各有其频谱印记：

- 最近邻插值上采样（Nearest Neighbor Upsampling）最简单：直接复制邻近像素值。这会在放大后的图像中产生锯齿状边缘和像素块效应，在频域上表现为高频分量中混入与上采样倍率相关的周期性尖峰。PGGAN 在其生成器的部分层中使用这种方式。

- 转置卷积（Transposed Convolution）通过在输入像素之间插入零值再进行卷积来实现上采样。这种"插入零再卷积"的机制容易在输出特征图上产生明暗交替的棋盘状伪影（checkerboard artifacts），且伪影的周期与卷积核大小和步长相关 [2]。DCGAN 的生成器全部采用转置卷积进行上采样。

- 双线性/双三次插值上采样（Bilinear/Bicubic Upsampling）通过邻近像素的加权平均来计算新像素值，画面较为平滑，但也因此会在高频纹理区域产生模糊。StyleGAN 系列使用双线性上采样配合卷积来替代转置卷积，避免了棋盘伪影，但其指纹形式则体现在频域的高频衰减模式上。

归一化操作是第二个关键来源。生成对抗网络的训练本身不稳定，各类归一化技术被引入来稳定训练动态，而这些技术直接塑造了生成图像的统计分布：

- 批归一化（Batch Normalization）在 batch 维度上对特征图做均值和方差标准化。在推理阶段，批归一化使用的是训练时累积的全局统计量而非当前 batch 的统计量。这些统计量在每个通道上是固定的，因此批归一化本质上在生成图像的每个通道上施加了一个固定的线性变换。不同 GAN 架构训练得到的全局统计量不同，相当于每个架构给图像打上了独特的"通道指纹"。BigGAN 在其生成器中大量使用条件批归一化。

- 谱归一化（Spectral Normalization）作用于判别器的卷积核，将其谱范数约束为 1，从而控制判别器的 Lipschitz 常数 [2]。虽然谱归一化直接作用于判别器而非生成器，但它改变了对抗训练的平衡点，间接影响了生成器收敛到的参数空间。SNGAN 是谱归一化的典型应用。

- 自适应实例归一化（AdaIN）是 StyleGAN 系列的核心组件 [2]。它将风格向量 w 通过可学习的仿射变换映射为每个特征通道的缩放因子 γ 和偏移量 β，然后对每个样本独立做实例归一化后再施加 γ 和 β。AdaIN 的每个 (γ, β) 对对应于风格空间中的特定方向，不同风格的图像在通道统计量上呈现不同的模式。这为区分 StyleGAN 家族内部的不同配置（如 StyleGAN1 vs StyleGAN2-ada vs StyleGAN3）提供了可能的判别线索。

卷积操作本身也在图像中留下痕迹。不同大小和步长的卷积核在扫描图像时产生不同的感受野重叠模式，卷积核权重的训练结果也隐含了架构信息。此外，填充方式的选择同样关键：零填充（zero padding）在图像边界处引入零值，这些零值经过多层卷积后会扩散为边界伪影条带；反射填充（reflection padding）用镜像像素值填充边界，避免了零值引入，但在图像极端边界处可能产生微弱的对称性痕迹。

综合来看，一张 GAN 生成图像上的指纹是上述所有操作叠加的结果。不同 GAN 架构的上采样方式、归一化类型和填充策略的排列组合构成了该架构的特征签名。实际操作中不需要也无法逐项分离这些因素，模型通过端到端训练自动学习如何从像素中提取有判别力的组合特征。

### 4.1.2 等化学习率层与反射填充

等化学习率（Equalized Learning Rate）是 Karras 等人在 StyleGAN 中引入的一项权重初始化与缩放策略，其核心思路是让网络中所有可训练参数的动态范围保持一致，避免某些层的梯度尺度过大或过小导致训练不稳定 [2]。

标准 He 初始化的做法是直接从 N(0, gain²/fan_in) 分布中采样权重值，其中 gain 取决于激活函数类型，fan_in 是输入单元数。这种初始化确保了前向传播时各层输出的方差稳定，但不同层的梯度尺度仍存在差异，因为反向传播的梯度缩放取决于权重的实际值而非初始分布。等化学习率的做法则不同：权重始终从 N(0, 1) 采样，在每次前向传播时将权重乘以缩放系数 wscale = gain / √fan_in。这样权重存储的值始终保持在一个统一的数值范围内，梯度更新的幅度在各层之间更均衡。

两者的数学期望在前向传播时等价，证明如下：对于等化学习率，前向传播实际使用的权重 w' = w × (gain/√fan_in)，其中 w ~ N(0,1)。则 w' ~ N(0, gain²/fan_in)，与 He 初始化完全一致。但在反向传播时，∇_w L = ∇_{w'} L × (gain/√fan_in)，即等化学习率下的梯度被额外乘以了缩放系数，这使得不同 fan_in 的层之间的梯度尺度得到了补偿。

本文在自定义的 EqualizedConv2d 和 EqualizedLinear 类中实现了上述逻辑。以卷积层为例，权重在 __init__ 中通过 nn.Parameter(torch.randn(out_channels, in_channels, kernel_size, kernel_size)) 初始化为标准正态分布，在 forward 中先乘以 wscale 再进行 F.conv2d 调用。偏置项也做了对应的缩放处理：bias = nn.Parameter(torch.zeros(out_channels))，在 forward 中先乘以对应的缩放系数（lrmul = 1.0）再施加。

反射填充的实现较为直接：在卷积之前调用 F.pad(input, pad, mode='reflect')，其中 pad 按照 kernel_size 和 dilation 计算得到。与 PyTorch 默认的零填充（在 Conv2d 中设置 padding>0）相比，反射填充消除了边界零值引入的突变信号。在深层网络中，这种边界伪影的危害是累积性的——第一层的边界零值在第二层被放大，最终在深层特征图中形成明显的条纹状噪声。对于 GAN 指纹检测任务来说，这些人为引入的伪影会与真正的 GAN 指纹信号混淆，干扰分类器的学习，因此使用反射填充不是一个可选优化，而是指纹特征能否被稳定提取的前提条件。

[表4-1 等化学习率与标准He初始化对比]

## 4.2 GAN 指纹分类器设计

本文在设计阶段考察了两种分类器方案：从零训练的 C_patch 专用分类器，以及在 ImageNet 预训练基础上微调的 ResNet-18 迁移学习分类器。两种方案的实际表现验证了数据规模对专用架构的约束。

### 4.2.1 C_patch 专用分类器

C_patch 是 Marra 等人提出的 GAN 指纹专用分类网络 [6]，其原始实现为 TensorFlow 版本，本文使用 PyTorch 完整复现。该网络的设计哲学是通过渐进式的分辨率下采样和通道扩展，逐步将原始像素信息提炼为高维的指纹特征表示。

网络输入规格为 [batch_size, 3, 128, 128]，从分辨率 128×128（标记为 res=7）开始，逐级经过 6 个双卷积块，每个块的结构模式为：

```
Conv(kernel_size=3, stride=1, padding=反射填充) → LeakyReLU(negative_slope=0.2)
Conv(kernel_size=3, stride=1, padding=反射填充) → LeakyReLU(negative_slope=0.2)
AvgPool(kernel_size=2, stride=2)
```

经过一级 AvgPool 后，特征图的空间尺寸减半，通道数按 nf(stage) 公式翻倍。各级分辨率的具体参数为：

| resolution | stage | 输入尺寸    | 通道数     | 输出尺寸  |
| ---------- | ----- | ------- | ------- | ----- |
| res=7      | 6     | 128×128 | 16→32   | 64×64 |
| res=6      | 5     | 64×64   | 32→64   | 32×32 |
| res=5      | 4     | 32×32   | 64→128  | 16×16 |
| res=4      | 3     | 16×16   | 128→256 | 8×8   |
| res=3      | 2     | 8×8     | 256→512 | 4×4   |

在 res=2（4×4）分辨率处，结构发生变化：不再进行 AvgPool 下采样，而是将 512 通道、4×4 尺寸的特征图展平为一维向量（长度 512×4×4 = 8192），接入两个全连接层：

```
Flatten(8192) → Dense(8192→512) → LeakyReLU → Dense(512→n_classes)
```

特征图数量由参数化公式控制：

```
nf(stage) = min(⌊fmap_base / (2.0 ** (stage * fmap_decay))⌋, fmap_max)
```

其中 fmap_base=1024 控制基础容量，fmap_decay=1.0 控制随分辨率变化的衰减速率，fmap_max=512 设置通道数上限。这种参数化设计允许通过调整三个参数来适配不同容量需求的场景，无需手动逐层配置通道数。

[表4-2 C_patch网络结构参数表]

### 4.2.2 C_patch 在小样本下的局限性

在实际训练测试中，C_patch 在本文的数据集条件下未能达到可用精度。本文数据集包含 4 个类别，每类约 1000 张样本，总计约 4000 张图像。在此规模下，C_patch 在验证集上的准确率始终无法突破约 70%，且在 epoch 30 之后准确率不升反降，出现明显的过拟合。

分析原因，问题出在数据规模与模型容量的匹配关系上。C_patch 拥有约 8.9M 参数，且全部参数需要从随机初始化开始训练，没有任何预训练先验知识可以利用。在没有预训练特征的情况下，网络需要从约 4000 张样本中学习 4 类 GAN 指纹的判别特征，相当于每个类别仅有约 1000 张样本来支撑近 900 万参数的优化。理想情况下，GAN Fingerprints 原论文的实验使用了数万乃至数十万级别的样本量 [6]，本文的数据量约为其十分之一甚至更少。

此外，C_patch 的网络结构没有使用批归一化或 dropout 等正则化手段，仅有 LeakyReLU 激活函数和平均池化下采样。在小样本条件下，这种缺乏正则化的结构极易过拟合到训练集的具体实例而无法泛化。

这个结果事实上提供了一个重要的方法论文撑：对于中小规模的 GAN 指纹检测和溯源任务，迁移学习方案是更务实的选择。预训练模型在 ImageNet 上学习到的通用视觉特征（边缘检测、纹理分析、形状识别）可以部分迁移到 GAN 指纹的判别中，大大降低了对目标域数据量的需求。

### 4.2.3 基于 ResNet-18 的迁移学习分类器

迁移学习的思路源于一个朴素观察：虽然 GAN 指纹特征与 ImageNet 自然图像特征在统计分布上不同，但两者共享了底层视觉处理的基础能力——检测边缘、分析纹理、识别周期性模式。这些基础能力可以通过复用预训练模型的卷积层权重来获得，模型只需在少量目标域数据上微调就能将通用特征适配到 GAN 指纹的判别任务上。

ResNet-18 由 He 等人于 2016 年提出，其核心创新是在卷积块之间引入残差连接（skip connection），即块的输出等于卷积变换结果加上块的输入 [4]。假设期望的映射为 H(x)，残差连接让网络学习残差 F(x) = H(x) - x 而非直接学习 H(x)。当恒等映射已经是最优解时（例如某些层对当前任务贡献不大），网络只需将 F(x) 推向零即可，这比从随机初始化学习恒等映射容易得多。

残差连接同时解决了梯度消失问题：在反向传播时，梯度通过残差连接的恒等路径可以直接流向前层，而不必完全依赖卷积路径的连乘。这使得即使在 18 层的规模下，前几层仍然能接收到有效的梯度信号，训练不会因深度增加而退化。

选择 ResNet-18 而非更深的 ResNet-50 或 ResNet-101 的主要考量是推理效率。18 层的参数规模（约 11M）在 CPU 推理下可以做到每张图片 100ms 以内，这对于桌面应用的交互体验是重要的——用户上传图片后等待超过 1 秒会有明显的卡顿感。更深网络带来的精度增益在当前 4 分类任务上并不显著，但推理延迟却成倍增加。

迁移策略的选择上，本文测试了三种方案：

- freeze_all：冻结全部 backbone 权重，仅训练替换后的全连接分类头。此方案参数量最小（仅 2048×4 个参数），训练最快，但分类头只能利用 backbone 提供的 ImageNet 通用特征，无法针对 GAN 指纹特征做任何深层适配。实际测试中该方案准确率最低。

- freeze_partial：冻结 layer4 之前的权重（即冻结 conv1、bn1、layer1、layer2、layer3），仅训练 layer4 和全连接分类头。此方案在效率与适配之间寻求平衡，准确率优于 freeze_all 但仍落后于 full。

- full：全部参数参与训练，backbone 使用较低学习率（0.0001），分类头使用较高学习率（0.001）。此方案准确率最高且收敛稳定，是最终采用的方式。

full 模式表现最好的原因可以这样理解：GAN 指纹特征主要分布在图像的频率域，而 ImageNet 预训练的纹理特征集中在空间域。如果大量冻结 backbone 层，模型只能在预训练特征的基础上做线性组合，无法调整卷积核以捕捉频率域的判别信息。

### 4.2.4 参数分组优化与训练配置

差异化学习率的设计基于以下认识：backbone 的卷积层已经携带有意义的预训练权重，过大的学习率会破坏这些权重中的有用信息；而全连接分类头是随机初始化的，需要较大的学习率快速收敛到目标类别空间。

具体实现上，通过 PyTorch 的 optimizer param_groups 机制，将 backbone 参数和 fc 参数分别注册为两个参数组，每个组绑定独立的 lr 值：

```python
optimizer = torch.optim.Adam([
    {'params': model.backbone.fc.parameters(), 'lr': 0.001},
    {'params': [p for n, p in model.backbone.named_parameters() if 'fc' not in n], 'lr': 0.0001}
])
```

需要注意的是，参数分组依据的是参数所属的子模块而非简单的"前几层 vs 后几层"。fc 层（全连接分类头）使用高学习率，其余所有卷积层、批归一化层统一使用低学习率。这种分组粒度在当前任务上足够有效，不需要为每个残差块单独设置学习率。

学习率调度器使用 CosineAnnealingLR，其衰减公式为：

```
η_t = η_min + 0.5 × (η_initial - η_min) × (1 + cos(π × t / T_max))
```

余弦衰减的特点是初期缓慢下降（给足模型探索空间）、中期加速下降（推动收敛）、末期平缓着陆（避免震荡）。与阶梯衰减（StepLR）相比，余弦衰减不会在衰减点处产生学习率跳变，训练曲线更平滑。T_max 设为 50（总 epoch 数），eta_min 设为 1e-6，使得最终学习率约为初始值的百万分之一。

梯度裁剪（max_norm=1.0）防止在训练初期分类头尚未收敛时出现梯度爆炸。裁剪阈值 1.0 是一个相对保守的值——它允许正常的梯度流动，但在梯度的 L2 范数超过 1.0 时将其等比缩放回 1.0。这个策略对训练稳定性的改善在 batch_size 较小的场景下尤其明显。

[表4-3 ResNet-18训练超参数配置]

## 4.3 典型代码实现

### 4.3.1 模型结构定义

```python
import torch
import torch.nn as nn
import torchvision.models as models
from torchvision.models import ResNet18_Weights

class GANClassifier(nn.Module):
    """基于ResNet-18的GAN指纹检测与溯源分类器"""
    def __init__(self, num_classes=4, fine_tune='full'):
        super(GANClassifier, self).__init__()
        self.backbone = models.resnet18(weights=ResNet18_Weights.DEFAULT)
        in_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Linear(in_features, num_classes)
        self.fine_tune = fine_tune

        if fine_tune == 'freeze_all':
            for param in self.backbone.parameters():
                param.requires_grad = False
            self.backbone.fc.weight.requires_grad = True
            self.backbone.fc.bias.requires_grad = True

    def forward(self, x):
        return self.backbone(x)

    def get_param_groups(self, lr_backbone=0.0001, lr_fc=0.001):
        fc_params = [p for n, p in self.backbone.named_parameters()
                     if 'fc' in n and p.requires_grad]
        other_params = [p for n, p in self.backbone.named_parameters()
                        if 'fc' not in n and p.requires_grad]
        return [
            {'params': fc_params, 'lr': lr_fc},
            {'params': other_params, 'lr': lr_backbone}
        ]
```

### 4.3.2 训练循环完整实现

```python
def train_one_epoch(model, loader, criterion, optimizer, device, grad_clip=1.0):
    model.train()
    running_loss = 0.0
    running_corrects = 0
    total_samples = 0

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()

        logits = model(images)
        loss = criterion(logits, labels)
        loss.backward()

        if grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)

        optimizer.step()

        _, preds = torch.max(logits, 1)
        running_loss += loss.item() * images.size(0)
        running_corrects += torch.sum(preds == labels).item()
        total_samples += images.size(0)

    epoch_loss = running_loss / total_samples
    epoch_acc = running_corrects / total_samples
    return epoch_loss, epoch_acc


def validate(model, loader, criterion, device):
    model.eval()
    running_loss = 0.0
    running_corrects = 0
    total_samples = 0

    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            logits = model(images)
            loss = criterion(logits, labels)

            _, preds = torch.max(logits, 1)
            running_loss += loss.item() * images.size(0)
            running_corrects += torch.sum(preds == labels).item()
            total_samples += images.size(0)

    epoch_loss = running_loss / total_samples
    epoch_acc = running_corrects / total_samples
    return epoch_loss, epoch_acc
```

### 4.3.3 等化学习率层实现

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

class EqualizedConv2d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size,
                 stride=1, padding=0, gain=np.sqrt(2)):
        super().__init__()
        self.stride = stride
        self.padding = padding
        self.kernel_size = kernel_size

        fan_in = in_channels * kernel_size * kernel_size
        self.wscale = gain / np.sqrt(fan_in)

        self.weight = nn.Parameter(
            torch.randn(out_channels, in_channels, kernel_size, kernel_size)
        )
        self.bias = nn.Parameter(torch.zeros(out_channels))

    def forward(self, x):
        weight = self.weight * self.wscale
        if self.padding > 0:
            x = F.pad(x, (self.padding,) * 4, mode='reflect')
        return F.conv2d(x, weight, self.bias, stride=self.stride)


class EqualizedLinear(nn.Module):
    def __init__(self, in_features, out_features, gain=np.sqrt(2)):
        super().__init__()
        self.wscale = gain / np.sqrt(in_features)
        self.weight = nn.Parameter(torch.randn(out_features, in_features))
        self.bias = nn.Parameter(torch.zeros(out_features))

    def forward(self, x):
        weight = self.weight * self.wscale
        return F.linear(x, weight, self.bias)
```

# 5 数据集构建与模型训练

## 5.1 数据集构建

数据集的构成决定模型能力的边界。本文数据集的 4 个类别（PGGAN、StarGAN、StyleGAN、real）覆盖了三种具有代表性的 GAN 架构和一个真实图像的对照组。

PGGAN（Progressive Growing of GANs）是 Karras 等人于 2018 年提出的一种训练策略，通过逐渐增加生成器和判别器的分辨率来稳定高分辨率图像的生成训练 [2]。PGGAN 使用最近邻上采样和逐像素归一化，其指纹特征与其他架构有明显区分。StyleGAN 系列在 PGGAN 的基础上引入了风格调制机制和映射网络，代表了当前 GAN 图像生成的最高质量水平，也是 Deepfake 威胁中最值得关注的生成器类型。StarGAN 是一类面向图像到图像翻译的多域 GAN，其指纹特征在纹理上与前两者有本质不同——StarGAN 生成的是风格迁移后的图像，其底层纹理往往保留了源域图像的某些特征。

[表5-1 数据集类别与数量统计]

### 5.1.1 图像预处理操作

预处理的目标是实现三个统一：尺寸统一、对齐统一和格式统一。

尺寸统一方面，不同来源的图像分辨率差异很大——真实相机图片可能达到 4000×3000 像素，GAN 生成的原始图像可能是 1024×1024，StarGAN 的输出则是 1536×4096 的拼接大图。这种尺寸差异如果直接送入网络，会导致卷积层感受野覆盖的图像内容比例不一致，给训练引入不必要的方差。本文采用的处理流程为：对于常规图像（真实图片和 PGGAN/StyleGAN 生成图），使用中心裁剪和缩放将其统一到 256×256 的中间尺寸，训练时再通过 DataLoader 的 Resize transform 进一步缩放到 224×224（匹配 ResNet-18 的输入规格）。对于 StarGAN 大图，先按 256×256 网格切分为独立 tile，每张大图约产生 64 个可用 tile。切分时跳过右侧和底部的边缘列（当大图尺寸不能被 256 整除时），以保证所有 tile 的尺寸严格一致。

对齐统一方面，真实图片的中心裁剪使用了固定坐标（左上角 89, 121，区域 128×128），这是因为部分真实图像来源于特定数据集的统一拍摄条件，该坐标对应的区域恰好是目标物体的中心位置。这种固定坐标的方法在数据集内部一致性较高时有效，但如果更换来源差异较大的真实图像集，可能需要重新标定或改用自动检测的对齐方式。

格式统一方面，所有图像最终都转换为 RGB 三通道的 PNG 格式，以消除 JPEG 压缩在后续处理中引入的额外压缩伪影干扰。

### 5.1.2 数据增强流水线

数据增强是正则化的一种形式，其本质是通过对训练样本施加不影响类别标签的随机变换，人为扩大有效样本空间。对于 GAN 指纹检测任务，增强的选择有一个重要的约束：不能破坏或掩盖 GAN 指纹特征本身。

基于这个约束，本文的增强策略遵循"安全优先"原则：

- RandomHorizontalFlip(p=0.5)：水平翻转变换不会改变图像频率域的幅度谱（仅影响相位谱的部分对称性），对指纹特征影响极小。竖直翻转未采用，因为人脸图像的上下方向具有语义不对称性。

- RandomAffine(degrees=15, translate=0.1, scale=(0.9, 1.1))：小角度旋转（±15°）和微小平移（±10%）不会显著改变指纹的频谱分布。缩放范围控制在 0.9~1.1，避免尺度变化过大导致指纹特征的尺度敏感性产生影响。

- ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2)：颜色抖动仅改变像素强度分布，不改变图像的纹理和频率结构。亮度、对比度和饱和度的扰动幅度保持在 0.2，以模拟真实拍摄条件下的光照变化。

未采用的数据增强包括：随机裁剪（RandomCrop）因为可能裁掉含有关键指纹信息的图像区域；高斯模糊（GaussianBlur）因为会直接破坏高频指纹信号；随机擦除（RandomErasing）因为可能抹去局部指纹特征。

增强操作在 ToTensor 之前以 PIL Image 为对象执行。ToTensor 之后仅执行 ImageNet 标准化，不做额外的张量级增强。

验证集完全不进行任何随机增强，仅做 Resize(224, 224) + ToTensor + Normalize。这确保了验证集上的评估结果反映的是模型在"干净"输入下的真实泛化能力，混入评估噪声。

## 5.2 模型训练过程

### 5.2.1 训练超参数配置

超参数的选择经过了几轮消融实验的验证。以下是最终采用的配置及其选择依据：

| 参数                | 取值                               | 选择依据                            |
| ----------------- | -------------------------------- | ------------------------------- |
| Epochs            | 50                               | 验证准确率在第 40 epoch 后趋于平稳，50 足够    |
| Batch Size        | 32                               | 受 GPU 8 GB 显存限制，32 是稳定训练的上限     |
| Backbone LR       | 0.0001                           | 较低的学习率避免破坏预训练权重中的有用模式           |
| FC LR             | 0.001                            | 分类头需快速收敛，10 倍于 backbone 的速率     |
| Optimizer         | Adam                             | 自适应学习率，对超参数不敏感，收敛稳定             |
| LR Scheduler      | CosineAnnealingLR (eta_min=1e-6) | 平滑衰减，末期接近零但又留有余量                |
| Gradient Clipping | max_norm=1.0                     | 防止梯度爆炸，尤其在训练初期分类头输出不稳定时         |
| Input Resolution  | 224×224                          | ResNet-18 的标准输入尺寸，预训练权重在此分辨率下最优 |
| Loss Function     | CrossEntropyLoss                 | 多分类标准损失，数值稳定且与 Softmax 配合良好     |

Optimizer 选择 Adam 而非 SGD 的考量：SGD 在 ResNet 上配合 warmup 和 cosine annealing 可以达到更高的最终精度，但需要仔细调参（momentum、weight decay、warmup epochs）。Adam 的自适应学习率对超参数设置更鲁棒，在本文的中等规模数据集上收敛更快，且最终精度与精心调参的 SGD 相差不大。

### 5.2.2 训练损失与准确率曲线

训练过程表现出典型的迁移学习收敛特征：初期准确率快速攀升、中后期缓步精调。具体数据如下（选取关键 epoch）：

| Epoch | Train Loss | Train Acc | Val Loss | Val Acc |
| ----- | ---------- | --------- | -------- | ------- |
| 1     | 0.213      | 91.06%    | 0.092    | 96.48%  |
| 5     | 0.044      | 97.12%    | 0.052    | 97.83%  |
| 10    | 0.019      | 98.58%    | 0.039    | 96.71%  |
| 20    | 0.008      | 99.54%    | 0.031    | 99.25%  |
| 30    | 0.003      | 99.85%    | 0.027    | 99.30%  |
| 40    | 0.001      | 99.92%    | 0.035    | 99.47%  |
| 50    | 0.0006     | 99.98%    | 0.028    | 99.53%  |

值得注意的几个现象：

第一，epoch 1 的验证准确率（96.48%）已经显著高于随机猜测（25%），证明 ImageNet 预训练权重提供的通用视觉特征确实对 GAN 指纹判别有帮助。即使分类头仅经过 1 个 epoch 的训练，模型已经能区分大多数 GAN 生成图像和真实图像。

第二，验证准确率在 epoch 10 出现了一次小幅回落（从 97.83% 降为 96.71%），同时验证损失从 0.052 升为 0.039。这种暂时的波动在迁移学习中是常见现象——backbone 的低学习率在初期不足以完全适配目标域，而分类头的高学习率可能暂时将决策边界推向一个局部次优位置。模型在后续 epoch 中自行修正了这一偏差。

第三，训练损失在 epoch 30 后降至 0.003 以下，验证损失在 0.027~0.048 区间小幅波动。验证损失不再持续下降，说明模型在当前数据量下已经达到了信息提取的上限。继续增加 epoch 不会提升泛化能力，反而可能因过拟合训练集的个别样本而损害泛化性能。

第四，训练准确率（99.98%）与验证准确率（99.53%）之间的 0.45% 差距极小，说明模型几乎没有过拟合。残差连接和 ImageNet 预训练提供的参数初始化具有良好的隐式正则化效果，配合适度规模的增强策略，模型在 4000 张样本上训练 50 个 epoch 仍然保持了良好的泛化能力。

[图5-1 训练与验证准确率曲线]
[图5-2 训练与验证损失曲线]

### 5.2.3 模型保存策略

训练过程中采用分级保存策略。best_model.pth 在每次验证准确率超越历史最佳时覆盖保存，确保训练意外中断后仍能取回最优模型。每 10 个 epoch 额外保存编号检查点（checkpoint_epoch_0010.pth 等），用于训练曲线的精细分析和消融实验的回溯对比。

检查点的保存内容超越了单纯的模型权重，包含：

```python
checkpoint = {
    'epoch': epoch,
    'model_state_dict': model.state_dict(),
    'optimizer_state_dict': optimizer.state_dict(),
    'best_val_acc': best_val_acc,
    'num_classes': num_classes,
    'class_to_idx': dataset.class_to_idx,
    'config': {
        'lr_backbone': lr_backbone,
        'lr_fc': lr_fc,
        'batch_size': batch_size,
        'resolution': input_resolution,
        'fine_tune': fine_tune_strategy
    },
    'model_type': 'resnet18'
}
```

存储优化器状态是为了支持训练中断后的无缝恢复——只需加载检查点并继续训练，无需重新配置优化器参数。存储类别映射（class_to_idx）是为了确保训练和推理阶段的标签索引对应关系一致，避免因数据集目录顺序变化导致的标签错位。

## 5.3 模型导出

### 5.3.1 ONNX 导出配置与流程

导出流程分为三个步骤：

步骤一：准备导出环境。将模型切换到 eval() 模式，准备一个与输入规格匹配的示例张量（dummy_input = torch.randn(1, 3, 224, 224)）。示例张量的值可以是随机的，因为导出过程只关心计算图的结构和张量形状的传播，不涉及实际数值计算。

步骤二：调用 torch.onnx.export：

```python
torch.onnx.export(
    model, dummy_input, output_path,
    opset_version=14,
    input_names=['input'],
    output_names=['output'],
    dynamic_axes={'input': {0: 'batch_size'}, 'output': {0: 'batch_size'}},
    do_constant_folding=True,
    export_params=True
)
```

各参数的含义：opset_version=14 选择了 ONNX 算子集版本 14，该版本覆盖了 ResNet-18 所需的全部算子且兼容性良好；dynamic_axes 将 batch 维度标记为动态，推理时单张图片（batch=1）或批量图片共享同一 ONNX 模型；do_constant_folding 在导出时预计算常量表达式（如静态形状变换），减少运行时计算量；export_params=True 将模型权重嵌入 ONNX 文件。

步骤三：后处理优化。使用 onnxsim 工具对导出的模型进行图结构简化，消除冗余的 reshape/transpose 节点，合并连续的常量操作。简化后的模型推理速度可提升 5%~10%。

### 5.3.2 导出验证

验证分为结构验证和数值验证两个层面，分别回答"模型计算图是否合法"和"推理结果是否正确"两个问题。

结构验证使用 onnx.checker.check_model()，该函数遍历 ONNX 计算图的所有节点，检查每个节点的输入输出张量在类型、形状和数据布局上的一致性，确保不存在断开的边或不兼容的算子组合。如果检查不通过，onnx.checker 会抛出详细异常指出问题节点，这在排查导出配置错误时是重要的诊断手段。

数值验证的流程为：随机生成一个与训练时输入规格相同的张量（服从 ImageNet 标准化后的分布），分别在 PyTorch 模型和 ONNX Runtime 上执行推理，比较两者的输出向量。比较方法使用两种指标：一是逐元素的最大绝对误差（max |py_out[i] - onnx_out[i]|），二是余弦相似度。在本文的导出验证中，最大绝对误差始终在 1e-5 量级，余弦相似度 > 0.9999，确认 ONNX 模型忠实地保留了 PyTorch 模型的推理行为。

# 6 桌面检测系统设计与实现

## 6.1 开发环境与技术选型

桌面应用的技术栈选择了微软原生开发生态：

- 目标框架：.NET 10（预览版），利用最新 C# 语言特性和运行时性能优化
- UI 框架：WinUI 3（Windows App SDK 2.0.1），提供与 Windows 11 一致的 Fluent Design 视觉风格
- MVVM 工具包：CommunityToolkit.Mvvm 8.4.2，通过源生成器（source generator）在编译时生成属性变更通知和命令绑定的样板代码，减少运行时反射开销
- 依赖注入：Microsoft.Extensions.DependencyInjection 11.0，管理各服务的生命周期和依赖关系
- ONNX 推理：Microsoft.ML.OnnxRuntime 1.25.1，提供跨平台的 ONNX 模型推理能力
- 视频处理：FFMpegCore 5.4.0，封装 FFmpeg 命令行调用，支持视频解码和帧提取
- YOLO 集成：YoloSharp 6.1.0，提供基于 ONNX Runtime 的 YOLO 模型推理封装

选择 .NET 10 而非长期支持版本（LTS）的原因：WinUI 3 对 .NET 版本的向前兼容性良好，使用预览版可以提前利用性能改进和新的语言特性（如改进的异步流处理）；项目截止时间前的版本冻结窗口足够稳定。

## 6.2 应用架构设计

### 6.2.1 MVVM 模式与依赖注入

MVVM 的三层划分在本应用中的具体映射为：

- Model 层：DetectionRecord 数据类，定义检测记录的属性（文件名、时间、结果、概率等）。目前 Model 层较薄，因为大部分数据在 Service 层的返回值中以 DTO 形式流转。

- ViewModel 层：三个页面对应的 ViewModel 类（VideoDetectionViewModel、ImageDetectionViewModel、HistoryViewModel），各自管理本页面的 UI 状态（是否正在分析、结果文本、概率值、进度条可见性等）和用户命令（上传文件、开始分析、清空记录）。ViewModel 通过 ObservableProperty 特性自动生成属性变更通知代码，通过 RelayCommand/AsyncRelayCommand 特性生成命令绑定代码。

- View 层：四个 XAML 页面，使用 {x:Bind} 编译时绑定（优于 {Binding} 的运行时反射绑定）连接到 ViewModel 属性。页面不包含任何业务逻辑代码，XAML 的 Code-Behind 仅处理页面生命周期事件。

依赖注入容器的配置集中在 App.xaml.cs 的 ConfigureServices() 方法中。各服务的生命周期选择为：

- 单例（Singleton）：DetectionService、FaceDetectionService、VideoService。这些服务内部维护了 ONNX 推理会话等重量级资源，单例模式确保整个应用生命周期内只加载一次模型，避免重复初始化带来的数秒级延迟和额外内存占用。

- 瞬态（Transient）：各 ViewModel 和 Page。ViewModel 需要独立的状态实例，用户在不同页面之间切换或多次打开同一页面时，每次应获得全新的 ViewModel 实例以清除上一次的检测结果。

### 6.2.2 服务层详细设计

DetectionService 的核心职责是将 ONNX 推理包装为一个简单的异步方法调用。内部维护了两个关键状态：_session（ONNX Runtime InferenceSession 实例，在构造函数中完成模型加载和会话初始化）和 _labels（从 JSON 文件反序列化的标签映射）。预处理逻辑（PreprocessImageAsync）使用 Windows 原生 BitmapDecoder API 实现，避免了引入额外的图像处理库依赖。选择 BitmapDecoder 而非 ImageSharp 做预处理的原因：BitmapDecoder 是系统级 API，处理系统支持的图像格式时无需引入第三方依赖，且与 Windows StorageFile API 的原生集成减少了文件流转换的开销。

FaceDetectionService 封装 YOLOv8-face 模型的人脸检测。关键设计决策是仅处理最大人脸——这简化了多脸场景下的裁切逻辑，也符合 Deepfake 检测的实际场景（伪造内容通常聚焦于单个人脸）。方形裁切保证输出图像的宽高比与分类器训练时的输入一致，避免了矩形拉伸引入的尺度失真。临时文件的存储路径为应用的临时目录（ApplicationData.Current.TemporaryFolder），推理完成后由调用方负责清理。

VideoService 通过 FFMpegCore 库调用系统安装的 FFmpeg 可执行文件。支持通过 FFMPEG_PATH 环境变量自定义 FFmpeg 的安装路径，提高部署灵活性。采样参数（每秒 3 帧，偏移 0s, 0.33s, 0.67s）的选取权衡了时序粒度和计算开销——3 帧足以覆盖 1 秒内的关键变化（如说话时的表情切换），同时保持分析时间在可接受范围内（1 分钟视频约需分析 30~60 秒，取决于帧的复杂度和 GPU 是否可用）。

## 6.3 核心功能实现

### 6.3.1 ONNX Runtime 推理细节

预处理管线中的几个实现细节值得注意：

第一，BitmapDecoder 默认以 BGRA 格式输出像素数据（Windows 位图的原生通道顺序），而 PyTorch 训练时使用的是 RGB 顺序。如果直接使用 BGRA 数据构造张量送入 ONNX 模型，R 和 B 通道的数据被互换，模型看到的实际上是颜色通道错位的输入，推理结果不可控。本实现中通过显式的索引映射完成转换：`bitmap_data[idx+2] → R channel, bitmap_data[idx+1] → G channel, bitmap_data[idx] → B channel`。

第二，像素值的归一化分两步：先除以 255.0 将 [0, 255] 整数值映射到 [0.0, 1.0]，再按 ImageNet 标准化公式 `(value - mean) / std` 处理。这两步必须按此顺序执行，因为标准化公式假设输入值已经被归一化到 [0, 1] 区间。如果跳过除以 255 的步骤直接套用标准化公式，实际的均值偏移量将是 `mean × 255` 而非 `mean`，导致输入分布严重偏离训练时的分布。

第三，Softmax 使用手动实现而非直接调用 MathF.Exp 然后归一化。手动实现引入了数值稳定技巧：先减去 logits 的最大值（`exps = v => MathF.Exp(v - maxVal)`），避免 Exp 函数在大正值时溢出为 Infinity。这个技巧在标准深度学习框架中是自动处理的，但在手动推理中必须显式实现。

### 6.3.2 人脸检测与裁切细节

人脸检测的边界条件处理是保证稳定性的关键：

- 当 YOLO 检测到的人脸框超出图像边界时（这在人物靠近图像边缘时常见），裁切区域的坐标会被 clamp 到 [0, image_width/height] 范围内。如果 clamp 后裁切区域小于预期尺寸，使用黑色像素填充边界。实际测试中这种情况很少发生，因为方形裁切会以人脸中心为基准向外扩展，在中心偏移不大的情况下裁切区域通常保持在图像范围内。

- 当图像中包含多张人脸时（群体合照等），只处理检测到的最大人脸。如果多张人脸的面积非常接近（差值在 5% 以内），系统选择置信度最高的那张。这个逻辑在处理 Deepfake 视频帧时通常是合理的——伪造的目标通常是画面中的主要人物。

- 裁切后的临时文件使用 Guid 生成唯一的文件名（`face_crop_{Guid.NewGuid()}.png`），防止并发处理多个文件时的命名冲突。临时目录在应用启动时被创建（如果不存在），应用退出时不主动清理，由系统的临时文件清理机制回收。

### 6.3.3 视频分析流程与聚合策略

视频分析的逐帧流程中有几处可优化的等待点已在实现中做了并行化处理：

- 每帧的人脸检测和 GAN 分类是串行的（必须先裁切人脸才能送入分类器），但不同帧之间的处理可以并行。当前实现使用了顺序处理（每帧等待上一帧完成后才开始），这是一种保守的设计选择，目的是保证处理进度条的线性推进和 UI 更新的可控性。在 CPU 核心数充裕的场景下，可以改用 SemaphoreSlim 控制并发的并行处理模式以缩短总分析时间。

- 逐秒聚合采用 GroupBy + Average 的方式，简洁但存在一个问题：如果某秒的 3 帧中有一帧人脸检测失败（未检测到人脸），该帧被跳过，该秒的聚合仅基于剩余 1~2 帧的结果。这种处理方式在帧失败率低时影响有限，但如果某个时间段连续多帧检测失败（例如人物快速转头），该秒的概率值可能因样本过少而不具代表性。对于这种边缘情况，当前实现未做特殊处理，未来可以加入帧失败率监控和告警机制。

- 视频级判决阈值（50%）的选择是一个实用判断而非精确计算。该阈值基于"多数原则"：如果超过一半的帧分析结果指向 Deepfake，整体判定为伪造。对于高精度场景（如司法取证），这个阈值可能需要上调至 60%~70% 以降低误报率。阈值的调节入口已预留为 VideoService 的可配置属性，当前硬编码为 50%。

[图6-1 视频分析逐帧处理时序示意]

## 6.4 UI 设计与交互细节

主窗口的视觉设计遵循 WinUI 3 的 Fluent Design 设计语言。

左侧 NavigationView 的四个导航项使用 Segoe Fluent Icons 字体图标，图标选择遵循语义映射：视频检测对应影片图标、图片检测对应图像图标、历史记录对应文档图标、关于对应信息图标。导航切换带有内置的过渡动画（NavigationView 的默认行为），页面内容区域在切换时以轻微淡入效果呈现。

视频检测页面是功能最复杂的界面。左栏的 MediaPlayerElement 控件支持标准播放控制（播放/暂停、进度条拖拽、音量调节、全屏切换），视频加载后自动提取第一帧作为缩略图预览。右栏上半部分为检测结果卡片组：在线状态下显示"等待上传→正在分析→检测结果"三种状态面板，状态切换带动画过渡。右栏下半部分为概率柱状图的绘制区域。

柱状图使用 WinUI 2D 图形库（Microsoft.Graphics.Canvas）绘制，图表组件完全自定义实现而非使用第三方图表库。这样做的好处是完全控制了柱状图的渲染行为和交互逻辑——颜色梯度映射、Tooltip 显示格式、滚动的惯性效果都可以精确调整。每根柱子的宽度固定为 4 像素，间距为 2 像素，使得图表在横向滚动时保持一致的视觉密度。X 轴的 5 个时间标签根据视频总时长均匀分布，标签格式为"mm:ss"。Y 轴固定标注 0%、50%、75%、100% 四个刻度线。

图片检测页面相对简洁。左栏的图片预览使用 16:9 的固定宽高比容器，图片通过 `Stretch="Uniform"` 保持原始比例缩放并居中。右栏的检测结果以三个大数字卡片展示（AI 伪造概率、模型置信度、检测耗时），每个卡片下方有对应的中文说明标签。

主题切换按钮位于 NavigationView 底部，使用 ToggleButton 控件。切换触发 App.Current.RequestedTheme 的变更，所有使用 ThemeResource 标记的颜色和画刷自动响应主题切换。MicaBackdrop 云母背景也随主题切换更新色调。

[图6-2 桌面应用图片检测界面截图]
[图6-3 桌面应用视频检测界面截图]

## 6.5 典型代码实现

### 6.5.1 依赖注入与命令绑定

```csharp
// App.xaml.cs - DI容器配置
private static IServiceProvider ConfigureServices()
{
    var services = new ServiceCollection();

    // 单例服务（重量级资源，全应用共享）
    services.AddSingleton<DetectionService>();
    services.AddSingleton<FaceDetectionService>();
    services.AddSingleton<VideoService>();
    services.AddSingleton<IFilePickerService, FilePickerService>();

    // 瞬态服务（每次导航获取新实例）
    services.AddTransient<VideoDetectionViewModel>();
    services.AddTransient<ImageDetectionViewModel>();
    services.AddTransient<HistoryViewModel>();

    return services.BuildServiceProvider();
}
```

```csharp
// ImageDetectionViewModel.cs - 命令定义示例
public partial class ImageDetectionViewModel : ObservableObject
{
    [ObservableProperty]
    private string _statusText = "等待上传";

    [ObservableProperty]
    private double _fakeProbability;

    [ObservableProperty]
    private bool _isAnalyzing;

    [RelayCommand]
    private async Task PickAndDetectAsync()
    {
        var file = await _filePicker.PickImageAsync();
        if (file == null) return;

        IsAnalyzing = true;
        StatusText = "正在分析...";

        try
        {
            var result = await _detectionService.PredictAsync(file);
            FakeProbability = result.Confidence;
            StatusText = result.IsFake
                ? $"⚠ Deepfake ({result.PredictedLabel})"
                : "✓ 未检测到 Deepfake";
        }
        catch (Exception ex)
        {
            StatusText = "检测失败";
        }
        finally
        {
            IsAnalyzing = false;
        }
    }
}
```

### 6.5.2 ONNX 推理预处理与后处理

```csharp
private async Task<float[]> PreprocessImageAsync(StorageFile imageFile)
{
    using IRandomAccessStream stream = await imageFile.OpenAsync(FileAccessMode.Read);
    BitmapDecoder decoder = await BitmapDecoder.CreateAsync(stream);
    var transform = new BitmapTransform
    {
        ScaledWidth = 224,
        ScaledHeight = 224,
        InterpolationMode = BitmapInterpolationMode.Linear
    };
    PixelDataProvider pixelData = await decoder.GetPixelDataAsync(
        BitmapPixelFormat.Bgra8, BitmapAlphaMode.Straight, transform,
        ExifOrientationMode.RespectExifOrientation, ColorManagementMode.DoNotColorManage);
    byte[] bytes = pixelData.DetachPixelData();

    float[] data = new float[3 * 224 * 224];
    float[] mean = { 0.485f, 0.456f, 0.406f };
    float[] std = { 0.229f, 0.224f, 0.225f };

    for (int y = 0; y < 224; y++)
    {
        for (int x = 0; x < 224; x++)
        {
            int idx = (y * 224 + x) * 4;
            float r = bytes[idx + 2] / 255.0f;
            float g = bytes[idx + 1] / 255.0f;
            float b = bytes[idx] / 255.0f;

            int offsetR = 0 * 224 * 224 + y * 224 + x;
            int offsetG = 1 * 224 * 224 + y * 224 + x;
            int offsetB = 2 * 224 * 224 + y * 224 + x;

            data[offsetR] = (r - mean[0]) / std[0];
            data[offsetG] = (g - mean[1]) / std[1];
            data[offsetB] = (b - mean[2]) / std[2];
        }
    }
    return data;
}
```

# 7 实验设计与结果分析

## 7.1 实验环境与评价指标

实验在以下硬件和软件环境中完成。GPU 用于模型训练和部分推理加速测试，桌面应用侧的全部推理使用 CPU 完成。

| 项目           | 配置                                                      |
| ------------ | ------------------------------------------------------- |
| CPU          | Intel Core i7-13700 (16核24线程, 基础频率 2.1 GHz, 睿频 5.1 GHz) |
| GPU          | NVIDIA GeForce RTX 4060 (8 GB GDDR6, 3072 CUDA Cores)   |
| 内存           | 32 GB DDR5-5600                                         |
| 存储           | 1 TB NVMe SSD                                           |
| 操作系统         | Windows 11 Pro (Build 22621)                            |
| Python       | 3.11.5                                                  |
| PyTorch      | 2.0.1 + CUDA 11.8                                       |
| torchvision  | 0.15.2                                                  |
| ONNX Runtime | 1.25.1                                                  |
| CUDA         | 11.8                                                    |
| cuDNN        | 8.7                                                     |

主要评价指标为分类准确率（Accuracy），即模型预测正确的样本数占全部样本数的比例。对于多分类任务，准确率是全局指标，不区分各类别的查准率和查全率。准确率在类别分布大致均衡的数据集上能够真实反映模型能力，本文数据集 4 类各约 1000 张样本，属于均衡分布。

鲁棒性评估部分，除了准确率外，引入误判模式分析作为定性补充指标——统计模型在哪种退化条件下将某种 GAN 类型误判为哪种类型，以揭示模型的脆弱性方向。

## 7.2 检测准确率分析

### 7.2.1 阶段性准确率变化分析

训练过程的 50 个 epoch 可以划分为三个阶段：

预热阶段（Epoch 1~5）：训练准确率从 91.06% 升至 97.12%，验证准确率从 96.48% 微升至 97.83%。这个阶段分类头从随机初始化快速学习将通用视觉特征映射到 4 分类空间。验证准确率在 epoch 1 就远超随机基线，证明 ImageNet 预训练特征对 GAN 指纹判别具有基础的区分能力。

精调阶段（Epoch 6~20）：训练准确率从 97.12% 升至 99.54%，验证准确率从 97.83% 升至 99.25%。这个阶段 backbone 的低学习率权重调整开始见效——模型不再仅仅依赖 ImageNet 的纹理先验，而是在 GAN 指纹的频率域特征上找到了更优的决策边界。epoch 10 的验证准确率暂时回落（96.71%）可能对应 optimizer 在损失曲面上的一个鞍点附近区域的震荡，cosine 学习率衰减帮助模型跨过了这个区域。

收敛阶段（Epoch 21~50）：训练准确率从 99.54% 升至 99.98%，验证准确率在 99.25%~99.53% 区间波动。验证准确率不再单调上升，而是围绕一个平台小幅波动（波动幅度 < 0.3%），这表明模型在当前数据量下已达到信息论上限。验证损失在 0.027~0.048 的范围内波动，同样印证了收敛判断。

[图7-1 训练集与验证集准确率曲线]

### 7.2.2 损失曲线与收敛性分析

训练损失从 0.213 单调衰减至 0.0006，呈现典型的指数衰减形态（在对数坐标下近似为直线）。验证损失的走势则提供了更多信息：

Epoch 1~5：从 0.092 降至 0.052，递减趋势与训练损失一致。验证损失的绝对值始终低于训练损失，这是迁移学习的常见模式——预训练权重使模型对目标域数据一开始就有较好的拟合，而训练损失在 epoch 1 时还包含了分类头随机初始化的误差。

Epoch 6~20：从 0.052 降至 0.031，期间在 epoch 10 出现一次上升（0.039）。这种暂时的验证损失上升是模型在损失曲面上跨过局部结构时的自然现象。

Epoch 21~50：在 0.027~0.048 区间波动，不再有明显下降趋势。验证损失不再下降的时间点与验证准确率不再上升的时间点基本吻合，两个指标一致地指向 epoch 30 附近的收敛点。在此之后继续训练几乎没有提升泛化能力，但也没有明显的过拟合恶化（验证损失没有持续上升）。

[图7-2 训练集与验证集损失曲线]

### 7.2.3 单类准确率分析

为分析模型对不同 GAN 类型的检测能力差异，在验证集上分别计算了各类别的准确率（保留最优模型）：

| 类别       | 准确率   | 主要混淆方向         |
| -------- | ----- | -------------- |
| PGGAN    | 99.1% | 偶与 StyleGAN 混淆 |
| StarGAN  | 99.6% | 偶与 real 混淆     |
| StyleGAN | 99.4% | 偶与 PGGAN 混淆    |
| real     | 100%  | 无误判            |

真实图像（real）的检测准确率最高，达到 100%，说明模型对"什么是真实图像"的判断标准非常清晰，不会将真实图像误判为 GAN 生成。

PGGAN 和 StyleGAN 之间存在微弱的交叉混淆。这两类 GAN 同为 Karras 团队的系列工作，共享了等化学习率、渐进式训练等底层技术，导致它们生成的图像在部分指纹特征上存在相似性。StarGAN 的个别样本被误判为 real，可能因为 StarGAN 的图像到图像翻译过程在部分区域保留了源域真实图像的特征。

## 7.3 模型鲁棒性评估

### 7.3.1 图像退化方案设计

社交媒体平台在用户上传图像后会自动执行一系列处理：JPEG 压缩以减小存储和带宽开销、分辨率缩放以适配不同设备的展示尺寸、以及可能的去噪或锐化后处理。这些操作对 GAN 指纹的保留构成了直接威胁。例如 JPEG 压缩的离散余弦变换（DCT）将图像从空间域变换到频率域后进行量化，量化步长越大（quality 参数越低），高频分量损失越严重——而 GAN 指纹的相当一部分信息恰好分布在高频区域 [5,7]。

为系统地评估这些现实因素对检测能力的影响，本文设计了 10 种退化方案，分为四个层次的退化强度：

无退化（D0）：原始图像不经任何处理，提供检测能力的基准线。

轻度退化（D1、D2、D4）：模拟社交媒体对高质量图片的常规处理。JPEG quality=95 保留了绝大部分频率信息，quality=65 开始出现可见的压缩伪影但对整体结构影响有限。75% 缩放模拟图片从原始分辨率适配到较低分辨率展示场景。

中度退化（D3、D5、D6、D7）：模拟极端条件下的图像质量下降。JPEG quality=35 产生明显的块效应和颜色失真。50% 缩放使图像信息量降至原始的 25%。高斯噪声 σ=25 对像素值施加标准差为 25 的随机扰动，模拟低光照拍摄或传输干扰。随机块丢失以 1~3 个随机位置、总覆盖面积不超过 15% 的方式置零部分区域，模拟图像传输中的丢包损坏。

重度组合退化（D8、D9、D10）：模拟多次传输和处理叠加的最坏情况。D8 组合了 JPEG 中度压缩、缩放和高斯噪声；D9 组合了 JPEG 重度压缩、大幅缩放和块丢失；D10 组合了 JPEG 轻度压缩、噪声和块丢失。组合退化的破坏效果不是单一退化的简单叠加——JPEG 压缩的块效应与高斯噪声在频率域重叠，可能产生额外的干扰模式。

[表7-1 图像退化方案设计]

### 7.3.2 退化测试结果详细分析

**真实图片退化测试（共 4 张）：**

| 退化编号               | 正确数 | 准确率  | 误判详情          |
| ------------------ | --- | ---- | ------------- |
| D0 (原始)            | 4   | 100% | -             |
| D1 (JPEG_q95)      | 3   | 75%  | 1 张 → StarGAN |
| D2 (JPEG_q65)      | 3   | 75%  | 1 张 → StarGAN |
| D3 (JPEG_q35)      | 3   | 75%  | 1 张 → StarGAN |
| D4 (Scale_0.75)    | 3   | 75%  | 1 张 → StarGAN |
| D5 (Scale_0.5)     | 3   | 75%  | 1 张 → StarGAN |
| D6 (GaussianNoise) | 4   | 100% | -             |
| D7 (BlockDrop)     | 2   | 50%  | 2 张 → StarGAN |
| D8 (组合A)           | 4   | 100% | -             |
| D9 (组合B)           | 2   | 50%  | 2 张 → StarGAN |
| D10 (组合C)          | 4   | 100% | -             |

一个显著的模式：真实图片被误判的方向极其一致地指向 StarGAN。在 7 种出现误判的退化方案中，全部误判的目标类别都是 StarGAN。这说明退化处理后的真实图像在特征空间中向 StarGAN 的分布偏移。StarGAN 作为图像翻译模型，其生成结果的底层纹理保留了源域图像的部分特征——退化后真实图像的纹理模糊化，恰好与 StarGAN 的纹理特征产生了邻接。

高斯噪声对真实图片的检测影响出乎意料地小（D6 准确率 100%）。这可能因为真实图像中原本就存在一定程度的传感器噪声，额外添加的零均值高斯噪声与原有噪声混合后，并未改变图像的宏观统计特征。

**假图片退化测试（15 张）：**

| 退化编号               | 正确数 | 准确率   | 误判详情                |
| ------------------ | --- | ----- | ------------------- |
| D0 (原始)            | 15  | 100%  | -                   |
| D1 (JPEG_q95)      | 15  | 100%  | -                   |
| D2 (JPEG_q65)      | 15  | 100%  | -                   |
| D3 (JPEG_q35)      | 14  | 93.3% | 1 张 StyleGAN → real |
| D4 (Scale_0.75)    | 15  | 100%  | -                   |
| D5 (Scale_0.5)     | 15  | 100%  | -                   |
| D6 (GaussianNoise) | 10  | 66.7% | 5 张 PGGAN → real    |
| D7 (BlockDrop)     | 15  | 100%  | -                   |
| D8 (组合A)           | 11  | 73.3% | 4 张 → real          |
| D9 (组合B)           | 8   | 53.3% | 7 张 → real          |
| D10 (组合C)          | 11  | 73.3% | 4 张 → real          |

假图片的退化测试揭示了几个重要的脆弱点：

高斯噪声对假图的破坏性显著强于真图（假图 66.7% vs 真图 100%）。受影响最大的是 PGGAN 类别，其 5 张全部因噪声被误判为 real。PGGAN 使用最近邻上采样，这种上采样方式的指纹特征集中在高频区域，而高斯噪声恰好是高频区域的能量注入。噪声淹没了 PGGAN 独有的高频特征后，模型只能依据剩余的中低频特征做出判断，而这些中低频特征在 PGGAN 和真实图像之间的区分度不足。

重度组合退化 D9（JPEG_q35 + Scale_0.5 + BlockDrop）对假图检测的打击是最大的——准确率降至 53.3%，仅略微高于随机猜测（25% 的 4 分类）。三种退化的叠加效应导致指纹信息几乎完全丧失：JPEG 严重压缩消除了大部分高频信息，50% 缩放进一步将信息量压缩至 25%，再加上随机块丢失直接抹去了部分区域的任何信息。

JPEG 单一压缩（D1~D3）对假图的检测影响有限（准确率 100%~93.3%），尺度缩放（D4~D5）同样影响较小。这表明单一来源的信号退化不足以完全消除 GAN 指纹，模型的稳健性在面对单一退化时是足够的。问题出在多种退化因素的协同作用上。

[表7-2 真实图片退化测试结果]
[表7-3 假图片退化测试结果]
[图7-4 退化前后图像对比示例]

### 7.3.3 退化条件下的各类别混淆矩阵分析

为进一步分析模型在退化条件下的误判模式，选取高斯噪声（D6）和重度组合退化（D9）两个代表性方案，绘制混淆矩阵：

D6（高斯噪声 σ=25）下的混淆趋势：

- PGGAN → real（5 张全部误判）：PGGAN 的指纹几乎完全被噪声遮盖
- StyleGAN → real（少量）：StyleGAN 的高质量生成在噪声干扰下与真实图像的高频噪声特征趋近
- StarGAN 和 real → 各类别：保持相对稳定

D9（JPEG_q35 + Scale_0.5 + BlockDrop）下的混淆趋势：

- 假图 → real（7 张误判）：指纹信息在严重退化下几近丧失，模型退回到保守判断
- 真图 → StarGAN（2 张误判）：退化真图的纹理与 StarGAN 的生成纹理特征重叠

总体规律：退化后的假图倾向于被判为 real（漏检，假阴性），退化后的真图倾向于被判为 StarGAN（误报，假阳性）。这个不对称模式对实际部署有影响——如果将模型用于社交媒体上的 Deepfake 筛查，需要权衡"漏掉假图"和"误删真图"的代价，调整置信度阈值和判决逻辑。

### 7.3.4 结果讨论

基于以上实验，可以得出三个层次的结论：

检测能力方面，ResNet-18 迁移学习分类器在原始图像上的检测准确率接近 100%（验证集 99.53%），能够有效区分三种主流 GAN 架构的生成图像和真实图像。模型对真实图像的识别能力最强（real 类 100% 准确率），对 PGGAN 的检测能力略低于 StyleGAN 和 StarGAN。

鲁棒性方面，模型对单一来源的轻度退化（JPEG 轻度压缩、轻度缩放）具有良好的鲁棒性，准确率下降通常在 5 个百分点以内。对高斯噪声和重度组合退化较为敏感，尤其在最严重场景下假图检测准确率降至 53%。这种敏感性的分布与物理直觉一致：噪声和多重退化直接作用于 GAN 指纹所在的频率域和像素统计特征。

溯源能力方面，模型在退化条件较弱时（D0~D5）能同时准确判断图像的真伪和具体的 GAN 类型，实现了预期的溯源功能。在退化加重后，溯源能力先于检测能力丧失——模型倾向于将各类假图统一判别为 real 而非误判为其他 GAN 类型，这表明虽然具体的 GAN 指纹在退化后变得不可区分，但模型仍然保留了"这看起来不像任何一种 GAN"的保守判断能力。

本实验的主要局限在于测试样本规模较小（真实图片仅 4 张，假图片 15 张），且退化方案的组合覆盖范围有限。实际社交媒体中的图像处理链远比实验中的 10 种方案复杂和多样。更大规模的测试和在公开基准（如 Face Forensics++、DFDC）上的验证是下一步需要补充的工作 [13]。

## 参考文献

[1] Goodfellow I J, Pouget-Abadie J, Mirza M, et al. Generative adversarial nets[C]//Advances in Neural Information Processing Systems (NeurIPS), 2014: 2672-2680.

[2] Karras T, Laine S, Aila T. A style-based generator architecture for generative adversarial networks[C]//IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), 2019: 4401-4410.

[3] Krizhevsky A, Sutskever I, Hinton G E. ImageNet classification with deep convolutional neural networks[C]//Advances in Neural Information Processing Systems (NeurIPS), 2012: 1097-1105.

[4] He K, Zhang X, Ren S, et al. Deep residual learning for image recognition[C]//IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), 2016: 770-778.

[5] Marra F, Gragnaniello D, Cozzolino D, et al. Detection of GAN-generated fake images over social networks[C]//IEEE Conference on Multimedia Information Processing and Retrieval (MIPR), 2018: 384-389.

[6] Marra F, Saltori C, Boato G, et al. Incremental learning for the detection and classification of GAN-generated images[C]//IEEE International Workshop on Information Forensics and Security (WIFS), 2019.

[7] Girish S, Suri S, Rambhatla S S, et al. Towards discovery and attribution of open-world GAN generated images[C]//IEEE/CVF International Conference on Computer Vision (ICCV), 2021: 14034-14043.

[8] 何沛松, 等. 基于生成对抗网络的图像检测与模型溯源研究综述[J]. 计算机学报, 2022.

[9] 吴涛. 融合对抗学习与区块链的深度伪造检测溯源方法研究[D]. 2025.

[10] Das B, et al. SAiW: Source-attributable invisible watermarking for active deepfake forensics[C]//2026.

[11] Rumelhart D E, Hinton G E, Williams R J. Learning representations by back-propagating errors[J]. Nature, 1986, 323(6088): 533-536.

[12] Hinton G E, Osindero S, Teh Y W. A fast learning algorithm for deep belief nets[J]. Neural Computation, 2006, 18(7): 1527-1554.

[13] Bi X, et al. Cross-dataset evaluation of deepfake detection methods[C]//2025.


# 附录

## 附录A 模型训练项目文件结构

模型训练项目根目录位于 `DeepfakeDetection/`，以下为与课题直接相关的核心文件：

```
DeepfakeDetection/
├── model.py                  # C_patch专用分类器网络定义
├── model_resnet.py           # ResNet-18迁移学习分类器
├── equalized_layers.py       # 等化学习率卷积/全连接层、反射填充、平均值池化下采样
├── dataset.py                # 数据集加载类、训练/验证集划分、数据增强流水线
├── dataset_pre.py            # 图像中心裁剪预处理工具
├── dataset_scale.py          # 大图缩放工具（1024→512→256）
├── stargan_split.py          # StarGAN大图栅格切分工具
├── train.py                  # C_patch模型训练脚本
├── train_resnet.py           # ResNet-18迁移学习训练脚本
├── test.py                   # C_patch模型推理脚本
├── test_resnet.py            # ResNet-18模型推理脚本
├── util.py                   # 日志工具、模型保存、AverageMeter统计器
├── gen.py                    # StudioGAN批量GAN图像生成脚本
├── export_onnx.py            # PyTorch模型到ONNX格式导出
├── image_quality_val.py      # 图像质量退化鲁棒性评估
├── yolo_export.py            # YOLOv8人脸检测模型ONNX导出
├── configs/                  # StudioGAN各架构配置文件
│   ├── SNGAN.yaml
│   ├── BigGAN.yaml
│   ├── StyleGAN2.yaml
│   └── DCGAN.yaml
├── checkpoints/              # StudioGAN预训练权重
│   ├── sngan/
│   ├── biggan/
│   ├── stylegan2/
│   └── dcgan/
├── datasets/                 # 训练数据集（按类别分目录）
│   ├── real/
│   ├── PGGAN/
│   ├── StarGAN/
│   └── StyleGAN/
├── dist/                     # 训练产出目录
│   ├── best_model.pth
│   ├── final_model.pth
│   ├── checkpoint_epoch_0010.pth ~ checkpoint_epoch_0050.pth
│   ├── resnet_gan_classifier.onnx
│   ├── resnet_gan_classifier.onnx.data
│   ├── resnet_gan_classifier_labels.json
│   ├── resnet_gan_classifier_meta.json
│   └── training_curves/       # 训练曲线图
└── misc/                      # 辅助模型文件
    ├── yolov8n-face.pt
    └── yolov8n-face.onnx
```

## 附录B 桌面应用项目文件结构

桌面应用项目根目录位于 `DeepfakeDetection.App/`：

```
DeepfakeDetection.App/
├── DeepfakeDetection.App.slnx              # 解决方案文件
└── DeepfakeDetection/
    ├── App.xaml                             # 应用资源字典与主题定义
    ├── App.xaml.cs                          # 应用入口 + DI容器配置
    ├── MainWindow.xaml                      # 主窗口布局（NavigationView）
    ├── MainWindow.xaml.cs                   # 导航事件处理与页面切换
    ├── DeepfakeDetection.csproj             # 项目文件 (.NET 10, NuGet依赖)
    ├── Package.appxmanifest                 # MSIX打包清单
    │
    ├── Pages/
    │   ├── VideoDetectionPage.xaml/.cs      # 视频检测页面（播放器+柱状图）
    │   ├── ImageDetectionPage.xaml/.cs      # 图片检测页面（预览+结果卡）
    │   ├── HistoryPage.xaml/.cs             # 历史记录页面
    │   └── AboutPage.xaml/.cs               # 关于页面
    │
    ├── ViewModels/
    │   ├── VideoDetectionViewModel.cs       # 视频检测逻辑与状态管理
    │   ├── ImageDetectionViewModel.cs       # 图片检测逻辑与状态管理
    │   ├── HistoryViewModel.cs              # 历史记录逻辑
    │   ├── RelayCommand.cs                  # 同步命令实现
    │   └── AsyncRelayCommand.cs             # 异步命令实现
    │
    ├── Service/
    │   ├── DetectionService.cs              # ONNX Runtime推理服务
    │   ├── FaceDetectionService.cs          # YOLO人脸检测与裁切服务
    │   ├── VideoService.cs                  # FFmpeg视频抽帧与聚合分析服务
    │   ├── FilePickerService.cs             # Windows文件选择服务
    │   └── IFilePickerService.cs            # 文件选择接口
    │
    ├── Models/
    │   └── DetectionRecord.cs               # 检测记录数据模型
    │
    ├── Converters/
    │   └── BoolToVisibilityConverter.cs     # 布尔值到可见性的XAML转换器
    │
    └── Assets/Models/                       # 部署的模型文件
        ├── resnet_gan_classifier.onnx
        ├── resnet_gan_classifier.onnx.data
        ├── resnet_gan_classifier_labels.json
        ├── resnet_gan_classifier_meta.json
        └── yolov8n-face.onnx
```

## 附录C Python项目依赖清单

训练项目使用 `requirements.txt` 管理依赖：

```
torch>=2.0.0
torchvision>=0.15.0
Pillow>=9.0.0
numpy>=1.21.0
tqdm>=4.60.0
matplotlib>=3.5.0
ultralytics>=8.0.0
onnx>=1.14.0
onnxruntime>=1.15.0
onnxsim>=0.4.0
```

主要依赖说明：

- **torch / torchvision**：深度学习框架与预训练模型库。2.0 版本开始支持 `torch.compile` 加速，但本课题未启用该特性以保证与 ONNX 导出的兼容性
- **Pillow**：Python 图像处理库，用于数据增强流水线中的几何变换和颜色抖动
- **ultralytics**：YOLOv8 官方实现，用于加载 `yolov8n-face.pt` 预训练权重并导出为 ONNX
- **onnx / onnxruntime / onnxsim**：ONNX 模型导出、验证和简化工具链

## 附录D C#项目NuGet依赖清单

桌面应用通过 NuGet 管理依赖（`DeepfakeDetection.csproj` 中定义）：

| 包名 | 版本 | 用途 |
|------|------|------|
| CommunityToolkit.Mvvm | 8.4.2 | MVVM架构支持，提供源生成器实现的属性通知和命令绑定 |
| FFMpegCore | 5.4.0 | FFmpeg封装，提供视频解码与帧提取的C#接口 |
| Microsoft.Extensions.DependencyInjection | 11.0.0-preview | 依赖注入容器 |
| Microsoft.ML.OnnxRuntime | 1.25.1 | ONNX模型推理引擎，支持CPU和DirectML后端 |
| Microsoft.WindowsAppSDK | 2.0.1 | Windows App SDK，提供WinUI 3框架 |
| YoloSharp | 6.1.0 | YOLO模型的ONNX Runtime封装，提供人脸检测的高层API |

系统依赖：FFmpeg 可执行文件（需单独安装或通过 `FFMPEG_PATH` 环境变量指定路径）。

## 附录E 模型文件清单

| 文件名 | 位置 | 大小 | 说明 |
|--------|------|------|------|
| `resnet_gan_classifier.onnx` | `dist/` | 108 KB | GAN分类器ONNX模型结构（不含权重数据） |
| `resnet_gan_classifier.onnx.data` | `dist/` | 42.6 MB | GAN分类器权重数据（外部存储） |
| `resnet_gan_classifier_labels.json` | `dist/` | 75 B | 标签索引映射 `{"0":"PGGAN","1":"StarGAN","2":"StyleGAN","3":"real"}` |
| `resnet_gan_classifier_meta.json` | `dist/` | 401 B | 元信息文件（含归一化均值、标准差、输入尺寸等参数） |
| `best_model.pth` | `dist/` | 约 128 MB | 最优验证准确率对应的PyTorch检查点 |
| `final_model.pth` | `dist/` | 约 128 MB | 训练完成时的PyTorch检查点 |
| `checkpoint_epoch_XXXX.pth` | `dist/` | 各约 128 MB | 每10个epoch的编号检查点（共5个） |
| `yolov8n-face.pt` | `misc/` | 约 6.2 MB | YOLOv8 Nano人脸检测模型（PyTorch格式） |
| `yolov8n-face.onnx` | `misc/` | 约 12.7 MB | YOLOv8 Nano人脸检测模型（ONNX格式） |

ONNX 模型采用外部数据格式（external data），模型结构与权重分离存储。`.onnx` 文件为 Protobuf 序列化的计算图，`.onnx.data` 文件为二进制权重张量。这种分离有利于大型模型的版本管理和增量更新。

## 附录F 数据集标签映射对照

训练与推理阶段使用的标签映射保持一致，确保预测结果的可解释性：

| 索引 | 类别标签 | 类型 | 说明 |
|------|----------|------|------|
| 0 | PGGAN | GAN生成 | Progressive Growing GAN生成的假图像 |
| 1 | StarGAN | GAN生成 | StarGAN图像翻译模型生成的假图像 |
| 2 | StyleGAN | GAN生成 | StyleGAN2-ada生成的假图像 |
| 3 | real | 真实 | 真实相机拍摄的图像 |

判定为 Deepfake 的条件为 `predicted_label != "real"`。当预测结果为前三类之一时，系统同时输出对应的 GAN 类型名称实现溯源。

## 附录G GAN生成训练数据参数

通过 StudioGAN 框架批量生成训练数据时各架构的核心参数配置：

| 参数项 | SNGAN | BigGAN | StyleGAN2 | DCGAN |
|--------|-------|--------|-----------|-------|
| 生成数量 | 10,000 | 10,000 | 10,000 | 10,000 |
| Batch Size | 20 | 20 | 20 | 20 |
| 输出分辨率 | 128×128 | 128×128 | 128×128 | 32×32→128 |
| Z维度 | 128 | 120 | 512 | 100 |
| G学习率 | 5×10⁻⁵ | 5×10⁻⁵ | 2.5×10⁻³ | 2×10⁻⁴ |
| D学习率 | 2×10⁻⁴ | 2×10⁻⁴ | 2.5×10⁻³ | 2×10⁻⁴ |
| 损失函数 | Hinge | Hinge | Non-saturating | BCE |
| 归一化 | 谱归一化(判别器) | 条件批归一化 | AdaIN + 像素归一化 | 批归一化 |
| 训练步数 | 200k | 200k | 200k | 200k |

所有生成的图像在入库前经过统一的中心裁剪和缩放后处理，确保最终尺寸符合训练规格。实际训练中 PGGAN 类别使用 StudioGAN 的 PGGAN 配置文件独立生成。

## 附录H 图像退化方案完整参数

用于鲁棒性评估的 10 种退化方案的技术实现参数：

| 编号 | 退化类型 | Python/PIL实现 | 参数说明 |
|------|----------|---------------|----------|
| D0 | 原始图像 | — | 无任何处理 |
| D1 | JPEG_q95 | `image.save(buf, 'JPEG', quality=95)` | JPEG压缩，质量因子95 |
| D2 | JPEG_q65 | `image.save(buf, 'JPEG', quality=65)` | JPEG压缩，质量因子65 |
| D3 | JPEG_q35 | `image.save(buf, 'JPEG', quality=35)` | JPEG压缩，质量因子35 |
| D4 | Scale_0.75 | `image.resize(factor=0.75)` | 双线性插值缩放至75% |
| D5 | Scale_0.5 | `image.resize(factor=0.5)` | 双线性插值缩放至50% |
| D6 | GaussianNoise | `torch.normal(mean=0, std=25/255)` | 加性高斯噪声，σ=25（像素值0~255） |
| D7 | BlockDrop | 随机矩形区域置零 | 1~3个块，总覆盖面积≤15% |
| D8 | 组合A | D2 + D4 + D6 顺序叠加 | JPEG65 + 缩放75% + 高斯噪声 |
| D9 | 组合B | D3 + D5 + D7 顺序叠加 | JPEG35 + 缩放50% + 块丢失 |
| D10 | 组合C | D1 + D6 + D7 顺序叠加 | JPEG95 + 高斯噪声 + 块丢失 |

退化处理在数据加载后、模型推理前执行，模拟图像在社交媒体传播链中经历的质量衰减过程。所有退化变体均作用于同一组测试样本，以保证对比的公平性。

## 附录I 项目Git提交记录

**模型训练项目**（`DeepfakeDetection/`）：

| 提交哈希 | 提交信息 | 说明 |
|----------|----------|------|
| `6194d51` | back | Final submission commit |
| `9ed5c9c` | back | Backup before major change |
| `f5a57c2` | back | Intermediate checkpoint |
| `0d28ec7` | back | Initial project setup |

**桌面应用项目**（`DeepfakeDetection.App/`）：

| 提交哈希 | 提交信息 | 说明 |
|----------|----------|------|
| `cefdf94` | 可以交差了 | 最终提交版本 |
| `3b275bd` | 基本完工 | 功能基本完成 |
| `8eed8f9` | 基本完成 | UI完善与功能收尾 |
| `8c365d0` | ffmpeg | FFmpeg视频分析集成 |
| `0019282` | 状态恢复 | 异常状态恢复逻辑 |
| `af25ea9` | bugged | Bug修复 |
| `bc05880` | 检测修改 | 检测逻辑调整 |
| `f843583` | hyw | 中间开发版本 |
| `136cc97` | mvvm | MVVM架构重构 |
| `ef4d9df` | test | 初步测试 |
| `4e754a7` | Initial | 项目初始化 |
