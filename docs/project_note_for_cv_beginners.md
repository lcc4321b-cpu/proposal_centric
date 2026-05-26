# 面向 CV 初学者的项目笔记

> 项目主题：**Proposal-Centric Occlusion Recovery Detection**  
> 中文可以理解为：**面向重遮挡场景的 proposal-centric 多模态时序恢复检测**

## 1. 这个项目在做什么

一句话概括：

**先用 YOLO 找到可能有目标的 proposal，再对每个 proposal 融合图像、LiDAR 和短时历史信息，尽量把被遮挡的目标恢复出来。**

这个项目不是在做完整 3D 检测重写，也不是在做一个大型 tracking 系统。它做的是更具体的一件事：

- 当前帧里有些目标因为遮挡而不清楚
- 单看图像容易漏检
- LiDAR 还能提供一些局部几何证据
- 前 2 到 4 帧还保留着一些历史信息

所以最自然的思路是：

1. 先让 detector 给出 proposal
2. 再围绕 proposal 做多模态 refine
3. 最后看 proposal 是否变得更稳、更不容易漏掉

## 2. 为什么这个思路值得学

这个项目对初学者最有启发的地方，不是某个网络层，而是它的研究切入方式。

### 2.1 先把问题切小

很多人一看到遮挡恢复和多模态，就会想到做一个很大的系统，比如完整 3D detector、BEV 融合或者复杂时序 transformer。

这个项目没有这样做。它选择了一个更小、更可验证的切口：

- 不动 YOLO 前端的大框架
- 不改成整套 BEV 系统
- 只对 proposal 做局部增强

这是一种很典型、也很实用的研究策略：

**先做最小闭环，再决定要不要继续加复杂度。**

### 2.2 遮挡恢复本质上是“补证据”

当一个目标被严重遮挡时，问题往往不是“关系建模不够”，而是“当前证据不够”。

这时候更有帮助的东西通常是：

- proposal 对应的局部图像特征
- proposal 对应的 LiDAR 局部点云统计
- 最近几帧里与它最像的历史 proposal

所以这条主线的本质不是“建大图”，而是：

**把当前 proposal 的证据补全。**

### 2.3 评测协议比模型名字更重要

如果实验严重依赖 oracle 条件，比如：

- 训练时直接用 GT ROI
- 主评测不是 detector/proposal 驱动
- loss 和测试目标不一致

那么即使模型写得很复杂，结论也不稳。

这个项目值得学的地方在于：

- 主评测围绕 detector proposals 展开
- visibility bucket 被单独统计
- baseline 和 ablation 设计围绕真实问题组织

也就是说，它强调的是：

**结论可信，比结构花哨更重要。**

## 3. 初学者先搞懂 5 个关键词

### 3.1 Proposal

proposal 可以理解成“检测器觉得这里可能有目标”的候选框。

它不是最终答案，但它很重要，因为它告诉我们：

- 该看图上的哪个局部区域
- 该从 LiDAR 的哪个局部区域取证据
- 该和历史中的哪个候选做匹配

### 3.2 ROI Feature

ROI 是 proposal 覆盖的那块图像区域。  
ROI feature 指的是：从 backbone feature map 上，把这块区域裁出来，再压成固定维度向量。

当前工程里，这一步的核心背景是 `ROIAlign`。

### 3.3 LiDAR Local Evidence

这里没有直接上复杂点云网络，而是先提 proposal 对应的局部几何统计，比如：

- 点数
- 深度均值
- 深度范围
- 高度范围
- 稀疏度

这类特征虽然简单，但足够做一个可信的第一版。

### 3.4 Visibility

visibility 可以粗略理解为：

- 当前目标是否容易看清
- 当前 proposal 处于轻遮挡还是重遮挡

这很重要，因为当目标几乎被挡住时：

- 图像分支可能不可靠
- LiDAR 分支可能更可靠
- 历史记忆也可能更重要

### 3.5 Temporal Memory

这里的 temporal memory 不是一个“大 tracking 项目”，而是一个轻量的历史记忆模块。

作用很直接：

- 给当前 proposal 找到最近几帧里最相关的历史 proposal
- 读一点历史特征
- 帮助当前 proposal refine

## 4. 当前主线怎么工作

可以先把整体流程记成下面这张图：

```mermaid
flowchart LR
    A["Image"] --> B["YOLO Detector"]
    B --> C["Proposals"]
    A --> D["Feature Map"]
    C --> E["ROIAlign Image Feature"]
    F["LiDAR Points"] --> G["Proposal-Level LiDAR Stats"]
    C --> G
    C --> H["Geometry / Score / Class Meta"]
    E --> I["Visibility Head"]
    G --> J["Fusion Gate"]
    H --> J
    I --> J
    J --> K["Temporal Proposal Memory"]
    K --> L["Refined Score / Refined Box"]
```

如果用更口语的方式理解，就是：

1. YOLO 先说“哪里可能有目标”
2. 图像分支看 proposal 这块局部内容
3. LiDAR 分支补一点局部几何证据
4. visibility 分支判断现在到底有多难看清
5. fusion gate 决定当前更该信图像还是 LiDAR
6. temporal memory 在遮挡时借一点历史信息
7. 最后输出更稳的分数和框

## 5. 这个项目的结构怎么读

如果你第一次打开这个仓库，建议按下面顺序看。

### 5.1 配置层

先看：

- [joint_full.yaml](../configs/joint_full.yaml)
- [pair_dataset.yaml](../configs/pair_dataset.yaml)
- [yolo_dataset.yaml](../configs/yolo_dataset.yaml)

为什么先看配置：

- 你能快速知道主模型开了哪些分支
- 你能知道数据 batch 里预期有哪些字段
- 你能知道默认评测到底在跑什么

### 5.2 数据层

再看：

- [convert_nuscenes_to_proposal_yolo.py](../scripts/convert_nuscenes_to_proposal_yolo.py)
- [pair_dataset.py](../pcor/data/pair_dataset.py)

这两处决定了最关键的一件事：

**输入数据到底长什么样。**

当前你应该特别关注这些字段：

- `labels`
- `ids`
- `visibility`
- `meta`
- `lidar`
- `lidar_uv`

如果这些字段没有打通，后面的多模态主线就不完整。

### 5.3 proposal 工具层

再看：

- [proposals.py](../pcor/proposals.py)
- [lidar_utils.py](../pcor/lidar_utils.py)

这两份文件分别回答：

- proposal 如何与 GT 对齐
- box refine 如何编码和解码
- visibility bucket 如何统计
- LiDAR 如何按 proposal 对齐并提统计特征

这部分通常比“大模型结构图”更值得初学者认真读，因为它直接决定实验协议是否合理。

### 5.4 模型层

然后看：

- [multimodal_head.py](../pcor/multimodal_head.py)

这份文件是主模型核心。你可以重点读下面几个部分：

- 图像 ROI 特征投影
- LiDAR 特征投影
- visibility head
- fusion gate
- `TemporalProposalMemory`
- score / box refine 输出

### 5.5 训练与评测层

最后看：

- [train_multimodal.py](../scripts/train_multimodal.py)
- [eval_proposals.py](../scripts/eval_proposals.py)

训练入口里要重点看：

- proposals 是怎么来的
- 多模态 forward 是怎么喂输入的
- refine loss 是怎么组织的

评测入口里要重点看：

- YOLO-only 和各个 multimodal variant 怎么比较
- visibility bucket 是怎么分桶统计的
- failure analysis 输出了什么

## 6. 这个项目给初学者的几个启发

### 6.1 baseline 要围绕问题设计

好的 baseline 不是越多越好，而是越贴问题越好。

这个项目当前的 baseline/variant 设计很有代表性：

- `yolo_only`
- `yolo_image_refine`
- `yolo_lidar_static`
- `yolo_temporal_only`
- `yolo_lidar_visibility`
- `yolo_lidar_visibility_temporal`

它们分别回答不同问题：

- 不加任何 refine 会怎样
- 只靠图像 refine 有多大收益
- LiDAR 的静态增益有多大
- temporal memory 单独值不值得
- visibility-aware 融合是否有用

### 6.2 多模态不是越重越好

很多时候，初学者容易默认“多模态 = 大模型 + 大依赖 + 大工程”。

这个项目给出的一个现实经验是：

- 如果你还没证明 proposal-level LiDAR stats 有用
- 那就没必要马上迁移到重型框架

先用轻量统计把方向跑通，往往更有效。

### 6.3 temporal 分支要服务主任务

只要你开始做时序，就很容易一路滑向 tracking 叙事。

这个项目值得参考的一点是：

- temporal memory 被明确限制在 2 到 4 帧
- 它服务的是 proposal refine
- 它的目标是 occlusion recovery

这样研究问题会更聚焦。

### 6.4 先让实验闭环，再追求大结果

一个真正能推进研究的工程闭环，通常至少包括：

- 数据字段打通
- forward 打通
- loss 打通
- 主评测打通
- ablation 能跑

这个思路很朴素，但比“先写很多模块名”更重要。

## 7. 你可以怎么上手这个项目

如果你是初学者，建议这样学：

### 第一步：先懂输入输出

先问自己两个问题：

1. 输入 batch 里到底有什么
2. 输出结果里到底比较什么指标

把这两个问题搞清楚，训练和评测脚本就好读很多。

### 第二步：只盯住一个 proposal

不要一开始想整套系统。  
你可以只想象一个 proposal 在当前主线里经历了什么：

- 从 YOLO 来
- 从 feature map 取图像特征
- 从 LiDAR 取局部几何统计
- 从 history 取一点历史特征
- 输出 refine score 和 box

这样读模型会非常清楚。

### 第三步：先跑最小 variant

建议先理解：

- `yolo_only`
- `yolo_lidar_static`
- `yolo_lidar_visibility_temporal`

这三者已经足够代表：

- 原始检测器
- 静态多模态增强
- 完整主线

## 8. 适合继续扩展的方向

如果你以后想在这个项目上继续做研究，比较自然的方向有：

- 更稳的 proposal-to-history 匹配
- 更细的 visibility 分桶
- 多 sweeps LiDAR 的时序聚合
- 更强但仍轻量的 temporal memory
- proposal-level uncertainty 建模
- 更细的 failure analysis 和可视化

## 9. 拓展资料推荐

下面这些资料适合按难度递进来看。

### 9.1 CV 与检测基础

- [CS231n](https://cs231n.stanford.edu/)
  适合补视觉基础、卷积网络和检测背景。
- [Ultralytics YOLO Docs](https://docs.ultralytics.com/)
  适合了解当前仓库里 detector 前端的接口和输出。

### 9.2 Proposal 与 ROI 思路

- [Mask R-CNN](https://arxiv.org/abs/1703.06870)
  经典的 ROI-based 检测论文，适合理解 proposal 后处理和 ROI feature。
- [torchvision ROIAlign 文档](https://docs.pytorch.org/vision/stable/generated/torchvision.ops.roi_align.html)
  适合理解为什么 proposal 局部特征能被裁成固定维度。

### 9.3 多模态自动驾驶数据

- [nuScenes tutorial](https://www.nuscenes.org/public/tutorials/nuscenes_tutorial.html)
  最适合直接看数据结构。
- [nuScenes: A multimodal dataset for autonomous driving](https://arxiv.org/abs/1903.11027)
  适合理解标定、传感器和可见性相关信息。

### 9.4 时序建模基础

- [Learning Phrase Representations using RNN Encoder-Decoder for Statistical Machine Translation](https://arxiv.org/abs/1406.1078)
  GRU 的经典来源，足够理解轻量记忆单元的直觉。
- [ByteTrack](https://arxiv.org/abs/2110.06864)
  虽然这是 tracking 论文，但很适合理解轻量关联和简单稳定匹配的价值。

### 9.5 更强的多模态方向

- [BEVFusion](https://arxiv.org/abs/2205.13790)
  适合在你已经理解 proposal-level 融合之后，再去看更重的多模态系统。

## 10. 最后怎么记住这个项目

如果你以后只记一句话，就记这句：

**这不是一个“把所有东西都做重”的项目，而是一个“围绕 proposal，把遮挡恢复真正做实”的项目。**

它给初学者最重要的启发是：

- 先把研究问题说清楚
- 先把实验协议做可信
- 先把最小系统跑闭环
- 再考虑要不要做更复杂的模型
