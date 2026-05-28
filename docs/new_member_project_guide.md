# 新成员项目导览：Proposal-Centric 多模态时序恢复检测

---

## 1. 项目一句话

本项目研究的是：在复杂交通场景中，当车辆、行人等目标被遮挡、图像证据变弱时，如何利用候选框局部图像特征、LiDAR 局部几何证据和短时历史信息，让检测结果更稳、更不容易漏掉被遮挡目标。

可以把当前主线理解成一句更直白的话：

> 先用 YOLO 找出“可能有目标”的候选框，再围绕每个候选框融合图像、LiDAR、可见性和短时历史信息，最后修正候选框的分数和位置。

这里的关键词是 **proposal-centric**。也就是说，我们不是从零重写一个完整 3D 检测系统，而是把已有检测器给出的 proposal 当作研究对象，重点研究“一个候选框还能从哪些证据中被救回来”。

---

## 2. 项目主线

当前主线如下：

```text
图像输入
  -> YOLO 产生 proposals
  -> ROIAlign 提取每个 proposal 的局部图像特征
  -> 按 proposal 提取 LiDAR 局部统计特征
  -> 加入 proposal 的位置、大小、类别、检测分数等元信息
  -> visibility-aware fusion 决定图像、LiDAR、几何信息的融合权重
  -> temporal proposal memory 借最近几帧的历史信息
  -> 输出 refined score 与 refined box
```

整体流程图：

```mermaid
flowchart LR
    A["Image"] --> B["YOLO Detector"]
    B --> C["Proposals"]
    A --> D["Backbone Feature Map"]
    C --> E["ROIAlign Image Feature"]
    F["LiDAR Points / Sweeps"] --> G["Proposal-Level LiDAR Stats"]
    C --> G
    C --> H["Geometry / Score / Class Meta"]
    E --> I["Visibility Head"]
    G --> J["Fusion Gate"]
    H --> J
    I --> J
    J --> K["Temporal Proposal Memory"]
    K --> L["Refined Score / Refined Box"]
```

---

## 3. 现在已经有的成果

### 3.1 数据链路

已经具备从 nuScenes 数据构造 proposal-centric 数据集的能力。转换后的数据按场景组织，核心字段包括：

- `images/`：图像文件
- `labels/`：YOLO 格式标注
- `ids/`：与标注逐行对齐的实例 ID
- `visibility/`：可见性或遮挡等级
- `meta/`：相机标定、姿态、LiDAR 路径等帧级元数据

相关入口：

- [scripts/convert_nuscenes_to_proposal_yolo.py](../scripts/convert_nuscenes_to_proposal_yolo.py)：nuScenes 到 proposal-centric 数据集转换
- [pcor/data/pair_dataset.py](../pcor/data/pair_dataset.py)：读取相邻帧、ID、visibility、metadata 与 LiDAR 信息
- [pcor/archive_utils.py](../pcor/archive_utils.py)：支持从归档包中读取 nuScenes 元数据和 sensor blobs

当前阶段的数据重点是 `09/10` covered subset。已有覆盖率统计说明它不是完整官方 trainval，而是一个更干净、可控的 covered subset，适合作为中等规模实验窗口。

### 3.2 模型链路

当前核心模型是 `ProposalMultimodalHead`，位于：

- [pcor/multimodal_head.py](../pcor/multimodal_head.py)

它已经包括：

- ROI 图像特征投影
- LiDAR 局部统计特征投影
- proposal 几何与检测分数编码
- visibility head
- fusion gate
- temporal proposal memory
- score refine head
- box refine head
- survival / next-box 相关输出，为后续记忆补框方向准备

辅助工具主要在：

- [pcor/proposals.py](../pcor/proposals.py)：proposal 表示、匹配、NMS、box delta 编解码、memory rescue proposal
- [pcor/lidar_utils.py](../pcor/lidar_utils.py)：LiDAR 投影、局部统计特征、坐标映射
- [pcor/visibility_utils.py](../pcor/visibility_utils.py)：可见性相关工具

### 3.3 训练链路

当前训练入口：

- [scripts/train_multimodal.py](../scripts/train_multimodal.py)

训练时的主要逻辑是：

1. YOLO 产生 detector proposals
2. 从特征图上按 proposal 做 ROIAlign
3. 按 proposal 对齐 LiDAR 局部区域
4. 构造 visibility、geometry、proposal score 等辅助输入
5. 送入 multimodal head
6. 计算 score、box、visibility、temporal 等损失
7. 保存联合模型或 proposal head checkpoint

训练配置集中在 [configs/](../configs/) 目录。新成员不建议一开始直接改训练脚本，先从配置文件理解每个实验在开关哪些能力。

### 3.4 评测链路

当前主评测入口：

- [scripts/eval_proposals.py](../scripts/eval_proposals.py)

评测不是使用 GT box 作为理想输入，而是围绕真实 detector proposals 展开，因此更接近实际使用场景。它支持以下主要 variant：

- `yolo_only`
- `yolo_image_refine`
- `yolo_lidar_static`
- `yolo_temporal_only`
- `yolo_lidar_visibility`
- `yolo_lidar_visibility_temporal`
- `yolo_lidar_visibility_perm`

默认关注指标包括：

- proposal precision
- proposal recall
- `AP50`
- visibility bucket 分桶结果
- failure analysis
- 每帧预测结果导出，用于后续可视化

### 3.5 可视化与展示材料

已有可视化和阶段展示入口：

- [scripts/render_prelim_results.py](../scripts/render_prelim_results.py)：把评测结果渲染成图表和案例图
- [scripts/update_defense_ppt_prelim.py](../scripts/update_defense_ppt_prelim.py)：更新阶段展示 PPT
- [docs/model_architecture_and_flow.md](model_architecture_and_flow.md)：当前模型结构说明
- [docs/project_note_for_cv_beginners.md](project_note_for_cv_beginners.md)：更偏基础知识的项目笔记

### 3.6 测试基础

已有单元测试覆盖了关键工具：

- proposal 匹配、NMS、box delta、memory rescue
- LiDAR 工具
- visibility 工具
- multimodal head 输出形状与 gate 行为
- 数据归档读取和转换脚本部分逻辑
- 评测 CLI 的基础行为

测试目录：

- [tests/](../tests/)

---

## 4. 新成员最需要先理解的 5 个概念

### 4.1 Proposal

proposal 是检测器认为“这里可能有目标”的候选框。它不是最终答案，而是后续融合和修正的对象。

项目里几乎所有逻辑都围绕 proposal 展开：图像特征按它裁，LiDAR 统计按它取，历史记忆也按它匹配。

### 4.2 ROIAlign

ROIAlign 的作用是从大特征图里，按每个 proposal 裁出一个固定大小的局部特征。这样不同大小的候选框都可以被变成统一维度的向量，送入后续网络。

### 4.3 LiDAR Local Evidence

这里没有直接上很重的点云网络，而是先为每个 proposal 提取局部统计特征，例如点数、深度范围、稀疏程度、高度范围等。

这条路线比较轻，适合先验证“LiDAR 局部证据是否真的能帮助遮挡恢复”。

### 4.4 Visibility

visibility 表示目标在当前图像中有多容易看清。它会影响 fusion gate：当目标严重遮挡时，图像特征可能不可靠，LiDAR 或历史信息就可能更重要。

### 4.5 Temporal Memory

temporal memory 是短时历史记忆。它不是完整 tracking 系统，而是让当前 proposal 能借最近几帧中相似 proposal 的信息，帮助当前帧 refine。

---

## 5. 推荐阅读顺序

新成员第一次看项目时，建议按这个顺序：

1. [docs/new_member_project_guide.md](new_member_project_guide.md)
2. [docs/model_architecture_and_flow.md](model_architecture_and_flow.md)
3. [configs/joint_prelim_0910_midrun.yaml](../configs/joint_prelim_0910_midrun.yaml)
4. [configs/pair_dataset_prelim_0910_midrun.yaml](../configs/pair_dataset_prelim_0910_midrun.yaml)
5. [pcor/data/pair_dataset.py](../pcor/data/pair_dataset.py)
6. [pcor/proposals.py](../pcor/proposals.py)
7. [pcor/lidar_utils.py](../pcor/lidar_utils.py)
8. [pcor/multimodal_head.py](../pcor/multimodal_head.py)
9. [scripts/train_multimodal.py](../scripts/train_multimodal.py)
10. [scripts/eval_proposals.py](../scripts/eval_proposals.py)

如果基础较弱，不要从训练脚本第一行一路硬读。更好的方式是先追踪“一个 proposal 从哪里来、经过了哪些模块、最后输出了什么”。

---

## 6. 当前推荐配置

### 6.1 快速理解主线

- [configs/joint_prelim_0910_midrun.yaml](../configs/joint_prelim_0910_midrun.yaml)
- [configs/pair_dataset_prelim_0910_midrun.yaml](../configs/pair_dataset_prelim_0910_midrun.yaml)

这组配置适合理解中等规模迭代实验的默认结构。

### 6.2 观察 visibility 与 gate

- [configs/joint_prelim_0910_midrun_gatefix_lowvis.yaml](../configs/joint_prelim_0910_midrun_gatefix_lowvis.yaml)
- [configs/joint_prelim_0910_midrun_visalpha1.yaml](../configs/joint_prelim_0910_midrun_visalpha1.yaml)

这组配置适合看 visibility 如何影响融合权重。

### 6.3 recall-oriented 分支

- [configs/joint_prelim_0910_midrun_recallfix.yaml](../configs/joint_prelim_0910_midrun_recallfix.yaml)
- [configs/joint_prelim_0910_midrun_recallfix_calib.yaml](../configs/joint_prelim_0910_midrun_recallfix_calib.yaml)

这组配置重点解决 proposal recall 不足的问题。`recallfix_calib` 是当前更平衡的 recall-oriented inference 配置：它保留了提高 recall 的主要收益，同时通过 score calibration、score floor 与 NMS 控制 proposal 数量和 precision 损失。

### 6.4 记忆补框探索

- [configs/joint_prelim_0910_midrun_permfix.yaml](../configs/joint_prelim_0910_midrun_permfix.yaml)

这组配置对应 object permanence / memory rescue 方向：当当前帧 detector 证据较弱时，尝试从短时记忆中补少量 proposal。它属于后续可以继续验证的探索方向。

### 6.5 排序监督探索

- [configs/joint_prelim_0910_midrun_rankfix.yaml](../configs/joint_prelim_0910_midrun_rankfix.yaml)

这组配置对应 ranking-aware proposal supervision：让匹配 GT 的 proposal 在同图同类候选里排到未匹配 proposal 前面。它主要针对 recall-oriented 分支带来的 precision 下降问题，因为 AP50 最终看的是排序后的 precision-recall 曲线。

---

## 7. 现阶段结论与方向判断

当前项目已经能支持一条完整实验闭环：

- 数据转换
- 数据读取
- YOLO proposal 产生
- proposal-level 图像特征
- proposal-level LiDAR 统计
- visibility-aware fusion
- temporal proposal memory
- 训练
- detector-driven 评测
- 分桶指标与可视化

现阶段比较明确的判断是：

- 主线应该继续围绕 proposal-level multimodal refinement 展开。
- 评测必须坚持 detector/proposal-driven，不能退回只看 GT-box oracle 的结果。
- visibility 信息有价值，但不是当前唯一瓶颈。
- proposal recall 是重要瓶颈，recall-oriented branch 值得保留。
- 如果要把 recall 分支继续做深，重点不应只是调 inference 阈值，而应继续验证 ranking-aware loss，让训练目标更直接地学习 proposal 排序。
- object permanence / memory rescue 是自然的下一步，但需要严格控制补框数量和误检。

---


## 8. 后续规划

### 8.1 稳定主线实验

继续维护并对比以下主线：

- `yolo_only`
- `yolo_lidar_static`
- `yolo_lidar_visibility`
- `yolo_lidar_visibility_temporal`
- `yolo_lidar_visibility_perm`

每次实验都要记录：

- 数据 subset
- YOLO 权重
- joint config
- dataset config
- checkpoint
- variants
- AP50 / precision / recall / visibility buckets

### 8.2 深入 recall-oriented 方法

当前 recall-oriented 分支已经说明“增加可用候选”有价值。下一步更值得做的是：

- 比较 ranking-aware loss 的收益
- 让 head 更稳定地把好 proposal 排前面
- 减少单纯依靠 inference 阈值和 NMS 微调
- 对低可见性目标单独分析 recall 与 precision

### 8.3 验证 memory rescue / object permanence

后续可以继续验证：

- 历史 proposal 什么时候应该补回当前帧
- 每帧最多补几个框更合理
- survival score 是否可靠
- next-box prediction 是否能提高遮挡后的恢复能力
- memory rescue 是否会引入过多误检

### 8.4 增强可视化和失败分析

建议把 failure case 分成几类：

- detector 根本没给出候选
- 候选有了但排序太低
- LiDAR 太稀疏
- visibility 判断错误
- temporal memory 匹配错误
- box refine 把框修偏

这会帮助团队判断下一步该改模型、改 loss、改 proposal 策略，还是改数据。

---

## 9. 最后记住这句话

这个项目的核心不是“把所有模块都堆上去”，而是：

> 围绕 proposal，把遮挡场景中的图像证据、LiDAR 证据和短时历史证据组织成一个可训练、可评测、可解释的恢复检测闭环。

新成员只要先抓住这条线，就不会迷路。
