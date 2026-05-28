# Proposal-Centric Multimodal Architecture And Flow

本文档只描述当前主线，不包含历史分支。

## 1. 目标

项目关注的问题是：当目标被遮挡、图像证据变弱时，如何利用 proposal 局部图像特征、LiDAR 局部几何证据和短时历史信息，提升检测与恢复能力。

当前主线是：

```text
YOLO proposals
  -> ROIAlign image feature
  -> proposal-level LiDAR stats
  -> geometry / score / class meta
  -> visibility-aware fusion
  -> temporal proposal memory
  -> score refine + box refine
```

## 2. 模块流

```mermaid
flowchart LR
    A["Image"] --> B["YOLO Detector"]
    B --> C["Proposals"]
    A --> D["Backbone Feature Map"]
    C --> E["ROIAlign Image Feature"]
    F["LiDAR Sweeps / Points"] --> G["Projected Local LiDAR Stats"]
    C --> G
    C --> H["Proposal Geometry / Score / Class Meta"]
    E --> I["Visibility Head"]
    G --> J["Fusion Gate"]
    H --> J
    I --> J
    J --> K["Temporal Proposal Memory"]
    K --> L["Refined Score / Box"]
```

## 3. 数据流

### 3.1 数据转换

[convert_nuscenes_to_proposal_yolo.py](../scripts/convert_nuscenes_to_proposal_yolo.py) 负责把 nuScenes 转成当前仓库可直接读取的 proposal-centric 数据组织。

转换后的每个场景目录至少包含：

- `images/`: 图像
- `labels/`: YOLO 标签
- `ids/`: 与标签逐行对齐的实例 ID
- `visibility/`: 遮挡或可见性 token
- `meta/`: 标定、姿态、LiDAR 文件路径等 frame 元数据

### 3.2 Dataset

[pair_dataset.py](../pcor/data/pair_dataset.py) 负责：

- 读取相邻帧图像和标签
- 读取 ID 与 visibility
- 按需加载 LiDAR 点和投影结果
- 在 `collate_pair` 中拼出训练和评测所需 batch

当前 batch 里的关键字段包括：

- `img0`, `img1`
- `gt0`, `gt1`
- `ids0`, `ids1`
- `vis0`, `vis1`
- `meta0`, `meta1`
- `lidar0`, `lidar1`
- `lidar_uv0`, `lidar_uv1`

## 4. 训练流

[train_multimodal.py](../scripts/train_multimodal.py) 是当前训练入口。

训练阶段的主要步骤：

1. YOLO 产生 detector proposals
2. 从 hook 到的 feature map 上做 ROIAlign
3. 用 proposal 2D box 对齐 LiDAR 局部区域
4. 构造 visibility、geometry、proposal score 等辅助输入
5. 送入 [multimodal_head.py](../pcor/multimodal_head.py)
6. 输出 refined score、box delta、visibility logits
7. 用 proposal refinement loss 与可选 ranking-aware loss 完成训练

## 5. 模型结构

[multimodal_head.py](../pcor/multimodal_head.py) 是当前模型核心。

关键子模块：

- `image projection`: 把 ROI 图像特征映射到统一维度
- `lidar projection`: 把 LiDAR 局部统计映射到统一维度
- `meta projection`: 编码几何与 proposal 元信息
- `visibility head`: 预测当前 proposal 的遮挡等级
- `fusion gate`: 学习图像与 LiDAR 的信任权重
- `TemporalProposalMemory`: 读取最近 2 到 4 帧历史特征
- `score head` 和 `box head`: 输出 proposal refine 结果

## 6. 几何与 proposal 公共工具

[proposals.py](../pcor/proposals.py) 负责 proposal 级公共逻辑：

- YOLO 结果转 proposal
- GT 到 proposal 的分配
- box delta 编码和解码
- proposal 匹配
- visibility bucket 映射

[lidar_utils.py](../pcor/lidar_utils.py) 负责 LiDAR 局部证据提取：

- 点投影后的局部裁取
- proposal 对应 frustum 或近似局部区域统计
- 点数、深度、稀疏度、高度范围等特征构造

## 7. 评测流

[eval_proposals.py](../scripts/eval_proposals.py) 是当前评测入口。

主评测不是 GT-box oracle，而是 detector/proposal 驱动。它支持：

- `yolo_only`
- `yolo_image_refine`
- `yolo_lidar_static`
- `yolo_temporal_only`
- `yolo_lidar_visibility`
- `yolo_lidar_visibility_temporal`
- `yolo_lidar_visibility_perm`

默认输出包括：

- proposal precision / recall
- proposal recall
- `AP50`
- visibility bucket 分桶结果
- 简单 failure analysis

## 8. 配置入口

推荐先看下面几个当前实验配置：

- [joint_prelim_0910_midrun.yaml](../configs/joint_prelim_0910_midrun.yaml)
- [joint_prelim_0910_midrun_recallfix_calib.yaml](../configs/joint_prelim_0910_midrun_recallfix_calib.yaml)
- [joint_prelim_0910_midrun_permfix.yaml](../configs/joint_prelim_0910_midrun_permfix.yaml)
- [joint_prelim_0910_midrun_rankfix.yaml](../configs/joint_prelim_0910_midrun_rankfix.yaml)
- [pair_dataset_prelim_0910_midrun.yaml](../configs/pair_dataset_prelim_0910_midrun.yaml)
- [yolo_dataset_prelim_0910_fullcover.yaml](../configs/yolo_dataset_prelim_0910_fullcover.yaml)

最关键的配置块通常是：

- `proposal_head`
- `proposal_training`
- `temporal_memory`
- `feature_hook`
- `evaluation`

## 9. 推荐阅读顺序

如果你第一次看这个仓库，建议顺序如下：

1. [project_note_for_cv_beginners.md](../docs/project_note_for_cv_beginners.md)
2. [joint_full.yaml](../configs/joint_full.yaml)
3. [pair_dataset.py](../pcor/data/pair_dataset.py)
4. [proposals.py](../pcor/proposals.py)
5. [lidar_utils.py](../pcor/lidar_utils.py)
6. [multimodal_head.py](../pcor/multimodal_head.py)
7. [train_multimodal.py](../scripts/train_multimodal.py)
8. [eval_proposals.py](../scripts/eval_proposals.py)

## 10. 一句话总结

这个工程现在不是“围绕关系图做分析”，而是“围绕 detector proposal 做多模态恢复检测”：

- proposal 负责定位问题载体
- LiDAR 负责补局部几何证据
- visibility gate 负责决定该信谁
- temporal memory 负责在遮挡时借历史信息做 refine
