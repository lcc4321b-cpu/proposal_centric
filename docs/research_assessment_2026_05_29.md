# 2026-05-29 方法评估与下一步实验计划

本文档面向项目组内部讨论，只记录当前判断、候选思路和下一轮实验计划。

## 1. 对现有 idea 的判断

当前 proposal-centric 主线是合理的，理由有三点：

1. 它避开了从零搭建完整 3D/BEV 检测系统的高成本，把问题压到 proposal 级别，适合当前数据和算力条件。
2. 它与 CLOCs 的候选级多模态融合思想一致：在检测候选层面融合不同模态，可以低成本利用几何与语义一致性。
3. 它与 ByteTrack 的遮挡处理直觉一致：低分候选不应过早丢弃，尤其是遮挡目标；应该让时序或外部证据帮助区分真目标和背景。

现阶段最关键的瓶颈不是“有没有更多模块”，而是：

- recall-oriented 分支放宽候选后，proposal 数量上升，precision 容易下降。
- AP50 对排序非常敏感，但原训练主要是 pointwise BCE，没有直接优化“真 proposal 排在假 proposal 前面”。
- visibility 与 temporal memory 有价值，但如果好候选排序不稳，后续融合收益会被淹没。

因此，下一步优先做 ranking-aware proposal supervision，而不是继续堆 visibility loss。

## 2. 当前关键基线

当前最有参考价值的是 `09/10 midrun`、`max_pairs=40` 的同协议对比：

| 配置/variant | AP50 | precision | recall | proposals |
| --- | ---: | ---: | ---: | ---: |
| `visfix / yolo_lidar_visibility` | 0.2371 | 0.6620 | 0.2497 | 284 |
| `recallfix32 / yolo_lidar_visibility` | 0.2601 | 0.2434 | 0.3054 | 945 |
| `recallfix_calib` | 0.2594 | 0.2892 | 0.3015 | 785 |
| `permfix / yolo_lidar_visibility_temporal` | 0.2620 | 0.2772 | 0.3015 | 819 |

这组数字说明：放宽候选确实提高了 AP50 和 recall，但误检显著增加。下一步的核心目标是保住 recall-oriented 分支的召回收益，同时通过更好的排序和校准恢复 precision。

## 3. 同类问题里的有效思路

### 3.1 候选级多模态融合

CLOCs: Camera-LiDAR Object Candidates Fusion for 3D Object Detection  
https://arxiv.org/abs/2009.00784

可借鉴点：

- 不一定要做重型 BEV 融合。
- 候选级融合可以利用 2D/3D 候选之间的几何与语义一致性。
- 适合用作我们 proposal-level LiDAR stats + image ROI 的理论支撑。

### 3.2 保留低分候选并用时序证据筛选

ByteTrack: Multi-Object Tracking by Associating Every Detection Box  
https://arxiv.org/abs/2110.06864

可借鉴点：

- 遮挡目标经常是低分候选。
- 过早阈值截断会造成漏检和轨迹断裂。
- 与其直接丢弃低分框，不如用历史相似性或短时记忆判断它是否是真目标。

### 3.3 软关联式传感器融合

TransFusion: Robust LiDAR-Camera Fusion for 3D Object Detection with Transformers  
https://arxiv.org/abs/2203.11496

可借鉴点：

- 强行硬投影匹配在图像退化或标定偏差下容易脆弱。
- 更稳的做法是让模型自适应决定何时、何处取图像信息。
- 我们当前 visibility-aware fusion gate 是轻量版本，后续可以考虑更强的 attention-style proposal fusion。

### 3.4 让训练目标靠近 AP 排序

AP-Loss / aLRP / Learning-to-Rank Proposals 相关工作：

- https://arxiv.org/abs/1904.06373
- https://arxiv.org/abs/2009.13592
- https://openaccess.thecvf.com/content_ICCV_2019/html/Tan_Learning_to_Rank_Proposals_for_Object_Detection_ICCV_2019_paper.html

可借鉴点：

- 检测评测看的是排序后的 precision-recall 曲线。
- 单独用分类 BCE 不一定能学到最适合 AP 的排序。
- 对 proposal 做 pairwise/listwise ranking supervision 是当前项目最自然的改进。

## 4. 已落地的第一步改进

新增 `proposal_ranking_loss`：

- 位置：[../pcor/losses.py](../pcor/losses.py)
- 训练接入：[../scripts/train_multimodal.py](../scripts/train_multimodal.py)
- 测试：[../tests/test_losses.py](../tests/test_losses.py)
- 配置：[../configs/joint_prelim_0910_midrun_rankfix.yaml](../configs/joint_prelim_0910_midrun_rankfix.yaml)

它在同一图像、同一类别内构造正负 proposal pair，让匹配 GT 的 proposal 排在未匹配 proposal 前面。默认旧配置不启用，只有配置 `ranking_lambda > 0` 时才生效。

下一轮优先比较：

- baseline: `joint_prelim_0910_midrun_recallfix_calib.yaml`
- new: `joint_prelim_0910_midrun_rankfix.yaml`

核心观察：

- AP50 是否提高
- proposal precision 是否恢复
- low visibility bucket 是否受益
- proposal_total 是否保持可控

## 5. 后续可尝试但不应抢先做重的方向

1. 更强的 hard-negative mining  
   只对当前分数最高、最容易误排在前面的负样本做 ranking。

2. visibility-weighted ranking  
   对低可见性正样本加权，避免模型继续偏向容易看清的目标。

3. temporal object permanence  
   继续验证 `yolo_lidar_visibility_perm`，但需要严格控制每帧补框数量。

4. soft association fusion  
   对 proposal 内 LiDAR 与 image evidence 做更细粒度的注意力融合，而不是只用统计特征。

5. score calibration sweep  
   在 rankfix 训练后重新扫 `head_score_detector_power`、`head_score_head_power`、`head_post_score_floor` 和 `head_post_nms_iou`。

## 6. 当前执行状态

远程训练机已统一使用 SSH 别名 `liangyu`。项目协作约定如下：

- 本地工作区用于代码编辑、文档维护、小规模单元测试和必要的外网下载中转。
- 所有训练与 GPU 评测都在远程服务器执行。
- 远程新实验使用 GitHub 干净克隆，不直接修改历史非 Git 工作区。
- 旧实验产物只作为数据、权重和历史指标来源，不作为继续开发的源码基准。

当前第一轮 `rankfix` 实验已在远程启动：

- GitHub commit: `655e45f feat: add proposal ranking supervision`
- remote worktree: `/home/liangyu/projects/dgnn/proposal_centric`
- config: `configs/joint_prelim_0910_midrun_rankfix.yaml`
- dataset config: `configs/pair_dataset_prelim_0910_midrun.yaml`
- output: `runs_prelim/multimodal_0910_midrun_rankfix`

第一轮训练结束后，按下面顺序继续：

1. 评测 `rankfix` checkpoint。
2. 与 `recallfix_calib`、`permfix` 的同协议 `m40` 指标对比。
3. 若 AP50 或 precision 有提升，继续扫 `ranking_lambda` 与 score calibration。
4. 若提升不明显，先看训练日志里的 ranking loss 尺度，再决定调小/调大排序损失或换 hard-negative mining。
