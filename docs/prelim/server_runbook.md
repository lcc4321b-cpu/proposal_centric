# 当前实验运行手册

本文档只保留当前仍有用的运行入口和约定，不记录阶段排错过程，也不绑定某台机器的绝对路径。

## 0. 协作约定

正式训练和 GPU 评测只在远程服务器执行，当前统一使用 SSH 别名 `liangyu`。本地工作区只用于代码编辑、小规模测试、文档维护和必要的下载中转。

服务器上推荐使用 GitHub 干净克隆作为实验工作区；历史非 Git 目录只作为数据、权重和旧结果来源，避免继续在其中改源码。

## 1. 环境变量

运行数据转换、训练或评测前，至少设置：

```bash
export NUSCENES_ROOT=/abs/path/to/nuscenes
export DEVICE=cuda:0
```

如果已有训练好的 YOLO 权重，再设置：

```bash
export YOLO_WEIGHTS=/abs/path/to/yolo_best.pt
```

如果需要直接读取 nuScenes 归档包，相关路径通过脚本参数显式传入，不要写死在代码或文档里。

## 2. 数据转换

入口：

```bash
python scripts/convert_nuscenes_to_proposal_yolo.py --help
```

常用输出位置：

```text
runs_prelim/proposal_yolo_nuscenes_0910_smoke/
runs_prelim/proposal_yolo_nuscenes_0910_shortrun/
runs_prelim/proposal_yolo_nuscenes_0910_midrun/
runs_prelim/proposal_yolo_nuscenes_0910_fullcover/
```

转换后建议先做 dataset smoke check：

```bash
python scripts/smoke_pair_dataset.py \
  --dataset_cfg configs/pair_dataset_prelim_0910_midrun.yaml \
  --split all \
  --out_json runs_prelim/dataset_smoke_0910_midrun.json
```

## 3. 训练

当前主训练入口：

```bash
python scripts/train_multimodal.py \
  --joint_cfg configs/joint_prelim_0910_midrun.yaml \
  --dataset_cfg configs/pair_dataset_prelim_0910_midrun.yaml \
  --yolo_weights "$YOLO_WEIGHTS" \
  --yolo_data configs/yolo_dataset_prelim_0910_fullcover.yaml \
  --device "$DEVICE"
```

推荐先从 `midrun` 配置理解训练闭环，再考虑 `fullcover`。

常用配置：

- `configs/joint_prelim_0910_midrun.yaml`
- `configs/joint_prelim_0910_midrun_recallfix.yaml`
- `configs/joint_prelim_0910_midrun_recallfix_calib.yaml`
- `configs/joint_prelim_0910_midrun_permfix.yaml`
- `configs/joint_prelim_0910_midrun_rankfix.yaml`

## 4. 评测

当前主评测入口：

```bash
python scripts/eval_proposals.py \
  --dataset_cfg configs/pair_dataset_prelim_0910_midrun.yaml \
  --joint_cfg configs/joint_prelim_0910_midrun_recallfix_calib.yaml \
  --ckpt /abs/path/to/ckpt_ep1.pt \
  --split val \
  --device "$DEVICE" \
  --yolo_weights "$YOLO_WEIGHTS" \
  --yolo_data configs/yolo_dataset_prelim_0910_fullcover.yaml \
  --proposal_source detector \
  --variants yolo_only,yolo_lidar_static,yolo_lidar_visibility,yolo_lidar_visibility_temporal \
  --out_json runs_prelim/prelim_eval_0910_midrun.json \
  --frames_json runs_prelim/prelim_frames_0910_midrun.json
```

可用 variant 以 `scripts/eval_proposals.py` 中的 `VARIANT_SPECS` 为准。

## 5. 可视化

```bash
python scripts/render_prelim_results.py \
  --eval_json runs_prelim/prelim_eval_0910_midrun.json \
  --frames_json runs_prelim/prelim_frames_0910_midrun.json \
  --dataset_smoke_json runs_prelim/dataset_smoke_0910_midrun.json \
  --runs_dir runs_prelim \
  --output_dir docs/prelim/current_eval \
  --before_variant yolo_only \
  --after_variant yolo_lidar_visibility_temporal
```

## 6. 输出管理

以下内容属于实验产物，不应提交到 Git：

- `runs_prelim/`
- `runs_joint/`
- `*.pt`
- `*.sqlite`
- 评测 JSON、可视化图片和导出的 PPT

需要共享时，放到团队约定的服务器目录或 artifact 存储，并在实验记录中写清楚路径、配置和 checkpoint。
