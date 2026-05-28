# DGNN / PCOR

Proposal-Centric Occlusion Recovery Detection for complex traffic scenes.

本仓库当前主线是 **proposal-centric 多模态时序恢复检测**：先用 YOLO 产生候选框，再围绕每个候选框融合图像局部特征、LiDAR 局部几何证据、visibility 信息和短时历史记忆，输出更可靠的检测分数和边框修正。

## 当前状态

- 核心方向：detector proposal 驱动的遮挡恢复检测。
- 核心模型：[pcor/multimodal_head.py](pcor/multimodal_head.py) 中的 `ProposalMultimodalHead`。
- 数据对象：nuScenes 转换后的 proposal-centric pair dataset。
- 主要训练入口：[scripts/train_multimodal.py](scripts/train_multimodal.py)。
- 主要评测入口：[scripts/eval_proposals.py](scripts/eval_proposals.py)。
- 新成员入门文档：[docs/new_member_project_guide.md](docs/new_member_project_guide.md)。

## 项目结构

```text
configs/      实验配置与数据配置
docs/         当前说明文档、运行手册和入门材料
pcor/         proposal-centric 核心 Python 模块
scripts/      数据转换、训练、评测、可视化脚本
tests/        单元测试
```

实验输出、权重、数据集、缓存和 Office 导出文件不进入 Git；这些内容应保留在本地、服务器或专门的 artifact 存储中。

## 快速开始

安装依赖：

```bash
pip install -r requirements.txt
```

如果 PyTorch CUDA wheel 安装失败，请先按本机 CUDA 版本单独安装 PyTorch / torchvision / torchaudio，再安装其余依赖。

运行测试：

```bash
python -m pytest
```

查看评测入口：

```bash
python scripts/eval_proposals.py --help
```

查看训练入口：

```bash
python scripts/train_multimodal.py --help
```

## 推荐阅读

1. [docs/new_member_project_guide.md](docs/new_member_project_guide.md)
2. [docs/model_architecture_and_flow.md](docs/model_architecture_and_flow.md)
3. [docs/prelim/server_runbook.md](docs/prelim/server_runbook.md)
4. [docs/research_assessment_2026_05_29.md](docs/research_assessment_2026_05_29.md)
5. [configs/joint_prelim_0910_midrun.yaml](configs/joint_prelim_0910_midrun.yaml)
6. [configs/joint_prelim_0910_midrun_recallfix_calib.yaml](configs/joint_prelim_0910_midrun_recallfix_calib.yaml)
7. [configs/joint_prelim_0910_midrun_rankfix.yaml](configs/joint_prelim_0910_midrun_rankfix.yaml)

## 协作原则

- 新实验优先通过新增配置表达，不直接把临时逻辑写死进训练脚本。
- 评测坚持 detector/proposal-driven，避免只看 GT-box oracle。
- 每次实验记录 dataset config、joint config、YOLO 权重、checkpoint、variant 和指标。
- 新增公共逻辑时同步补最小测试。
- 历史答辩材料、阶段过程材料、缓存和机器相关路径不要作为当前主线文档使用。
