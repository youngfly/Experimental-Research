# PosFusion — 姿态可控文生视频（Wan 基座，融合策略可切换）

> 基于 **Wan（Wan2.1 / Wan2.2）** 的姿态可控文生视频。Wan 原本不懂"人体姿态"——本项目的全部价值
> 在于把姿态作为条件**注入视频潜变量**这一整条原创路径。

"pos" = **pose（人体姿态）**。下游给定一个由 DWPose 提取的骨架序列，模型在文本提示之外额外受骨架约束，
生成与指定动作一致的人物视频。

姿态条件化提供两种**相互独立、互不混合**的融合策略，默认走轻量门控融合，可按需在训练入口切换。

---

## 1. 两种融合策略（核心创新，可自由切换）

两种策略均由 `human_fusion_net.py` 中的独立模块实现，通过训练入口的 `--fusion_mode` 选择，
**默认走门控融合**：

| 策略 | 模块 | 定位 | 机制 | 额外参数 | 时间维 |
|------|------|------|------|----------|--------|
| `gated`（默认） | `FusionModel3` | 轻量门控（原创） | `v = v * (1 + σ(pose) · w)`，把姿态 latent 当可学习乘性门控去调制视频 latent | 仅 1 个标量 `weight` | 逐元素，直接作用于 4D `[B,C,F,H,W]` |
| `deformable` | `FusionModel2` | 重型备选 | 可变形交叉注意力（Deformable Cross-Attention），姿态↔视频双向交互，含 Sine 位置编码 + FFN | 一整套注意力权重 | 逐帧 2D（训练时把 `F` 折入 batch） |

**门控融合（FusionModel3）** 是最轻量的条件化方式：不加 ControlNet 分支、不给 UNet 增加通道、几乎零额外算力，
是最易插拔的"姿态潜变量门控"。

**可变形注意力融合（FusionModel2）** 是表达能力更强的重型方案：姿态与视频 token 之间做可变形交叉注意力，
交互更充分，但算力与显存开销更大。其可变形注意力内核已用**纯 PyTorch 自包含实现**（见 §4），
不再依赖 `mmcv` 的 CUDA 扩展即可运行。

---

## 2. 目录结构

```
PosFusion/
├── human_t2v.py            # 训练/数据预处理入口（默认 gated 融合，行为不变）
├── train_switchable.py     # 可切换融合的训练入口，--fusion_mode {gated,deformable}
├── human_fusion_net.py     # 融合模块（FusionModel3 / FusionModel2 / TemporalChannelReducer / 初始化与注意力内核）
├── data_merge.py           # 数据集整理工具
├── download_model.py       # 模型下载
├── dwpose_utils/           # DWPose 检测器 + PoseNet（骨架→latent）
│   ├── dwpose_detector.py  #   DWPose 抽取 + 帧间仿射对齐
│   ├── pose_net.py         #   PoseNet：骨架图 → 同网格 latent
│   ├── onnxdet.py / onnxpose.py / wholebody.py / util.py
├── human_train.sh          # 训练示例（full 微调，gated）
├── human_process.sh        # 数据预处理示例
├── data_process.sh         # 数据预处理示例（入口 human_t2v.py）
├── train_switchable.sh     # 可切换融合训练示例
└── pipeline/               # （空，预留）
```

---

## 3. 环境依赖

- Python 3.10+，PyTorch 2.x（训练在 Linux 节点 `/home/yangyiran` 上跑，本机桌面仅用于代码编辑）
- [DiffSynth-Studio](https://github.com/modelscope/DiffSynth-Studio)（`WanVideoPipeline` / `ModelManager`）
- `peft`、`lightning`、`diffusers`、`decord`、`imageio`、`opencv-python`、`torchvision`
- `dwpose` 相关（`onnxruntime` + DWPose 权重）
- **无需 `mmcv`**：`FusionModel2` 的可变形注意力已用纯 PyTorch 实现（见 §4），deformable 模式不要求安装 mmcv 的 CUDA 扩展。

> ⚠️ 脚本里仍含硬编码路径（如 `/home/yangyiran/...`、`/nas`）。迁移到新机器时请替换为本地路径，
> 或改成通过命令行参数 `--dataset_path / --dit_path / --pose_path` 传入（示例脚本已用参数化形式）。

---

## 4. FusionModel2 的可变形注意力实现说明

`FusionModel2` 的可变形交叉注意力在 `human_fusion_net.py` 顶部用**纯 PyTorch 自包含实现**提供，
不依赖 `mmcv` 的 CUDA 扩展：

- `constant_init` / `xavier_init`：参数初始化器
- `build_norm_layer` / `build_feedforward_network` / `build_conv_layer`：与 mmcv 接口兼容的构建器 shim
- `multi_scale_deformable_attn_pytorch`：可变形注意力的纯 Python 参考内核（`F.grid_sample` 双线性采样）
- `Deformable_AT.forward` 始终调用该 Python 内核（未引入 CUDA 扩展分支）
- `FusionModel2.__init__` 已补上 `self.bn_momentum`

> 若以后安装 mmcv 并想用更快的 CUDA 内核，删除该 shim 块、改回 `ext_module` 导入即可，无需改其它逻辑。

---

## 5. 快速开始

### 5.1 数据预处理（一次性，两种融合共用）

把视频抽成 VAE latent + prompt embedding，并缓存到 `.tensors.pth`（训练时在线算姿态，不预存巨大 pose latent）：

```bash
bash human_process.sh
# 等价于：
python human_t2v.py --task data_process \
  --dataset_path <DATA> --text_encoder_path <T5> --vae_path <VAE> \
  --tiled --num_frames 81 --height 480 --width 832
```

### 5.2 训练（切换融合策略）

**默认门控融合（与改造前完全一致）：**

```bash
bash human_train.sh
# 或显式：
python human_t2v.py --task train --dit_path <DIT> --pose_path <POSENET> \
  --train_architecture full --steps_per_epoch 1000 --max_epochs 2 --learning_rate 1e-4
```

**可变形注意力融合：**

```bash
bash train_switchable.sh
# 等价于：
python train_switchable.py --task train --fusion_mode deformable \
  --dit_path <DIT> --pose_path <POSENET> \
  --train_architecture full --steps_per_epoch 1000 --max_epochs 2 --learning_rate 1e-4
```

`train_switchable.py` 复用了 `human_t2v.py` 的数据类、姿态抽取与训练循环，仅通过 `--fusion_mode`
决定构建哪个融合模块；两种模式的数据预处理步骤完全相同。

---

## 6. 融合策略切换的实现要点

- `LightningModelForTrain.__init__` 新增 `fusion_mode="gated"` 参数，按模式构建 `FusionModel3` 或 `FusionModel2`。
- 训练步中通过 `_apply_fusion(pose_latents, latents)` 调用融合：
  - `gated`：`FusionModel3` 直接作用于 4D latent `[B, C, F, H, W]`，逐元素门控。
  - `deformable`：`FusionModel2` 面向逐帧 2D 特征，故先把时间维 `F` 折入 batch（`reshape(B*F, C, H, W)`），
    跑完注意力后再 `reshape` 回 `[B, C, F, H, W]`。

---

## 7. TODO / 注意事项

- [ ] **Deformable 路径的数值烟雾测试**：本机无 torch，未做前向数值验证；请在训练节点用极小 batch（如 `steps_per_epoch=2`）先跑通 `FusionModel2` 的前向与反向，确认无 NaN/形状错误。
- [ ] `FusionModel2` 目前 `embed_dims=16`、`num_heads=8` → 每头维度仅 2，属研究原型配置，可按需调大 `embed_dims` 或调小 `num_heads`。
- [ ] `FusionModel2` 对时间维是"逐帧独立"处理（未做帧间注意力），若需时序一致性可在此基础上加 Temporal Self-Attention。
- [ ] 硬编码路径待参数化；`fea_vis/` 为调试可视化产物，可忽略。
