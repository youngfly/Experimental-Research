# Research · 多模态生成 / 视频扩散 / 大模型 实验研究集合

> ## ⚠️ 实验性科研项目声明
>
> 本仓库是作者个人的 **实验性科研集合**，用于探索 **视频生成、多模态（视频+音频）生成、视频扩散蒸馏加速、大模型训练** 等方向。
>
> **请务必注意：**
> - 各子项目大多处于 **研究原型 / 进行中（WIP）** 状态，**不保证实验一定成功**，也不保证结果可复现。
> - 代码里普遍存在 `TODO`、调试残留（`print` 语句、NaN 兜底）、未经充分验证的假设与设计，部分路径可能跑不通或需要手动修补。
> - 配置与脚本中大量使用 **实验机的绝对路径**（如 `/home/yangyiran`、`/nas`、`/mnt`），迁移到其它机器必须全文替换。
> - 请在理解原理、自行评估风险的前提下使用；不要将其当作稳定的生产级工具或库。

本目录（`C:\Users\admin\Desktop\research`）按研究方向拆分为若干 **相互独立、可单独运行** 的子项目，便于并行实验与横向对比。根目录本身没有统一的构建系统，需在各自子目录内运行。

---

## 子项目一览

| 目录 | 方向 | 一句话说明 | 状态 |
|------|------|-----------|------|
| `PosFusion/` | 姿态可控视频生成 | 基于 Wan（Wan2.1/2.2）+ DWPose 的人体姿态可控文生视频，支持门控 / 可变形注意力两种可切换融合 | 实验性 |
| `STP/` | 视频潜扩散实验 | 基于 text-to-video-ms-1.7b 的文生视频潜扩散，冻结 2D SD 注入时序层，对比多种时空融合结构 | 实验性 |
| `Thanos/` | 文生视频 + 音频多模态 | 自研 MLDM（Motion Latent Diffusion Model），文本一次扩散同时生成视频与音频 | 实验性 / WIP |
| `VideoDistill/` | 视频扩散少步数蒸馏 | 基于 Wan2.1 的少步数（1–4 步）因果流式蒸馏框架，自研 MDMD 多轨迹蒸馏 | 实验性 |
| `Llm/` | 大模型训练与微调 | 三套 LLM 继续预训练 / SFT / DPO 实验（手写 Tiny-LLM + Qwen2.5 / Qwen3 系列） | 实验性 |

---

## 各子项目详解

> 每个子项目均有独立的 `README.md` 详述内部结构、用法与已知限制；以下仅作总览与**核心创新点**提示。

### 1. `PosFusion/` — 姿态可控视频生成（融合策略可切换）
- 思路：在 **Wan（WanVideoPipeline, diffsynth）** 文生视频主干上，注入 **人体姿态** 作为控制条件，实现“按指定动作生成人物视频”。
- **核心创新**：
  - **Pose-Gated Latent Fusion（`FusionModel3`）**——DWPose 骨架经 PoseNet 编码成与视频潜变量同网格的 latent，以 `videos * (1 + sigmoid(poses) * w)` 的 **乘性门控** 调制视频潜变量，不增加 UNet 通道、几乎零额外算力。
  - **可切换的 Deformable Cross-Attention 融合（`FusionModel2`）**——已用纯 PyTorch 内核替换原 `mmcv` 的 CUDA 扩展依赖，使其可脱离 mmcv 运行。
- 关键模块：`dwpose_utils/`（DWPose）、`human_fusion_net.py`（`FusionModel3`/`FusionModel2` + `TemporalChannelReducer` Conv3d）、`train_switchable.py`（`--fusion_mode {gated,deformable}`）、`human_t2v.py`、`data_merge.py`。
- 详见 **`PosFusion/README.md`**。

### 2. `STP/` — 视频潜扩散（VLDM）实验
- 基座：阿里 **text-to-video-ms-1.7b**（`damo-vilab`），UNet3DConditionModel。
- **核心创新**：
  - **高效 3D 动画化**：冻结预训练 2D SD UNet，只训练注入的 **时序层**（`temp_convs` / `temp_attentions` / `time_*samplers`）。
  - **`time_spatial_fuse`（1×1 Conv2d）** 做空间 / 时序末层融合。
  - **4 种可切换融合结构** 做消融对比：`vldm_ours`（双流并行）/ `vldm_parallel`（并行）/ `vldm_series`（串行，默认）/ `vldm_series_varinet`（1D 时序卷积）。
- 关键脚本：`train.py` / `train.sh`（accelerate 多机多卡）、`test.py`、`My_Dataset.py`、`config/`。
- 详见 **`STP/README.md`**。

### 3. `Thanos/` — 文生视频 + 音频多模态（MLDM）
- 自研 **MLDM（Motion Latent Diffusion Model）**，从文本一次扩散**同时生成视频与音频**（“响指”即生成媒体）。
- **核心创新**：单一 **4D（时空）UNet** 对「视频 4ch + 音频 8ch」拼接的 12ch 潜变量做**联合去噪**；video / audio 双流并行，每个 block 通过跨注意力交互；音频经 VAE + SpeechT5HiFiGan 解码。v2（`mldm2`）把 v1 的三路全并行改为「空间 / 时序串行 + 音频并行」以缓解显存。文本编码器用 ChineseCLIP。
- 关键模块：`mldm/` / `mldm2/`（4D UNet + pipeline）、`train.py` / `test.py`、`lmdb_dataset.py`、`dataprocess/`、`config/`。
- 状态：WIP（仓库内 `readme.md` 为进度笔记）。
- 详见 **`Thanos/README.md`**。

### 4. `VideoDistill/` — 视频扩散少步数蒸馏与流式生成
- 面向 **Wan2.1（1.3B / 14B）** 的少步数蒸馏 + 因果流式生成框架，把 50 步扩散蒸馏成 **1–4 步** 生成器，支持无限长度、边生成边播放。
- **核心创新**：
  - **自反馈反向模拟（Backward Simulation）** 消除 train-inference gap，蒸馏阶段**无需真实视频数据集**。
  - 因果流式 + 块级 **KV Cache**（`num_frame_per_block` 自回归）。
  - 统一多蒸馏目标：**DMD / CausVid / SiD / GAN / ODE**。
  - **MDMD（自研，ours）**——多去噪步轨迹按 `[0.4,0.3,0.2,0.1]` 加权聚合 + 固定多阶段步数的 DMD 变体。
  - 双向 vs 因果双管线；长视频首帧重编码一致性；实时流式 Web 演示（TAEHV / TensorRT VAE / FP8 / `torch.compile`）。
- 关键入口：`train.py`、`inference.py`、`evaluate.py`（VBench）、`demo.py`；`model/`（蒸馏目标）、`pipeline/`（训练/推理管线）、`configs/`。
- 详见 **`VideoDistill/README.md`**。

### 5. `Llm/` — 大模型训练与微调实验集合
- 三套 LLM 训练实验，统一 **ChatML** 模板、DeepSpeed ZeRO-2 bf16 多卡：
  - `llama2/`——手写 **Tiny-LLM**（RMSNorm + RoPE + SwiGLU + FlashAttn + 权重共享），自训 BPE tokenizer，`pretrain.py` / `sft.py` 自定义 Dataset + 余弦 LR + bf16。
  - `mini_qwen/`——**Qwen2.5-0.5B-Instruct** 三阶段（PT / SFT / DPO，HF Trainer + TRL），已自带详细 README。
  - `qwen3/`——**Qwen3-0.6B** 继续预训练（数据预处理与训练解耦，PT 用 IndustryCorpus2 / SFT 用 Infinity-Instruct / DPO 用 Infinity-Preference）。
- 详见 **`Llm/README.md`**。

---

## 公共依赖（建议各自隔离）

多数子项目依赖以下生态，但**版本与组合不完全一致**，建议每个子项目使用独立虚拟环境 / 容器：

- Python 3.10+、PyTorch（CUDA）
- `diffusers`、`transformers`、`accelerate`、`peft`、`datasets`
- `diffsynth`（Wan 系列）、`modelscope`（中文模型）
- `decord` / `imageio` / `opencv-python`（视频 IO）
- `DWPose` 相关（`PosFusion/dwpose_utils` 已内置）
- `torchao`（VideoDistill 的 FP8 / 量化）、`omegaconf`（VideoDistill 配置）
- 特定模型权重需自行从 HuggingFace / ModelScope 下载

> ⚠️ 子项目中大量使用了 `/home/yangyiran/...`、`/nas/...`、`/mnt/...` 等 **硬编码绝对路径**，迁移到其他机器时需替换为本地路径。

---

## 目录约定与注意

- 各子项目相对独立，均已配有各自 `README.md`（`PosFusion/`、`STP/`、`Thanos/`、`VideoDistill/`、`Llm/`），深入细节请查阅对应子目录；本文件是面向 **整个 `research` 工作区** 的总览。
- 根目录无统一 `.git`；各子目录可能带有各自的 git 历史（注意 `._*` 为 macOS 资源 fork 文件，可忽略）。
- 实验产物（checkpoint、logs、生成的 `*.mp4` / `*.wav` / `*.pt`）多落在各子目录内，注意磁盘占用。
- 显存：视频类项目通常需 **24GB 起**；Thanos / VideoDistill 部分配置需 **40GB+**（VideoDistill 内置动态 offload 可降需求）。
- 新增研究方向请开独立子目录并自带 `README.md`，再在上方「子项目一览」表中登记。
