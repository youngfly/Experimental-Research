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

本目录（`C:\Users\admin\Desktop\youngfly\research`）按研究方向拆分为若干 **相互独立、可单独运行** 的子项目，便于并行实验与横向对比；此外还并存一套跨方向共用的 **通用工具集 `tools/`**（服务于各子项目的数据准备与推理，本身不算研究方向）。根目录没有统一的构建系统，需在各自子目录内运行。

---

## 子项目一览

| 目录 | 方向 | 一句话说明 | 状态 |
|------|------|-----------|------|
| `PosFusion/` | 姿态可控视频生成 | 基于 Wan（Wan2.1/2.2）+ DWPose 的人体姿态可控文生视频，支持门控 / 可变形注意力两种可切换融合 | 实验性 |
| `STP/` | 视频潜扩散实验 | 基于 text-to-video-ms-1.7b 的文生视频潜扩散，冻结 2D SD 注入时序层，对比多种时空融合结构 | 实验性 |
| `Thanos/` | 文生视频 + 音频多模态 | 自研 MLDM（Motion Latent Diffusion Model），文本一次扩散同时生成视频与音频 | 实验性 / WIP |
| `VideoDistill/` | 视频扩散少步数蒸馏 | 基于 Wan2.1 的少步数（1–4 步）因果流式蒸馏框架，自研 MDMD 多轨迹蒸馏 | 实验性 |
| `Llm/` | 大模型训练与微调 | 三套 LLM 继续预训练 / SFT / DPO 实验（手写 Tiny-LLM + Qwen2.5 / Qwen3 系列） | 实验性 |
| `tools/` | **通用工具集**（非研究方向） | 视频训练数据预处理 `data_prepare/` + CV 数据集工具 `cv/` + 文生视频推理 `text2video/` + GPU 压测 `program/` | 已文档化 / 部分验证 |

> `tools/` 不产出论文或模型，是围绕上述方向的**配套工具集**（数据预处理 / 视频推理 / GPU 压测），与五个子项目**并行使用、无代码耦合**，独立成节见下方「6. `tools/`」。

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

### 6. `tools/` — 通用工具集（跨方向复用，非研究子项目）
- 定位：围绕上述研究方向（尤其**视频生成训练数据**）的配套工具集——数据预处理、视频推理、GPU 占用。共 **121 个文件（99 个 `.py` + 15 个 `.sh` + 7 个说明文件）**，按用途分四块、彼此独立；**与五个子项目无代码耦合**（子项目里不 import 它），按需取用即可。
**四块构成**：

| 模块 | 文件数 | 内容 |
|---|---|---|
| `data_prepare/` | 99（顶层 21 个 `.py` + 7 个 `.sh`，其余为共享库 `tools/`） | **视频训练数据预处理**（本工具集主体）：建 meta → 切镜 → 打标 → 打分过滤 → 补帧 |
| `text2video/` | 15 | `diffusers` / `modelscope` 文生视频·图生视频推理：Wan2.1/2.2、Wan-VACE、HunyuanVideo、LTX、CogVideoX、SkyReelsV2，另有 FLUX+ControlNet 出图 |
| `cv/` | 3 | CV 数据集工具箱：格式转换（JSON→YOLO、VOC/DOTA XML→COCO）、检测框/分割掩膜可视化、实例数与面积分布统计 |
| `program/` | 3 | GPU 显存/算力压测（`burn.py`）与批量启停脚本 |

**核心亮点**：
  - **共享库 `data_prepare/tools/`**（源自 Open-Sora 数据处理链，已本地化）：`datasets/`（meta 增删改查"瑞士军刀"）、`caption/`（LLaVA-1.6 / PLLaVA-13B / GPT-4V 打标 + 运镜 8 类分类）、`scene_cut/`（PySceneDetect `AdaptiveDetector` 切镜切片）、`scoring/`（CLIP 美学、UniMatch 光流、DBNet++ 文字密度、CLIP 图文匹配四路打分）、`frame_interpolation/`（AMT 补帧）。
  - **统一以 meta CSV / `parquet.gzip` 承载**全流程：`path`(必需) + `text` / `num_frames` / `width` / `height` / `aes` / `flow` / `match` / `cmotion`，各环节可串成流水线（`a_dp.sh` / `a_tag_label.sh` / `flow.sh` / `vbench.sh`）。
  - **两轮合并重构**：35 个历史脚本 → 21 个规范脚本，每个文件 docstring 顶部记录"替代了谁 + 用什么参数可精确复现旧行为"。
  - **验证状态**：`cv/` 3 个模块已逐项功能验证并修复 4 处真实缺陷；`data_prepare/` 合并后做过等价性测试、全部 `py_compile` 通过；`text2video/` 与 `program/` 仅代码阅读与文档化，**未跑推理**。
**⚠️ 使用前必看**：
  - `data_prepare/analysis_ds.py`（AppId / AppSecret）与 `upload.py`（ModelScope 访问令牌，具备写权限）**在公开版本中已脱敏为占位符**，内网地址由 `DEEPSEEK_HOST` / `UPLOAD_DIR` 环境变量注入；使用前自行填入，**不要把真实凭据提交回仓库**。
  - `data_prepare/time.py` 与标准库 `time` 同名，在同目录运行其它脚本可能遮蔽标准库；`paddle_ocr_test.py` 有未定义变量、运行必崩。
  - 大量硬编码绝对路径（`/home/yangyiran/...`、`/nas/...`），换机器需替换。
- 详见 **`tools/README.md`**（含逐脚本 CLI 速查、参数表、依赖清单与完整已知问题）。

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
- `tools/` 的依赖按模块差异很大（`cv/` 只需 opencv，`data_prepare/` 需 ffmpeg + torch + vbench + paddleocr，`text2video/` 需 diffusers），详见 `tools/README.md` §6

> ⚠️ 子项目中大量使用了 `/home/yangyiran/...`、`/nas/...`、`/mnt/...` 等 **硬编码绝对路径**，迁移到其他机器时需替换为本地路径。

---

## 目录约定与注意

- 各子项目相对独立，均已配有各自 `README.md`（`PosFusion/`、`STP/`、`Thanos/`、`VideoDistill/`、`Llm/`、`tools/`），深入细节请查阅对应子目录；本文件是面向 **整个 `research` 工作区** 的总览。
- 根目录是**单一 git 仓库**（remote：`youngfly/Experimental-Research`），五个子项目与 `tools/` 同属一本仓库，**没有嵌套子仓库/子模块**；`__pycache__/`、`.workbuddy/`、macOS 的 `._*` 资源文件已在 `.gitignore` 中忽略。
- 实验产物（checkpoint、logs、生成的 `*.mp4` / `*.wav` / `*.pt`）多落在各子目录内，注意磁盘占用。
- 显存：视频类项目通常需 **24GB 起**；Thanos / VideoDistill 部分配置需 **40GB+**（VideoDistill 内置动态 offload 可降需求）。
- 新增研究方向请开独立子目录并自带 `README.md`，再在上方「子项目一览」表中登记。
