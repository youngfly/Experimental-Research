# Thanos — 文本同时生成「视频 + 音频」的多模态潜扩散（MLDM）

> **Thanos** 是一个自研的 **MLDM（Motion Latent Diffusion Model）**：给定一段文本，模型在**一次扩散过程**中
> 同时生成视频帧与对应的音轨，而不是先生成视频、再单独合成音频的级联方案。
> 基座沿用 diffusers 的 `text-to-video-ms-1.7b` UNet 结构，并把它扩展成「双流 + 联合解码」的多模态模型。

---

## 1. 核心创新：视频 + 音频的联合潜扩散

### 1.1 单一 4D UNet 联合去噪「视频 + 音频」潜变量

常规文生视频只去噪 4 通道视频 VAE latent。Thanos 把输入张量在**通道维拼接**成 12 通道：

- 前 **4 通道** = 视频 VAE latent
- 后 **8 通道** = 音频 latent

`UNet4DConditionModel.forward`（`mldm2/unet_4d_condition.py`）在入口把 `sample[:, :4]`（视频）与
`sample[:, 4:]`（音频）切开，各自走一条分支，出口再 `torch.cat` 回 12 通道。
**一次噪声输入 → 一个去噪循环 → 同时得到视频 latent 与音频 latent**，文本只条件化一次。

### 1.2 双流（bimodal）UNet：空间/时序 与 音频 并行交互

UNet 内部是两条**并行**的编码-解码流，在每个 down/up block 通过交叉注意力交换信息：

| 分支 | 入口 | 通道表（down） | 说明 |
|------|------|----------------|------|
| 视频 | `conv_in` 4→320 + `transformer_in`（时序注意力） | `[320, 640, 1280, 1280]` | 经典 3D 视频 UNet 主干 |
| 音频 | `audio_conv_in` 8→128 | `[128, 256, 384, 640]` | 独立的音频流，带自己的 `audio_cross_attn_dim` |

每个 block 同时接收 `hidden_states`（视频）与 `audio_hidden_states`（音频），并以 `audio_cross_attn_dim`
做跨模态注意力 → 视频与音频在去噪过程中**持续对齐**，而非事后拼接。

### 1.3 统一解码：文本 → 视频 + 音轨

`TextToMediaSDPipeline`（`mldm2/pipeline_text_to_media_synth.py`）把联合 latent 拆回两路并分别解码：

- 视频：`latents[:, :4]` → VAE 解码 → 帧序列（与标准文生视频一致）
- 音频：`latents[:, 4:]` → `audio_vae`（AutoencoderKL）解码为 mel 谱 → `SpeechT5HiFiGan` vocoder → 波形

文本编码器用 **ChineseCLIP**（支持中文 prompt）。因此整条链路是「中文文本 → 同步的视频 + 音频」。

### 1.4 v1 → v2 的架构演进

- `mldm/`（v1）：spatial + temporal + audio **三路全并行**，注释明确写着 *"out of the memory"*（显存爆炸）。
- `mldm2/`（v2，当前主线）：**spatial/temporal 串行、audio 并行**的双流结构，显存可控，是实际可跑版本。

---

## 2. 训练数据（视频 + 音频 + 文本 三元组）

`lmdb_dataset.py` 的 `Dataset` 从 JSON 读取 `{caption, video_path, audio_path, frames}` 列表，逐样本：

- 抽视频帧（`cv2`）→ resize/center-crop → 归一化张量 `[3, num_frames, H, W]`
- 抽音频（`torchaudio`）→ 重采样到 48kHz / mono → `PadCrop_Normalized_T` 随机裁剪 → Mel 谱（128 mels）
- 返回 `{caption, tensor, audio_tensor}`

即训练信号是**配对的（视频, 音频, 文本）**，这是「联合生成」能学到音画同步的前提。

---

## 3. 目录结构

```
Thanos/
├── train.py                       # MLDM 训练入口（构建 UNet + 噪声调度 + 训练循环）
├── mldm2/                         # ★当前主线：双流（视频+音频）4D UNet + 联合解码 pipeline
│   ├── unet_4d_condition.py       #   UNet4DConditionModel：12ch 联合 latent，双流 down/up
│   ├── unet_4d_blocks.py          #   各 block（含 audio 分支 + 跨模态 cross-attn）
│   ├── resnet.py                  #   3D ResNet block
│   └── pipeline_text_to_media_synth.py  # TextToMediaSDPipeline：联合解码为视频+波形
├── mldm/                          # v1 实验：spatial+temporal+audio 三路全并行（显存受限，未采用）
├── lmdb_dataset.py                # 视频+音频+文本三元组数据集
├── dataprocess/                   # 数据预处理脚本
├── config/                        # unet / vae 等配置
└── fea_vis/                       # 调试可视化产物
```

---

## 4. 环境依赖

- Python 3.10+，PyTorch 2.x（训练在 Linux 节点跑，本机仅用于代码编辑）
- `diffusers`、`transformers`（ChineseCLIP / SpeechT5HiFiGan / T5 / CLAP）、`torchaudio`、`opencv-python`、`accelerate`
- 需准备权重：视频 VAE、ChineseCLIP 文本编码器、`audio_vae`（音频 AutoencoderKL）、`SpeechT5HiFiGan` vocoder

> ⚠️ 脚本/配置含硬编码路径（如 `/mnt/...`、`/home/...`）；迁移时替换为本地路径或改成参数传入。

---

## 5. 状态与注意事项（实验性）

- 本项目处于 **WIP / 研究原型** 阶段：仓库内 `readme.md` 仅为 TODO 日志（"撰写一个新的 unet，看能否把不同的 tensors 融合起来"）。
- **音频时序简化**：`pipeline` 解码音频时 `torch.mean(audio_latents, dim=2)` 沿帧维取均值，即音频 latent 当前**未做帧间时序建模**，是后续可改进点。
- `audio_vae` / `audio_vocoder` 权重需另行准备；v1 的 `mldm/` 因显存问题未作为主线。
- 跨模态对齐质量、音画同步仍需在训练后做主观评测。
