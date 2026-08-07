# STP — 时空融合文生视频潜扩散（基于冻结 2D SD 的 3D 动画化 + 多融合结构对比）

> **STP** 是一组以 `text-to-video-ms-1.7b`（diffusers）为基座的**文本生成视频（T2V）潜扩散**实验，
> 研究重点是把一个预训练的 **2D Stable-Diffusion UNet「动画化」成 3D 视频模型**时，
> **空间（spatial）与时序（temporal）信息应如何融合**——并提供了多种可切换的融合结构做消融对比。
> （STP 即 Spatio-Temporal 视频扩散研究。）

---

## 1. 核心创新

### 1.1 高效「动画化」训练：冻结 2D、只训 3D/时序层

`train.py` 的范式（经典但本项目落地完整）：

1. 从 `--init_from_pretrained_2d` 加载**预训练 2D SD UNet** 权重；
2. 用 `UNet3DConditionModel.from_config` 把网络**升维成 3D**，并以 `load_state_dict(..., strict=False)`
   注入 2D 权重（时序层随机初始化）；
3. **冻结全部 2D 参数**，仅训练新增的时序/3D 层：
   ```python
   trainable_layers = ["temp_convs", "temp_attentions", "time_upsamplers",
                       "time_downsamplers", "conv_norm_out", "conv_out", "time_spatial_fuse"]
   ```
   大幅降低训练成本，等价于"在 2D 生成能力上长出血肉般的时序建模"。

### 1.2 多种「时空融合」结构的可切换消融（项目真正价值）

同一套训练框架之下，`vldm_ours` / `vldm_parallel` / `vldm_series` / `vldm_series_varinet`
四个包各自实现了不同的 UNet 时空排布。`train.py` 顶部切换 import 即可换结构：

| 变体 | 时空排布 | 关键机制 |
|------|----------|----------|
| `vldm_ours`（提出） | **双流并行** | 空间分支 `sample` 与时序分支 `time_sample` 在每个 down/up block **并行**计算；末层把两路按通道拼接（2×C）后用 `time_spatial_fuse`（1×1 Conv2d）融回 C |
| `vldm_parallel` | 双流并行 | 与 ours 类似的并行双流 + 末层 1×1 融合 |
| `vldm_series`（当前默认） | **时序串行于空间之后** | 每个 block 先处理空间、再叠加时序，逐块串行 |
| `vldm_series_varinet` | series 变体 | 时序用 **1D 时序卷积**（`ResidualTemporalBlock1D` / `TemporalConvLayer`），而非 3D 注意力 |

### 1.3 `time_spatial_fuse`：作者提出的融合算子

在 `vldm_ours` / `vldm_parallel` 中，末层融合是一个 `nn.Conv2d(C*2, C, kernel_size=1)`：

```python
self.time_spatial_fuse = nn.Conv2d(block_out_channels[0]*2, block_out_channels[0], kernel_size=1)
# forward 末段：
sample = torch.cat((sample, time_sample), dim=1)   # 空间 + 时序 拼接
sample = self.time_spatial_fuse(sample)            # 1×1 卷积融回单路
```

这是本项目提出的"轻量、可学习、通道拼接式"时空融合方式，相比把时序注意力铺满每个 block 更省算力。

### 1.4 完整训练基建

`train.py` 已集成工业级训练组件：Accelerate + **DeepSpeed ZeRO-3 上下文**（仅对 UNet 做参数分片）、
**EMA** 模型、`Min-SNR` 损失加权（`snr_gamma`）、xFormers 高效注意力、梯度检查点、8-bit Adam、
`noise_offset` / `input_perturbation`、 checkpoint 与 `push_to_hub`。

---

## 2. 训练数据（文本 + 视频）

`My_Dataset.py` 的 `Dataset` 从 **CSV**（`text, path, num_frames`）读取样本：

- 抽视频帧（`cv2`）→ resize / center-crop / 归一化 → 张量 `[3, num_frames, H, W]`
- caption 经 CLIP tokenizer 编码为 77 token 的文本条件
- （纯视频，无音频；与 Thanos 的三元组数据不同）

---

## 3. 目录结构

```
STP/
├── train.py                       # 训练入口：加载 2D 权重→inflate 3D→冻结 2D→训时序层
├── My_Dataset.py                  # 文本+视频数据集（CSV 驱动）
├── test.py                        # 推理/测试脚本
├── config/                        # unet_config.json / scheduler_config.json（3D UNet 结构定义）
├── vldm_ours/                     # ★提出结构：双流并行 + time_spatial_fuse（1×1 融合）
├── vldm_parallel/                 # 并行双流融合变体
├── vldm_series/                   # 时序串行于空间（train.py 当前默认启用）
└── vldm_series_varinet/           # series 变体：1D 时序卷积
```

每个 `vldm_*` 包都含 `unet_3d_condition.py`（网络）、`unet_3d_blocks.py` / `resnet*.py`（block）、
`pipeline_text_to_video_synth_cn.py`（中文文生视频 pipeline）、`__init__.py`（导出 `UNet3DConditionModel` / `CNTextToVideoSDPipeline`）。

---

## 4. 环境依赖

- Python 3.10+，PyTorch 2.x，训练在 Linux 节点（原作者在 `/home/...`）
- `diffusers==0.15.0.dev0`、`transformers`、`accelerate`、`datasets`、`opencv-python`、`gpustat`
- 可选：`xformers`、`bitsandbytes`（8-bit Adam）、`deepspeed`（ZeRO-3）

> ⚠️ 配置/脚本含硬编码路径（如 `/home/patrick_huggingface_co/...`、`/mnt/...`）；迁移时替换为本地路径或参数化。
> 切换融合结构：编辑 `train.py` 顶部 `from vldm_xxx import ...` 即可。

---

## 5. 状态与注意事项（实验性）

- `train.py` 当前默认 import `vldm_series`（顶部 `print("time-space-series")`），`vldm_series_varinet` / `vldm_parallel` 为注释切换；
  `vldm_ours`（提出结构）未接进 `train.py`，如需训练需把顶部 import 改为 `from vldm_ours import ...` 并确认其 pipeline 导出一致。
- 仅训练时序层意味着生成质量上限受限于初始 2D 先验；若要更强时序一致性可放开更多层（修改 `trainable_layers`）。
- 各变体的定量对比（FVD / 主观评测）尚未在仓库内沉淀，建议补一组对照实验表格。
