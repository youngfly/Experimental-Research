# VideoDistill · 视频扩散模型少步数蒸馏与流式生成框架

> 面向 **Wan2.1（1.3B / 14B）** 的视频扩散模型**少步数（few-step）蒸馏**与**因果流式（causal / streaming）生成**研究框架。
> 目标：把需要 50 步采样的文生视频扩散模型，蒸馏成 **1–4 步**即可出片的生成器，并支持**无限长度、边生成边播放**的流式视频合成。

---

## 1. 项目定位与创新点总览

本项目在 **Self-Forcing / CausVid**（消除训练-推理偏差的因果蒸馏范式）+ **DMD2 / SiD / GAN** 等少步数蒸馏方法之上，构建了一个统一、可扩展的实验框架，并在此之上提出了**本项目自研的多阶段多轨迹蒸馏方法 MDMD（Multi-stage Distribution Matching Distillation）**。

| # | 创新点 | 关键文件 | 说明 |
|---|--------|----------|------|
| 1 | **自反馈反向模拟（Backward Simulation）消除 train-inference gap** | `model/base.py`、`model/dmd.py`、`model/mdmd.py` | 用一致性采样器（consistency sampler）从噪声反推生成器的“真实输入分布”，在分布层面（而非真实视频数据集）上训练，从根本上消除少步生成器训练/推理不一致问题（源自 DMD2 Sec.4.5 / Self-Forcing） |
| 2 | **因果流式生成 + 块级 KV Cache** | `pipeline/causal_inference.py`、`pipeline/self_forcing_training.py` | 以 `num_frame_per_block` 为块做自回归生成，维护 per-GPU 的 KV Cache 与 Cross-Attention Cache，支持无限长度视频与“边算边出帧” |
| 3 | **多蒸馏目标统一框架** | `model/`（`dmd` / `causvid` / `sid` / `gan` / `ode_regression` / `diffusion`） | 一套基座上可切换 DMD / CausVid(ODE regression) / SiD / GAN / ODE-supervised 等多种蒸馏损失，方便横向对比 |
| 4 | **MDMD（本项目自研，ours）** | `model/mdmd.py`、`pipeline/mdmd…`（BidirectionalMultistagePipeline） | **多阶段、多去噪步轨迹加权的 DMD 变体**：在反向模拟中收集每一步的去噪轨迹，按 `[0.4, 0.3, 0.2, 0.1]` 递减权重聚合多步 DMD 损失，并用固定 4 步（multi-stage）代替随机退出步，提升蒸馏稳定性与质量 |
| 5 | **双向 vs 因果双管线** | `pipeline/bidirectional_*.py` | 同时支持非因果的整段视频生成（Bidirectional）与因果流式生成（Causal），二者共享同一组蒸馏目标 |
| 6 | **长视频分块 + 首帧一致性机制** | `independent_first_frame`、`_run_generator` 中的重编码逻辑 | 当生成帧数 >21 时，将前段解码回像素再重新编码为 image latent 作为下一段首帧，保证长视频时序一致；`context_noise` 选项对回灌 KV Cache 的上下文加微小噪声以稳定训练 |
| 7 | **实时流式 Web 演示 + 推理加速** | `demo.py`、`demo_utils/`（taehv / vae_torch2trt / memory） | Flask + SocketIO 逐块推帧到浏览器；内置 TAEHV 高效 VAE 解码器、TensorRT VAE、FP8 量化（`torchao`）、`torch.compile`、低显存动态 offload |

---

## 2. 核心技术细节

### 2.1 自反馈反向模拟（消除 train-inference mismatch）
少步生成器在推理时接收的是“另一个少步生成器的输出”作为去噪起点，而非标准扩散的纯噪声。若直接用真实数据训练，会出现训练/推理分布错位。
本项目在 `_run_generator` / `_consistency_backward_simulation` 中，**先用生成器自身（封装进 `SelfForcingTrainingPipeline` / `BidirectionalTrainingPipeline`）沿去噪步列表反推若干步得到“伪造但分布正确”的输入**，再让生成器对该输入做单步去噪并计算 DMD / SiD / GAN 损失。这使得**蒸馏阶段完全不需要真实视频数据集**。

### 2.2 因果流式生成与 KV Cache
`CausalInferencePipeline` 按块（`num_frame_per_block`，默认 3）推进：
- 每个 block 内部按 `denoising_step_list`（如 `[1000, 750, 500, 250]`）做少步去噪；
- 去噪完成后，用 `timestep=0` 的“干净上下文”重新过一遍生成器以更新 KV Cache / Cross-Attention Cache；
- 下一 block 复用缓存，实现 O(序列长) 的流式生成。
`- `independent_first_frame=True` 时，首帧单独占位并由图像条件驱动（图生视频 / 视频续写）。

### 2.3 MDMD：本项目自研多阶段多轨迹蒸馏（ours）
在 `model/mdmd.py` 中实现，相对标准 DMD 的两点改进（代码内标记 `we use the mdmd model` / `our mdmd sim`）：
1. **多轨迹聚合**：反向模拟走完整条去噪轨迹（`BidirectionalMultistagePipeline.inference_with_trajectory` 返回每一步的 `denoised_pred` 列表），对轨迹上多个去噪步分别计算 DMD 梯度损失，并按下式加权：
   ```python
   weight_list = [0.4, 0.3, 0.2, 0.1]   # 越靠近最终输出步权重越高
   loss = Σ_i 0.5 * MSE(x_i, (x_i - grad_i).detach()) * weight_list[i]
   ```
2. **固定多阶段步数**：`BidirectionalMultistagePipeline` 固定退出到最后一个去噪步（而非随机退出），避免随机性带来的训练抖动，对应“multi-stage”思想。
> 注：MDMD 相关代码仍带若干 `TODO`（如 >21 帧重编码循环、梯度 mask 构造），属实验阶段的自研实现。

### 2.4 统一蒸馏目标（`model/`）
- `DMD`：分布匹配蒸馏，KL 梯度 = `fake_score − real_score`，带梯度归一化（DMD eq.7/8）；
- `CausVid` / `ODERegression`：基于 ODE 回归 / flow-matching，可启用 `teacher_forcing`（用干净 `clean_x` 监督）；
- `SiD`：Score Identity Distillation 损失（`(real − fake) * ((real − x0) − α*(real − fake))`）；
- `GAN`：在 `fake_score` 上挂分类分支作判别器，支持相对论判别（`relativistic_discriminator`）与 R1/R2 正则；
- `CausalDiffusion`：标准多步扩散 flow-matching 损失（用于教师或多步基线）。
共享机制：`timestep_shift` 时间步重映射、`ts_schedule` / `ts_schedule_max` 判别器时间步调度、`same_step_across_blocks` / `last_step_only` 训练退出策略、`gradient_checkpointing`。

### 2.5 实时演示与推理加速（`demo.py` + `demo_utils/`）
- **逐块流式推帧**：生成完一个 block 立即 VAE 解码并经由 SocketIO 推到前端，用户“边等边看”；
- **TAEHV**：用 `madebyollin/taehv` 的 Wan VAE 近似解码器加速（自动下载 `taew2_1.pth`）；
- **TensorRT VAE**（`vae_torch2trt.py`）：`--trt` 启用；
- **FP8 量化**：`torchao` 的 `Float8DynamicActivationFloat8WeightConfig`；
- **`torch.compile`**（`max-autotune-no-cudagraphs`）+ **动态 CPU offload**（`DynamicSwapInstaller`）：低显存（<40GB）自动启用。

---

## 3. 目录结构

```
VideoDistill/
├── configs/                       # 蒸馏/推理配置（1.3B/14B、DMD/SiD/ODE、I2V）
│   ├── default_config.yaml
│   ├── self_forcing_dmd.yaml
│   ├── self_forcing_14b_dmd.yaml
│   ├── self_forcing_sid.yaml
│   ├── wan21_1.3b_dmd.yaml
│   └── self_forcing_14b_i2v_dmd.yaml
├── model/                         # 蒸馏目标（生成器 / 判别器损失）
│   ├── base.py                    # BaseModel / SelfForcingModel：模型装配 + 反向模拟入口
│   ├── dmd.py                     # Distribution Matching Distillation
│   ├── causvid.py                 # CausVid（因果 ODE 回归）
│   ├── sid.py                     # Score Identity Distillation
│   ├── gan.py                     # 对抗判别分支（相对论 + R1/R2）
│   ├── ode_regression.py          # ODE 轨迹监督回归
│   ├── diffusion.py               # CausalDiffusion（多步 flow-matching 基线）
│   └── mdmd.py                    # ★ MDMD（本项目自研多阶段多轨迹蒸馏）
├── pipeline/                      # 训练 / 推理管线
│   ├── self_forcing_training.py   # Causal 训练期反向模拟（含 KV Cache）
│   ├── bidirectional_training.py   # Bidirectional 反向模拟 + BidirectionalMultistagePipeline（MDMD 用）
│   ├── causal_inference.py         # Causal 流式推理（KV Cache）
│   ├── bidirectional_inference.py  # Bidirectional 整段推理
│   ├── causal_diffusion_inference.py       # Causal 多步扩散推理
│   └── bidirectional_diffusion_inference.py # Bidirectional 多步扩散推理
├── inference.py                   # 批量 T2V / I2V 推理（distributed）
├── evaluate.py                    # VBench 评测入口
├── demo.py                        # 实时流式 Web 演示（Flask + SocketIO）
├── demo_utils/                    # 演示加速模块（TAEHV / TRT VAE / memory offload / constant）
├── convert_checkpoint.py / convert.sh   # 权重格式转换
├── merge_video.py                 # 多段视频拼接
├── model_check.py                 # 模型结构检查
├── prompt/                        # VBench / 自建 prompt 集
└── LICENSE.md
```

---

## 4. 使用方法

### 4.1 训练（少步数蒸馏）
```bash
# 以 1.3B DMD 为例（需先准备 Wan2.1 权重与 ode_init.pt）
torchrun --nproc_per_node=8 train.py \
    --config_path configs/self_forcing_dmd.yaml \
    --checkpoint_path checkpoints/
```
- `distribution_loss: dmd|causvid|sid|gan|ode` 选择蒸馏目标；
- `generator_type: causal|bidirectional` 选择流式 / 整段；
- `num_frame_per_block` 控制流式块大小，`denoising_step_list` 控制步数。

### 4.2 批量推理
```bash
python inference.py \
    --config_path configs/self_forcing_dmd.yaml \
    --checkpoint_path checkpoints/self_forcing_dmd.pt \
    --data_path prompts/MovieGenVideoBench.txt \
    --output_folder outputs/ \
    --num_output_frames 81 \
    --i2v            # 可选：图生视频
```

### 4.3 VBench 评测
```bash
python evaluate.py \
    --videos_path outputs/ \
    --dimension subject_consistency scene temporal_flickering \
    --mode vbench_standard
```

### 4.4 实时流式演示
```bash
python demo.py --port 5001 --checkpoint_path checkpoints/self_forcing_dmd.pt
# 浏览器打开 http://localhost:5001
# 可选开关：use_taehv（高效 VAE）/ enable_fp8 / enable_torch_compile
```
Web 端支持输入 prompt、设定 seed、实时停启生成，并将 decoded 帧逐块推流显示。

---

## 5. 关键配置项（`configs/default_config.yaml` + 各 yaml）

| 配置 | 含义 |
|------|------|
| `generator_type` | `causal`（流式）/ `bidirectional`（整段） |
| `denoising_step_list` | 少步去噪时间步，如 `[1000,750,500,250]` |
| `num_frame_per_block` | 因果流式每块帧数（默认 3） |
| `independent_first_frame` | 首帧独立（I2V / 视频续写一致性） |
| `context_noise` | 回灌 KV Cache 的上下文噪声强度 |
| `same_step_across_blocks` / `last_step_only` | 训练退出步策略 |
| `timestep_shift` | 时间步重映射强度（如 5.0） |
| `ts_schedule` / `ts_schedule_max` | 判别器时间步调度 |
| `distribution_loss` | `dmd`/`causvid`/`sid`/`gan`/`ode` 蒸馏目标 |
| `warp_denoising_step` | 是否按 scheduler 时间轴重映射步列表 |

---

## 6. 依赖与模型权重

- Python 3.10+、PyTorch（CUDA）、`omegaconf`、`diffusers`、`transformers`、`einops`、`torchvision`；
- Wan2.1 权重（`Wan2.1-T2V-1.3B` / `Wan2.1-T2V-14B`）置于 `wan_models/`；
- 蒸馏起点 `ode_init.pt`、演示用 `checkpoints/self_forcing_dmd.pt`；
- 演示可选 `taew2_1.pth`（TAEHV，自动下载）、TensorRT VAE 编译产物；
- 评测依赖 `vbench`。
> ⚠️ 仓库中部分路径（如 `wan_models/`、`checkpoints/`、`prompts/`）需自行放置权重与数据；`demo_utils/taehv.py` 会在缺失时自动从 GitHub 下载。

---

## 7. 与相关工作关系

- 训练-推理偏差消除：DMD2（arXiv:2405.14867）、Self-Forcing（ByteDance）、CausVid（arXiv:2412.07772）；
- 蒸馏目标：DMD（arXiv:2311.18828）、SiD、GAN（对抗判别）；
- 基座模型：Wan2.1（Alibaba）、Flow-matching 扩散调度；
- **MDMD 为本文档对应代码库的自研扩展**，在标准 DMD 上引入“多去噪步轨迹 + 递减权重聚合 + 固定多阶段步数”，是区别于上游 Self-Forcing 的主要创新点。

---

## 8. 已知 TODO / 实验性代码
- `model/mdmd.py`：`>21` 帧重编码循环、`gradient_mask_all` 构造、多轨迹 loss 聚合仍带 TODO（`we fix the code` 标记）；
- `BidirectionalMultistagePipeline` 为 MDMD 训练专用反向模拟管线，固定 4 步去噪；
- 部分 `print` 调试语句与 `nan_to_num` 兜底保留在损失路径中，便于蒸馏早期调试。
