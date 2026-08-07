# Llm —— 大模型（LLM）训练与微调实验集合

本目录汇集了三套面向「从零训练 / 继续预训练 / 指令微调 / 偏好对齐」的 LLM 实验代码，分别针对不同的基座与实现路线：

| 子项目 | 基座 / 路线 | 实现方式 | 说明 |
| --- | --- | --- | --- |
| [`llama2`](./llama2) | 自研 LLaMA2 风格小模型（Tiny-K） | **纯 PyTorch + transformers** 手搓模型 | 从零实现注意力 / RoPE / RMSNorm / GQA，适合学习原理 |
| [`mini_qwen`](./mini_qwen) | Qwen2.5-0.5B-Instruct 继续预训练 | HuggingFace Trainer + TRL | 已自带 57KB 详细 README，配套 demo / 日志 / 曲线 |
| [`qwen3`](./qwen3) | Qwen3-0.6B 继续预训练 | HuggingFace Trainer + TRL | 数据与 `mini_qwen` 同源，覆盖 PT / SFT / DPO 全链路 |

> 三者均遵循同一套训练范式：**预训练（Pretrain）→ 监督微调（SFT）→ 直接偏好优化（DPO）→ 交互式评估（Eval）**，且都使用 `ChatML` 风格的对话模板（`<|im_start|>user / assistant ...<|im_end|>`）。

---

## 目录结构

```
Llm/
├── llama2/              # 自研 Tiny-LLM（手写模型，纯 PyTorch）
│   ├── model.py         # Transformer 模型定义（ModelConfig / RMSNorm / RoPE / GQA / SwiGLU）
│   ├── tokens.py        # 统计数据集 token 数
│   ├── train_tokenizer.py  # 训练自定义 BPE 分词器
│   ├── data_process.py  # 预训练 / SFT 数据下载与格式转换
│   ├── pretrain.py      # 预训练脚本（自定义 Dataset / 余弦学习率 / 混合精度 / DP）
│   ├── sft.py           # 监督微调脚本（仅对 assistant 回复计算 loss）
│   ├── infer.py         # 文本生成推理（TextGenerator）
│   ├── pretrain.sh      # 预训练启动脚本
│   └── sft.sh           # SFT 启动脚本
│
├── mini_qwen/           # Qwen2.5-0.5B 继续预训练（HF Trainer + TRL）
│   ├── mini_qwen_pt.py / _sft.py / _dpo.py   # 三阶段训练主脚本
│   ├── mini_qwen_eval.py # 交互式对话评估
│   ├── demo/            # 低显存 demo 版（batch=1，block=128）
│   ├── utils/           # 工具：采样 mini 数据、查看数据、绘制 loss 曲线
│   ├── models/          # 基座模型目录（Qwen2.5-0.5B-Instruct）
│   ├── mini_data/       # 抽样后的小数据集（每文件 100 行）
│   ├── logs/            # 训练日志（output_pt / sft / dpo*.log）
│   ├── images/          # 训练 loss 曲线图
│   ├── prepare.sh       # 数据下载（modelscope）
│   ├── run.sh           # 单卡 / 多卡 / 后台 运行命令
│   ├── accelerate_config.yaml  # DeepSpeed ZeRO-2 多卡配置
│   └── README.md        # 子项目专属详细文档
│
└── qwen3/               # Qwen3-0.6B 继续预训练（HF Trainer + TRL）
    ├── pretrain.py / sft.py / dpo.py   # 三阶段训练主脚本
    ├── eval.py          # 交互式对话评估
    ├── data_pretrain.py / data_sft.py / data_dpo.py  # 各阶段数据预处理
    ├── data_view.py     # 查看样本
    ├── tokens.py        # 统计已处理数据集 token 数
    ├── datadownload.sh  # 数据下载（IndustryCorpus2 / Infinity-Preference / Infinity-Instruct）
    ├── pretrain.sh / sft.sh            # accelerate 启动命令
    └── accelerate_config.yaml          # DeepSpeed ZeRO-2 多卡配置（8 卡）
```

---

## 子项目详解

### 1. `llama2` —— 手写 Tiny-LLM（适合学习原理）

从零实现一个 LLaMA2 风格的小模型，方便理解大模型内部结构，不依赖现成基座权重。

**模型（`model.py`）**
- `ModelConfig`（model_type=`Tiny-K`）：默认 `dim=768, n_layers=12, n_heads=16, n_kv_heads=8 (GQA), vocab_size=6144, max_seq_len=512`。
- 核心组件：`RMSNorm`、`precompute_freqs_cis` + `apply_rotary_emb`（RoPE 旋转位置编码）、`Attention`（支持 Flash Attention / `scaled_dot_product_attention`，不支持时回退手动 causal mask）、`MLP`（SwiGLU：`w1·silu(w1(x))·w3(x)`）、`DecoderLayer`、顶层 `Transformer`（`PreTrainedModel` 子类，词嵌入与输出层权重共享）。
- 自带 `generate()` 采样接口（temperature / top_k），并提供一段 `dim=1024, n_layers=18` 的参数量统计示例。

**分词器（`train_tokenizer.py`）**
- 基于 `tokenizers` 训练 **BPE** 分词器（NFKC 归一化、ByteLevel），特殊 token 为 `<|im_start|>` / `<|im_end|>` / `<unk>` / `<s>` / `</s>`，并写入 `tokenizer_config.json` 与 ChatML `chat_template`。

**数据（`data_process.py` / `tokens.py`）**
- `data_process.py`：下载预训练语料（ModelScope `seq-monkey`）与 SFT 语料（HuggingFace `BelleGroup/train_3.5M_CN`），并把 BelleGroup 对话转换为标准 message 格式。
- `tokens.py`：用多进程统计 JSONL 语料的 token 总量（按 1B=10 亿换算）。

**训练（`pretrain.py` / `sft.py` / `infer.py`）**
- `pretrain.py`：自定义 `PretrainDataset`（按字节偏移逐行读取 JSONL，定长 512 截断 + padding；`loss_mask` 屏蔽 pad），余弦学习率 + warmup、梯度累积、bf16 混合精度、`DataParallel` 多卡、SwanLab 日志、定期存盘（`.pth`）。
- `sft.py`：自定义 `SFTDataset`，通过匹配 `<|im_start|>assistant\n` 子序列自动生成 `loss_mask`，**只对模型回复部分计算损失**；从预训练 checkpoint 热启动（AdamW）。
- `infer.py`：`TextGenerator` 类，支持 `sft_sample`（带 chat template）与 `pretrain_sample`（纯续写，支持 `FILE:` 读入提示词）。

**运行方式**
```bash
# 训练分词器
python llama2/train_tokenizer.py
# 预训练
bash llama2/pretrain.sh        # 或 python llama2/pretrain.py --base_tokenizer <tokenizer_dir>
# 监督微调
bash llama2/sft.sh            # 或 python llama2/sft.py --base_ckpt <pretrain_ckpt>
# 推理
python llama2/infer.py
```

---

### 2. `mini_qwen` —— Qwen2.5-0.5B 继续预训练（详见子目录 README）

> 该子项目已包含一份非常完整的 [`README.md`](./mini_qwen/README.md)（含环境、数据说明、三阶段训练流程、结果分析与 loss 曲线），此处仅做概览。

- **基座**：`models/Qwen2.5-0.5B-Instruct`，继续预训练时修改配置为 `num_attention_heads=16, num_key_value_heads=4, hidden_size=1024, num_hidden_layers=48`。
- **PT**（`mini_qwen_pt.py`）：在 `BAAI/IndustryCorpus2`（多领域 parquet）上继续预训练，`Trainer` + `DataCollatorForLanguageModeling`，block=1024。
- **SFT**（`mini_qwen_sft.py`）：TRL `SFTTrainer` + `DataCollatorForCompletionOnlyLM`（仅对 `<|im_start|>assistant\n` 之后计算 loss），数据 `BAAI/Infinity-Instruct`（`7M` + `Gen`）。
- **DPO**（`mini_qwen_dpo.py`）：TRL `DPOTrainer`，偏好数据 `BAAI/Infinity-Preference`。
- **评估**（`mini_qwen_eval.py`）：交互式对话，逐项对比 PT / SFT / DPO 各 checkpoint 效果。
- **低显存 demo**：`demo/demo_xx.py` 相比主脚本仅改小 batch / block，便于本地快速验证；`utils/save_mini_data.py` 把每份数据取前 100 行生成 `mini_data/`；`utils/plot_losses.py` 汇总 loss 曲线。
- **多卡**：`accelerate_config.yaml`（DeepSpeed ZeRO-2），`run.sh` 提供单卡 / 多卡 / 后台三种启动方式。

---

### 3. `qwen3` —— Qwen3-0.6B 继续预训练（PT / SFT / DPO 全链路）

与 `mini_qwen` 同源思路，但针对 **Qwen3-0.6B**，并把「数据预处理」单独拆成脚本，训练脚本直接读取已处理好的 `datasets` 磁盘缓存。

**数据下载（`datadownload.sh`）**
- 预训练：`BAAI/IndustryCorpus2`，覆盖 **23 个领域**子目录（影视娱乐、计算机通信、金融经济、法律司法、航空航天、生物医学……）。
- SFT：`BAAI/Infinity-Instruct`；偏好：`BAAI/Infinity-Preference`（均经 modelscope 下载）。

**数据预处理（与训练解耦）**
- `data_pretrain.py`：把各域 parquet 拼接、分词、按 `block_size=1024` 切块，`save_to_disk` 缓存。
- `data_sft.py`：把 `conversations` 转成 `input_ids / labels`，对 assistant 回复打 label，其余置 `-100`，存为 `sft_token`。
- `data_dpo.py`：把 prompt / chosen / rejected 转成 DPOTrainer 所需的底层 token 字段（`prompt_input_ids / chosen_input_ids / rejected_input_ids` …），`precomputed_wrapper` 友好。
- `tokens.py`：统计 `pt_tokenized / sft_token / dpo_token` 的 token 总量。

**训练**
- `pretrain.py`：从 `AutoConfig` 初始化 Qwen3-0.6B（`flash_attention_2`, bf16），`Trainer` 继续预训练，`learning_rate=1e-4, cosine, 1 epoch`，结束后绘制 loss 曲线。
- `sft.py`：自定义 `SFTDataCollator`（pad 时把 label 填 `-100`），`learning_rate=1e-5`，3 epoch。
- `dpo.py`：`DPOTrainer`（`precomputed_wrapper=True`），`learning_rate=5e-7`，3 epoch。
- `eval.py`：交互式对话评估（与 `mini_qwen_eval.py` 逻辑一致）。

**运行方式**
```bash
cd Llm/qwen3
# 1) 下载数据
bash datadownload.sh
# 2) 预处理（生成磁盘缓存）
python data_pretrain.py && python data_sft.py && python data_dpo.py
# 3) 多卡训练（DeepSpeed ZeRO-2，见 accelerate_config.yaml）
bash pretrain.sh
bash sft.sh
# 4) 评估
python eval.py
```

---

## 通用信息

### 依赖
- `torch`（≥2.0，需支持 `scaled_dot_product_attention` / Flash Attention）
- `transformers`, `datasets`, `tokenizers`, `accelerate`, `deepspeed`
- `trl`（SFT / DPO）
- `swanlab`（仅 `llama2` 的预训练/微调可选日志）
- `matplotlib`（训练后绘制 loss 曲线）

### 数据来源（均经 ModelScope / HuggingFace 获取）
| 用途 | 数据集 | 说明 |
| --- | --- | --- |
| 预训练 | `BAAI/IndustryCorpus2` | 多领域中文/英文语料 |
| 预训练（llama2） | `ddzhu123/seq-monkey`（ModelScope） | Mobvoi 通用语料 |
| SFT | `BAAI/Infinity-Instruct`（`7M` + `Gen`） | 指令对话 |
| SFT（llama2） | `BelleGroup/train_3.5M_CN` | 中文对话 |
| 偏好（DPO） | `BAAI/Infinity-Preference` | chosen / rejected 偏好对 |

### 说明与注意事项
- 所有脚本中的**数据路径、模型路径、checkpoint 路径均为实验机上的绝对路径**（如 `/data_vepfs_st_byy/...`），迁移到其它环境时需自行修改为本地路径。
- `llama2` 使用自研 `.pth` checkpoint；`mini_qwen` / `qwen3` 使用 HuggingFace 格式的 checkpoint（含 `trainer.save_model()` 输出）。
- 多卡训练统一采用 **DeepSpeed ZeRO-2 + bf16**，请按实际 GPU 数量修改 `accelerate_config.yaml` 的 `num_processes`。
- 对话统一采用 `ChatML` 模板：`<|im_start|>user\n{问题}<|im_end|>\n<|im_start|>assistant\n`。
