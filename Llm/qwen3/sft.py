import os
import torch
import matplotlib.pyplot as plt

from dataclasses import dataclass

from datasets import load_from_disk

from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    Trainer,
    TrainingArguments,
)


# =====================================================
# 路径配置
# =====================================================

output_path = "/data_vepfs_st_byy/yangyiran/checkpoint/qwen3_0.6B_sft"

model_path = "/data_vepfs_st_byy/yangyiran/checkpoint/qwen3_0.6B/checkpoint-16230"

dataset_path = "/data_vepfs_st_byy/yangyiran/data/text2/sft_token"


# =====================================================
# 加载数据集
# =====================================================

print("Loading dataset...")

dataset = load_from_disk(dataset_path)

print(dataset)
print(dataset.features)
print(dataset[0].keys())

# 检查数据格式
assert "input_ids" in dataset.column_names
assert "labels" in dataset.column_names


# =====================================================
# 加载模型
# =====================================================

print("Loading model...")

model = AutoModelForCausalLM.from_pretrained(
    model_path,
    torch_dtype=torch.bfloat16,
    attn_implementation="flash_attention_2",
)

tokenizer = AutoTokenizer.from_pretrained(model_path)

# Qwen 必须设置
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

model.config.pad_token_id = tokenizer.pad_token_id


# =====================================================
# Data Collator
# =====================================================

@dataclass
class SFTDataCollator:
    tokenizer: AutoTokenizer

    def __call__(self, features):

        input_ids = [f["input_ids"] for f in features]
        labels = [f["labels"] for f in features]

        batch = self.tokenizer.pad(
            {"input_ids": input_ids},
            padding=True,
            return_tensors="pt",
        )

        max_len = batch["input_ids"].shape[1]

        padded_labels = []

        for label in labels:

            padded_labels.append(
                label + [-100] * (max_len - len(label))
            )

        batch["labels"] = torch.tensor(
            padded_labels,
            dtype=torch.long,
        )

        return batch


data_collator = SFTDataCollator(tokenizer)


# =====================================================
# 训练参数
# =====================================================

training_args = TrainingArguments(
    output_dir=output_path,
    overwrite_output_dir=True,
    learning_rate=1e-5,
    warmup_ratio=0.1,
    lr_scheduler_type="cosine",
    num_train_epochs=3,
    per_device_train_batch_size=12,
    gradient_accumulation_steps=16,
    save_strategy="epoch",
    save_total_limit=3,
    bf16=True,
    logging_steps=20,
    report_to="none",
    dataloader_num_workers=8,
    remove_unused_columns=False,)



# =====================================================
# Trainer
# =====================================================

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=dataset,
    data_collator=data_collator,
)


# =====================================================
# 开始训练
# =====================================================

print("Start Training...")

trainer.train()

print("Training Finished")


# =====================================================
# 保存模型
# =====================================================

trainer.save_model(output_path)

tokenizer.save_pretrained(output_path)

print(f"Model saved to {output_path}")


# =====================================================
# 绘制 Loss 曲线
# =====================================================

def plot_loss(save_directory, log_history):

    plt.switch_backend("agg")

    steps = []
    losses = []

    for item in log_history:

        if "loss" in item:

            steps.append(item["step"])
            losses.append(item["loss"])

    if len(losses) == 0:
        print("No loss found.")
        return

    plt.figure(figsize=(8, 5))

    plt.plot(steps, losses)

    plt.xlabel("Step")
    plt.ylabel("Loss")
    plt.title("Training Loss")

    save_path = os.path.join(
        save_directory,
        "training_loss.png"
    )

    plt.savefig(save_path, dpi=150)

    print(f"Loss curve saved to {save_path}")


plot_loss(
    output_path,
    trainer.state.log_history,
)