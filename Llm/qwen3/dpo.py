import os
import torch
import matplotlib.pyplot as plt
from datasets import load_from_disk
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import DPOConfig, DPOTrainer

# 1. 基础路径配置
output_path = "results/dpo"
model_path = "results/sft/checkpoint-15461"
processed_data_path = "data/processed_dpo"

print("正在从本地加载预处理完成的 DPO Token 数据...")
train_dataset = load_from_disk(processed_data_path)

print("正在加载模型和分词器...")
model = AutoModelForCausalLM.from_pretrained(
    model_path, 
    torch_dtype=torch.bfloat16, 
    attn_implementation="flash_attention_2"
)
tokenizer = AutoTokenizer.from_pretrained(model_path)

# 2. DPO 参数配置
training_args = DPOConfig(
    output_dir=output_path,
    overwrite_output_dir=True,
    learning_rate=5e-7,
    warmup_ratio=0.1,
    lr_scheduler_type="cosine",
    num_train_epochs=3,
    per_device_train_batch_size=4,
    gradient_accumulation_steps=16,
    save_strategy="epoch",  
    save_total_limit=3,
    bf16=True,
    logging_steps=20,
    # 告诉 Trainer 我们直接用底层加工好的预分词字段
    precomputed_wrapper=True, 
)

# 3. 初始化 DPOTrainer
trainer = DPOTrainer(
    model=model,
    train_dataset=train_dataset,
    args=training_args,
    tokenizer=tokenizer,
    max_length=1024,         # 最终的截断长度上限
    max_prompt_length=512,   # prompt 截断长度上限
)

# 4. 开始训练
print("启动 DPO 训练...")
trainer.train()
trainer.save_model()  
tokenizer.save_pretrained(output_path)  

# 5. 绘制并保存损失曲线
def plot_loss(save_directory, log_history):
    plt.switch_backend("agg")  
    key = "loss"  
    steps, metrics = [], []

    for log_entry in log_history:
        if key in log_entry:
            steps.append(log_entry["step"])
            metrics.append(log_entry[key])

    plt.figure()
    plt.plot(steps, metrics, color="#1f77b4", label="original")
    plt.title(f"Training {key} of {save_directory}")
    plt.xlabel("Step")
    plt.ylabel(key.capitalize())
    plt.legend()

    figure_path = os.path.join(save_directory, f"training_{key.replace('/', '_')}.png")
    plt.savefig(figure_path, format="png", dpi=100)
    print(f"Figure saved at: {figure_path}")

plot_loss(output_path, trainer.state.log_history)