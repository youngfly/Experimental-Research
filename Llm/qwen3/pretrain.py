import os
import torch
import matplotlib.pyplot as plt
from itertools import chain
from datasets import load_dataset,load_from_disk
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoTokenizer,
    DataCollatorForLanguageModeling,
    Trainer,
    TrainingArguments,
)

def check_and_create_directory(path):
    # 判断路径是否存在
    if not os.path.exists(path):
        # 如果路径不存在，创建文件夹
        os.makedirs(path)
        print(f"文件夹 '{path}' 已成功创建。")
    else:
        print(f"文件夹 '{path}' 已经存在。")

# 加载分词器与模型
output_path = "/data_vepfs_st_byy/yangyiran/checkpoint/qwen3_0.6B"
check_and_create_directory(output_path)

model_path = "/data_vepfs_st_byy/yangyiran/model/Qwen3-0.6B"
config = AutoConfig.from_pretrained(model_path)
print(config)
model = AutoModelForCausalLM.from_config(config, torch_dtype=torch.bfloat16, attn_implementation="flash_attention_2")
tokenizer = AutoTokenizer.from_pretrained(model_path)


# 计算参数数量
num_params = sum(p.numel() for p in model.parameters())
# 转换为 B（Billion）
num_params_b = num_params / 1e9
print(f"模型参数数量: {num_params_b:.2f}B")

data_path = "/data_vepfs_st_byy/yangyiran/data/text2/pt"
cache_dir="/data_vepfs_st_byy/yangyiran/data/text2/pretrain_cache"
CACHE_PATH = "/data_vepfs_st_byy/yangyiran/data/text2/pretrain_tokenized_dataset"


def find_files(dirs):
    files = []
    for dir in dirs:
        base_path = os.path.join(data_path, dir)
        for dirpath, _, filenames in os.walk(base_path):
            for filename in filenames:
                if filename.endswith(".parquet"):
                    full_path = os.path.join(dirpath, filename)
                    files.append(full_path)
    return files


# =========================
# 如果已经处理过，直接加载
# =========================
if os.path.exists(CACHE_PATH):
    print("发现缓存，直接加载...")
    train_dataset = load_from_disk(CACHE_PATH)

else:
    print("开始预处理数据集...")

    # 加载数据集
    directories = [
        "accommodation_catering_hotel",
        "electric_power_energy",
        "medicine_health_psychology_traditional_chinese_medicine",
        "aerospace",
        "film_entertainment",
        "mining",
        "agriculture_forestry_animal_husbandry_fishery",
        "finance_economics",
        "news_media",
        "artificial_intelligence_machine_learning",
        "fire_safety_food_safety",
        "other_information_services_information_security",
        "automobile",
        "game",
        "other_manufacturing",
        "biomedicine",
        "law_judiciary",
        "petrochemical",
        "computer_communication",
        "literature_emotion",
        "real_estate_construction",
        "current_affairs_government_administration",
        "mathematics_statistics",
    ]

    data_files = find_files(directories)

    dataset = load_dataset(
        "parquet",
        data_files=data_files,
        split="train",
        columns=["text"],
        cache_dir=cache_dir
    )

    dataset = dataset.shuffle(seed=42)

    # =========================
    # 预处理函数
    # =========================
    def preprocess_dataset(examples):

        eos_token = "<|im_end|>"

        text_examples = [
            text + eos_token
            for text in examples["text"]
        ]

        tokenized_examples = tokenizer(
            text_examples,
            add_special_tokens=False
        )

        concatenated_examples = {
            k: list(chain(*tokenized_examples[k]))
            for k in tokenized_examples.keys()
        }

        total_length = len(
            concatenated_examples[
                list(concatenated_examples.keys())[0]
            ]
        )

        block_size = 1024

        total_length = (
            total_length // block_size
        ) * block_size

        result = {
            k: [
                t[i:i + block_size]
                for i in range(0, total_length, block_size)
            ]
            for k, t in concatenated_examples.items()
        }

        return result

    # =========================
    # map 预处理
    # =========================
    train_dataset = dataset.map(
        preprocess_dataset,
        batched=True,
        batch_size=5000,
        remove_columns=dataset.column_names,
        num_proc=16,
    )

    # =========================
    # 保存
    # =========================
    print("保存预处理结果...")
    train_dataset.save_to_disk(CACHE_PATH)

    print("保存完成！")


# 数据整理器
collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)

# 训练参数配置
training_args = TrainingArguments(
    output_dir=output_path,
    overwrite_output_dir=True,
    learning_rate=1e-4,
    warmup_ratio=0.1,
    lr_scheduler_type="cosine",
    num_train_epochs=1,
    per_device_train_batch_size=12,
    gradient_accumulation_steps=16,
    save_steps=100_000,  # 保存中间模型
    save_total_limit=3,
    bf16=True,
    # save_only_model=True,
    logging_steps=20,
)

# 初始化Trainer
trainer = Trainer(
    model=model,
    args=training_args,
    data_collator=collator,
    train_dataset=train_dataset,
)

# 开始训练
trainer.train()
trainer.save_model()  # 保存模型
tokenizer.save_pretrained(output_path)  # 保存分词器


def plot_loss(save_directory, log_history):
    """绘制训练损失曲线并保存图像"""
    plt.switch_backend("agg")  # 使用非交互式后端
    key = "loss"  # 默认使用 'loss' 作为绘图的关键字
    steps, metrics = [], []

    # 提取损失数据
    for log_entry in log_history:
        if key in log_entry:
            steps.append(log_entry["step"])
            metrics.append(log_entry[key])

    # 绘制图像
    plt.figure()
    plt.plot(steps, metrics, color="#1f77b4", label="original")
    plt.title(f"Training {key} of {save_directory}")
    plt.xlabel("Step")
    plt.ylabel(key.capitalize())
    plt.legend()

    # 保存图像
    figure_path = os.path.join(save_directory, f"training_{key.replace('/', '_')}.png")
    plt.savefig(figure_path, format="png", dpi=100)
    print(f"Figure saved at: {figure_path}")


# 绘制并保存损失曲线
plot_loss(output_path, trainer.state.log_history)
