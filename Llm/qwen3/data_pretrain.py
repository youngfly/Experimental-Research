import os
from itertools import chain
from datasets import load_dataset, load_from_disk
import os
import torch
import matplotlib.pyplot as plt
from itertools import chain
from datasets import load_dataset
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoTokenizer,
    DataCollatorForLanguageModeling,
    Trainer,
    TrainingArguments,
)

CACHE_PATH = "/data_vepfs_st_byy/yangyiran/data/text2/sft_tokenized_dataset"
data_path = "/data_vepfs_st_byy/yangyiran/data/text2/pt"
model_path = "/data_vepfs_st_byy/yangyiran/model/Qwen3-0.6B"
tokenizer = AutoTokenizer.from_pretrained(model_path)
cache_dir="/data_vepfs_st_byy/yangyiran/data/text2/sft_cache"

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