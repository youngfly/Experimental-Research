import os
from datasets import load_dataset
from transformers import AutoTokenizer

# 1. 基础配置
model_path = "/data_vepfs_st_byy/yangyiran/model/Qwen3-0.6B"  # 沿用你 SFT 后的 checkpoint
processed_data_path = "/data_vepfs_st_byy/yangyiran/data/text2/dpo_token"
cache_dir="/data_vepfs_st_byy/yangyiran/data/text2/dpo_cache"
data_files = ["/data_vepfs_st_byy/yangyiran/data/text2/dpo/train-00000-of-00001.parquet", "/data_vepfs_st_byy/yangyiran/data/text2/dpo/test-00000-of-00001.parquet"]

print("正在加载分词器...")
tokenizer = AutoTokenizer.from_pretrained(model_path)

print("正在加载 DPO 原始数据集...")
dataset = load_dataset("parquet", data_files=data_files, split="train", cache_dir=cache_dir)
dataset = dataset.shuffle(seed=42)

# 2. 核心预处理与 Tokenize 逻辑
def tokenize_dpo_func(examples):
    batch_prompt_ids = []
    batch_prompt_mask = []
    batch_chosen_ids = []
    batch_chosen_mask = []
    batch_rejected_ids = []
    batch_rejected_mask = []

    for i in range(len(examples["prompt"])):
        # 构建 ChatML 格式的纯 Prompt 文本
        prompt_text = f"<|im_start|>user\n{examples['prompt'][i]}<|im_end|>\n<|im_start|>assistant\n"
        
        # 校验并提取响应内容
        assert examples["chosen"][i][1]["role"] == "assistant"
        chosen_text = f"{examples['chosen'][i][1]['content']}<|im_end|>"
        
        assert examples["rejected"][i][1]["role"] == "assistant"
        rejected_text = f"{examples['rejected'][i][1]['content']}<|im_end|>"

        # 分别进行无填充(padding=False)、无截断的分词，保留原始 token 数组
        tokenized_p = tokenizer(prompt_text, add_special_tokens=False)
        tokenized_c = tokenizer(chosen_text, add_special_tokens=False)
        tokenized_r = tokenizer(rejected_text, add_special_tokens=False)

        # 收集输入
        batch_prompt_ids.append(tokenized_p["input_ids"])
        batch_prompt_mask.append(tokenized_p["attention_mask"])
        
        batch_chosen_ids.append(tokenized_c["input_ids"])
        batch_chosen_mask.append(tokenized_c["attention_mask"])
        
        batch_rejected_ids.append(tokenized_r["input_ids"])
        batch_rejected_mask.append(tokenized_r["attention_mask"])

    # 严格匹配 DPOTrainer 内部所需的底层字段格式
    return {
        "prompt_input_ids": batch_prompt_ids,
        "prompt_attention_mask": batch_prompt_mask,
        "chosen_input_ids": batch_chosen_ids,
        "chosen_attention_mask": batch_chosen_mask,
        "rejected_input_ids": batch_rejected_ids,
        "rejected_attention_mask": batch_rejected_mask,
    }

print("正在进行全量 DPO 数据多进程分词预处理...")
processed_dataset = dataset.map(
    tokenize_dpo_func,
    batched=True,
    batch_size=5000,
    num_proc=16,
    remove_columns=dataset.column_names,  # 清理原始的非 token 字段
    desc="Tokenizing DPO dataset"
)

# 3. 保存到本地
print(f"预处理完成！正在保存到本地目录: {processed_data_path}")
processed_dataset.save_to_disk(processed_data_path)
print("保存成功！DPO 数据集已就绪。")