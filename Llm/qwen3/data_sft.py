import os
from datasets import load_dataset
from transformers import AutoTokenizer

model_path = "/data_vepfs_st_byy/yangyiran/model/Qwen3-0.6B"
save_path = "/data_vepfs_st_byy/yangyiran/data/text2/sft_token"
cache_dir="/data_vepfs_st_byy/yangyiran/data/text2/sft_cache"

tokenizer = AutoTokenizer.from_pretrained(model_path)

MAX_LENGTH = 1024

response_template = "<|im_start|>assistant\n"
response_ids = tokenizer.encode(
    response_template,
    add_special_tokens=False
)

def find_files(dirs):
    files = []
    for dir in dirs:
        base_path = os.path.join("/data_vepfs_st_byy/yangyiran/data/text2/sft", dir)

        for dirpath, _, filenames in os.walk(base_path):
            for filename in filenames:
                if filename.endswith(".parquet"):
                    files.append(
                        os.path.join(dirpath, filename)
                    )

    return files


directories = ["7M", "Gen"]

dataset = load_dataset(
    "parquet",
    data_files=find_files(directories),
    split="train",
    columns=["conversations"],
    cache_dir=cache_dir
)


def preprocess(example):

    input_ids_list = []
    labels_list = []

    for conversations in example["conversations"]:

        human_text = ""
        gpt_text = ""

        for item in conversations:

            if item["from"] == "human":
                human_text = item["value"]

            elif item["from"] == "gpt":
                gpt_text = item["value"]

        text = (
            f"<|im_start|>user\n"
            f"{human_text}<|im_end|>\n"
            f"<|im_start|>assistant\n"
            f"{gpt_text}<|im_end|>"
        )

        ids = tokenizer(
            text,
            truncation=True,
            max_length=MAX_LENGTH,
            add_special_tokens=False
        )["input_ids"]

        labels = [-100] * len(ids)

        for i in range(len(ids) - len(response_ids)):

            if ids[i:i+len(response_ids)] == response_ids:

                start = i + len(response_ids)

                labels[start:] = ids[start:]

                break

        input_ids_list.append(ids)
        labels_list.append(labels)

    return {
        "input_ids": input_ids_list,
        "labels": labels_list,
    }


dataset = dataset.map(
    preprocess,
    batched=True,
    batch_size=5000,
    num_proc=16,
    remove_columns=dataset.column_names,
)

print(dataset[0])

dataset.save_to_disk(save_path)

print(f"saved to {save_path}")