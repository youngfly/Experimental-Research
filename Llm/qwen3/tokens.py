from datasets import load_from_disk

DATASET_PATH = "/data_vepfs_st_byy/yangyiran/data/text2/pt_tokenized"

dataset = load_from_disk(DATASET_PATH)

block_size = 1024

total_tokens = len(dataset) * block_size

print("\n========== 统计结果 ==========")

print(f"Pretrain Samples: {len(dataset):,}")

print(f"Total Tokens: {total_tokens:,}")

print(f"Total Tokens (B): {total_tokens / 1e9:.4f}B")

print(f"Total Tokens (M): {total_tokens / 1e6:.2f}M")

print("================================")


DATASET_PATH = "/data_vepfs_st_byy/yangyiran/data/text2/sft_token"

dataset = load_from_disk(DATASET_PATH)

block_size = 1024

total_tokens = len(dataset) * block_size

print("\n========== 统计结果 ==========")

print(f"SFT Samples: {len(dataset):,}")

print(f"Total Tokens: {total_tokens:,}")

print(f"Total Tokens (B): {total_tokens / 1e9:.4f}B")

print(f"Total Tokens (M): {total_tokens / 1e6:.2f}M")

print("================================")


DATASET_PATH = "/data_vepfs_st_byy/yangyiran/data/text2/dpo_token"

dataset = load_from_disk(DATASET_PATH)

block_size = 1024

total_tokens = len(dataset) * block_size

print("\n========== 统计结果 ==========")

print(f"DPO Samples: {len(dataset):,}")

print(f"Total Tokens: {total_tokens:,}")

print(f"Total Tokens (B): {total_tokens / 1e9:.4f}B")

print(f"Total Tokens (M): {total_tokens / 1e6:.2f}M")

print("================================")