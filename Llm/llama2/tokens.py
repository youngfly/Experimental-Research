import json
from transformers import AutoTokenizer
from tqdm import tqdm
import multiprocessing

# 配置路径
TOKENIZER_PATH = "/data_vepfs_st_byy/yangyiran/data/text_pretrain/tokenizer_k2" # 换成你训练好的分词器路径
DATA_PATH = "/data_vepfs_st_byy/yangyiran/data/text_sft/train_3.5M_CN.json"
NUM_PROC = 128  # 根据你的 CPU 核心数调整

def count_line_tokens(line):
    try:
        data = json.loads(line)
        # 根据你的 jsonl 结构获取文本字段，例如 'text' 或 'content'
        # 如果是对话格式，需要合并对话内容
        text = ""
        if "conversations" in data:
            for msg in data["conversations"]:
                text += msg["value"]
        elif "text" in data:
            text = data["text"]
            
        # 使用 fast tokenizer 进行编码并计算长度
        tokens = tokenizer.encode(text, add_special_tokens=False)
        return len(tokens)
    except:
        return 0

def main():
    global tokenizer
    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_PATH)
    
    total_tokens = 0
    # 使用 pool.imap 处理大文件，避免一次性加载到内存
    with open(DATA_PATH, 'r', encoding='utf-8') as f:
        # 获取总行数用于进度条（可用 wc -l 提前查好填入）
        with multiprocessing.Pool(NUM_PROC) as pool:
            for count in tqdm(pool.imap(count_line_tokens, f, chunksize=100), desc="Counting Tokens"):
                total_tokens += count

    print(f"\n==============================")
    print(f"总 Token 数量: {total_tokens}")
    print(f"按 1B = 10亿计算: {total_tokens / 1e9:.2f} B Tokens")
    print(f"==============================")

if __name__ == "__main__":
    main()