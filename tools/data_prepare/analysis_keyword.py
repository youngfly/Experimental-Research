import json

# 文件路径（可根据需要修改）
KEYWORDS_FILE = "/home/yangyiran/code/yyr_tools/data_prepare/sjt_gm/top_100_keywords_GMRW.txt"
CONTEXT_FILE = "/home/yangyiran/code/yyr_tools/data_prepare/result.json"
OUTPUT_FILE = "/home/yangyiran/code/yyr_tools/data_prepare/sjt_gm/top_100_contexts_by_keyword_match.txt"
OUTPUT_FILE_NEW = "/home/yangyiran/code/yyr_tools/data_prepare/sjt_gm/top_100_contexts.txt"

def load_keywords(filepath):
    with open(filepath, "r", encoding="utf-8") as f:
        return set(line.strip().split(":")[0].lower() for line in f if ":" in line)

def load_context_data(filepath):
    with open(filepath, "r", encoding="utf-8") as f:
        return json.load(f)

def score_contexts(data, keywords):
    scored = []
    for item in data:
        context = item.get("context", "").lower()
        score = sum(1 for word in keywords if word in context)
        scored.append((score, item))
    return scored

def write_top_contexts(scored_contexts, output_path, top_n=100):
    top = sorted(scored_contexts, key=lambda x: x[0], reverse=True)[:top_n]
    with open(output_path, "w", encoding="utf-8") as f:
        for i, (score, item) in enumerate(top, 1):
            f.write(f"[{i}] name: {item.get('name', 'N/A')}\n")
            f.write(f"Matched Keywords: {score}\n")
            f.write(item.get("context", "").strip() + "\n\n")
    print(f"✅ Top {top_n} contexts saved to: {output_path}")


def write_only_top_contexts(scored_contexts, output_path, top_n=100):
    top = sorted(scored_contexts, key=lambda x: x[0], reverse=True)[:top_n]
    with open(output_path, "w", encoding="utf-8") as f:
        for i, (score, item) in enumerate(top, 1):
            f.write(item.get("context", "").strip() + "\n")
    print(f"✅ Top {top_n} contexts saved to: {output_path}")


def main():
    print("🔍 Loading keywords and contexts...")
    keywords = load_keywords(KEYWORDS_FILE)
    data = load_context_data(CONTEXT_FILE)

    print("🧮 Scoring contexts by keyword matches...")
    scored_contexts = score_contexts(data, keywords)

    print("📤 Writing top 100 contexts...")
    write_top_contexts(scored_contexts, OUTPUT_FILE)
    write_only_top_contexts(scored_contexts, OUTPUT_FILE_NEW)

if __name__ == "__main__":
    main()
