import json
import nltk
import string
from nltk import FreqDist
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

# ✅ 第一次使用时需要下载
# nltk.download("punkt")
# nltk.download("stopwords")
# nltk.download('punkt_tab')

# ✅ 读取 JSON 文件
with open("/home/yangyiran/code/yyr_tools/data_prepare/result.json", "r", encoding="utf-8") as f:
    data = json.load(f)

# ✅ 提取所有 context 字段内容并合并
# all_text = " ".join(item.get("context", "") for item in data if "context" in item)

# 提取GM里面的提示词
all_text = " ".join(
    item["context"]  
    for item in data
    if "context" in item and "name" in item and "GMRW" in item["name"]
)


# ✅ 文本预处理
all_text = all_text.lower()  # 小写化
tokens = word_tokenize(all_text)  # 分词

# ✅ 加载英文停用词 + 标点符号
stop_words = set(stopwords.words("english"))
punct = set(string.punctuation)

# ✅ 过滤无效词：停用词 + 标点 + 数字 + 长度为1的词
filtered_tokens = [
    word for word in tokens
    if word not in stop_words
    and word not in punct
    and word.isalpha()
    and len(word) > 1
]

# ✅ 词频统计
freq_dist = FreqDist(filtered_tokens)
top_100 = freq_dist.most_common(100)

# ✅ 保存结果到 txt 文件
with open("top_100_keywords_GMRW.txt", "w", encoding="utf-8") as f:
    for word, count in top_100:
        f.write(f"{word}: {count}\n")

print("✅ 已完成高频关键词提取，结果保存在 top_100_keywords_GMRW.txt")
