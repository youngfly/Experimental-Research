import json
from collections import Counter
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import os
import warnings

warnings.filterwarnings("ignore", category=UserWarning)

def split_items(text):
    """支持以 | 或 , 分隔的多项标签"""
    if not text:
        return []
    return [item.strip() for part in text.split("|") for item in part.split(",") if item.strip()]

def plot_bar(counter: Counter, title: str, filename: str, top_n=20):
    """绘制频数条形图"""
    most_common = counter.most_common(top_n)
    labels, counts = zip(*most_common)

    plt.figure(figsize=(12, 6))
    bars = plt.barh(labels, counts, color='skyblue')
    plt.xlabel("频数")
    plt.title(title)
    plt.gca().invert_yaxis()
    for bar in bars:
        width = bar.get_width()
        plt.text(width + 0.5, bar.get_y() + bar.get_height() / 2, str(int(width)), va='center')
    plt.tight_layout()
    plt.savefig(filename)
    plt.close()
    print(f"✅ 图像已保存：{filename}")

def save_counter_to_txt(counter: Counter, filename: str, title: str):
    """将统计信息保存到 txt 文件"""
    with open(filename, 'w', encoding='utf-8') as f:
        f.write(f"{title}\n\n")
        for k, v in counter.most_common():
            f.write(f"{k}: {v}\n")
    print(f"📝 已保存统计结果到：{filename}")

def count_fields_and_plot(json_path):
    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    camera_counter = Counter()
    style_counter = Counter()

    for item in data:
        cam = item.get("camera_movement", "")
        styles = item.get("style", "")
        camera_counter.update(split_items(cam))
        style_counter.update(split_items(styles))

    print("\n📷 Camera Movement frequency: ")
    for k, v in camera_counter.most_common():
        print(f"{k}: {v}")

    print("\n🎨 Style frequency:")
    for k, v in style_counter.most_common():
        print(f"{k}: {v}")

    # 保存到 txt 文件
    save_counter_to_txt(camera_counter, "camera_movement_freq.txt", "📷 Camera Movement Frequency")
    save_counter_to_txt(style_counter, "style_freq.txt", "🎨 Style Frequency")

    # 如果你需要中文支持就取消注释：
    # set_chinese_font()

    # 绘图
    plot_bar(camera_counter, "Camera Movement", "camera_movement_freq.png")
    plot_bar(style_counter, "Style", "style_freq.png")

# 调用
count_fields_and_plot("result.json")
