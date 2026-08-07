import os
import csv

def collect_video_text_pairs(directory, output_csv='output.csv'):
    # 用于存储结果的列表
    data = []

    # 遍历目录，查找所有文件
    files = os.listdir(directory)

    # 过滤出所有.mp4文件
    mp4_files = [f for f in files if f.endswith('.mp4')]

    for mp4_file in mp4_files:
        # 获取不带扩展名的主文件名
        base_name = os.path.splitext(mp4_file)[0]
        txt_file = f"{base_name}_en.txt"
        txt_path = os.path.join(directory, txt_file)
        mp4_path = os.path.join(directory, mp4_file)

        # 读取txt内容
        if os.path.exists(txt_path):
            with open(txt_path, 'r', encoding='utf-8') as f:
                text = f.read().strip().replace('\n', ' ')
        else:
            text = ""  # 若无文本，填空

        # 添加到数据列表
        data.append({
            "file_name": mp4_file,
            "text": text
        })

    # 写入到CSV文件
    with open(os.path.join(directory, output_csv), 'w', newline='', encoding='utf-8') as csvfile:
        fieldnames = ['file_name', 'text']
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()
        for row in data:
            writer.writerow(row)

    print(f"Saved {len(data)} entries to {output_csv}")

# 用法示例（替换为你自己的路径）
collect_video_text_pairs("your/dataset/path")
