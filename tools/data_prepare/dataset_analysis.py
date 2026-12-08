import json
import os
from pathlib import Path

def process_txt_to_json(input_folder, output_file):
    results = []
    input_path = Path(input_folder)

    # 遍历文件夹下所有的 txt 文件
    for file_path in input_path.glob("*.txt"):
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                # 解析原本的 txt 内容（假设它是 JSON 格式字符串）
                data = json.load(f)
                
                # 核心逻辑：仅记录 football 为 1 的数据
                if data.get("football") == 1:
                    results.append({
                        "name": file_path.name,      # 文件名
                        "content": data.get("content", "") # 对应内容
                    })
        except (json.JSONDecodeError, IOError) as e:
            print(f"跳过错误文件 {file_path.name}: {e}")

    # 将结果保存为标准的 JSON 格式
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=4)
    
    print(f"处理完成！共提取 {len(results)} 条数据，已保存至: {output_file}")

# --- 使用示例 ---
# 替换为你的 txt 文件夹路径和输出文件名
folder_dir = "/data_vepfs_st_byy/yangyiran/data/football-txt" 
output_json = "football_data.json"

process_txt_to_json(folder_dir, output_json)