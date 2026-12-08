import os
import shutil
import random
from collections import defaultdict

def sample_txt_files_by_category(src_dir, dst_dir, sample_count=10):
    """
    src_dir: 存放 txt 的源文件夹
    dst_dir: 抽样后 txt 存放的目标文件夹
    sample_count: 每个中文类别抽取的数量
    """
    if not os.path.exists(dst_dir):
        os.makedirs(dst_dir)

    # 1. 扫描并按中文类别分组
    category_map = defaultdict(list)
    
    for filename in os.listdir(src_dir):
        # 仅处理带有 _en.txt 后缀的文件
        if filename.endswith("_en.txt"):
            parts = filename.split('_')
            # 确保格式至少包含 [前缀, 类别, ...]
            if len(parts) >= 2:
                category = parts[1]  # 提取中文类别，如 "游泳"
                category_map[category].append(filename)

    print(f"--- 类别扫描报告 ---")
    for cat, files in category_map.items():
        print(f"类别: {cat: <6} | 总计: {len(files)} 个文件")

    # 2. 执行随机抽样并保存
    total_sampled = 0
    print(f"\n--- 开始抽样 (目标每类 {sample_count} 个) ---")
    
    for category, files in category_map.items():
        # 如果该类文件数少于设定值，则抽取该类所有文件
        actual_size = min(len(files), sample_count)
        sampled_list = random.sample(files, actual_size)
        
        for filename in sampled_list:
            src_path = os.path.join(src_dir, filename)
            dst_path = os.path.join(dst_dir, filename)
            
            # 使用 copy 复制文件到新目录
            shutil.copy(src_path, dst_path)
            total_sampled += 1
            
        print(f"成功为类别 [{category}] 抽取并保存了 {actual_size} 个文件")

    print("-" * 35)
    print(f"任务完成！总共抽样了 {total_sampled} 个 .txt 文件至: {dst_dir}")

# --- 使用设置 ---
# 如果你希望每次抽样的结果都一样，可以取消下面这行的注释
# random.seed(42)

source_path = "/data/yangyiran/data/dmd_data/sport_en"      # 你的原始 txt 文件夹路径
target_path = "/data/yangyiran/data/dmd_data/sport_en_sa"  # 想要保存到的新路径

sample_txt_files_by_category(source_path, target_path, sample_count=20)