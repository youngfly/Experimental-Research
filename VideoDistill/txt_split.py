import os

def split_txt_by_line(input_file, output_folder):
    # 1. 创建存放小文件的文件夹
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)
        print(f"已创建文件夹: {output_folder}")

    # 2. 读取大文件并拆分
    try:
        with open(input_file, 'r', encoding='utf-8') as f:
            for i, line in enumerate(f):
                content = line.strip()
                
                # 跳过空行，防止生成无意义的文件
                if not content:
                    continue
                
                # 定义每一个小文件的文件名（例如 0001.txt, 0002.txt）
                # :04d 表示编号占4位，不足补0，方便排序
                sub_filename = f"{i+1:04d}.txt"
                sub_path = os.path.join(output_folder, sub_filename)
                
                with open(sub_path, 'w', encoding='utf-8') as sub_f:
                    sub_f.write(content)
                
                # 每隔100行打印一次进度，避免刷屏
                if (i + 1) % 100 == 0:
                    print(f"已处理 {i+1} 行...")

        print(f"\n--- 拆分完成 ---")
        print(f"总计生成文件数: {i+1}")
        print(f"保存路径: {os.path.abspath(output_folder)}")

    except FileNotFoundError:
        print(f"错误：找不到文件 {input_file}，请检查路径。")

# --- 参数设置 ---
source_file = '/data_vepfs_st_byy/yangyiran/code/videodisitll/prompts/vbench/all_dimension.txt'  # 你的原始大文件
target_dir = '/data_vepfs_st_byy/yangyiran/data/vbench'    # 存放生成文件的目录

split_txt_by_line(source_file, target_dir)