import os

def merge_prompts(input_folder, output_file):
    # 确保输出目录存在
    output_dir = os.path.dirname(output_file)
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir)

    with open(output_file, 'w', encoding='utf-8') as outfile:
        # 获取文件夹下所有 txt 文件并排序，确保合并顺序可控
        filenames = sorted([f for f in os.listdir(input_folder) if f.endswith('.txt')])
        
        count = 0
        for filename in filenames:
            file_path = os.path.join(input_folder, filename)
            
            with open(file_path, 'r', encoding='utf-8') as infile:
                # 读取内容，去掉首尾空格/换行
                content = infile.read().strip()
                
                if content:  # 如果文件不是空的
                    # 写入新文件并换行
                    outfile.write(content + '\n')
                    count += 1
        
    print(f"处理完成！共合并了 {count} 条提示词到: {output_file}")

# --- 使用设置 ---
folder_path = '/data_vepfs_st_byy/yangyiran/data/all3_final_txt_0128'  # 你的存放单条提示词的文件夹路径
target_path = '/data_vepfs_st_byy/yangyiran/code/videodisitll/prompt/all3_final_txt_0128.txt' # 合并后的文件名

merge_prompts(folder_path, target_path)