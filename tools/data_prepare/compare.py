import pandas as pd
import os

def find_missing_files(txt_path, csv_path, output_csv='missing_files.csv'):
    """
    对比 TXT 和 CSV 中的文件路径，找出 CSV 中缺失的文件
    """
    
    # 1. 读取 TXT 文件中的路径
    # 使用 set 存储，自动去重且查找速度极快
    with open(txt_path, 'r', encoding='utf-8') as f:
        # strip() 去除换行符和前后空格
        txt_files = {line.strip() for line in f if line.strip()}
    
    print(f"TXT 文件中共有 {len(txt_files)} 条记录")

    # 2. 读取 CSV 文件
    # 假设 CSV 没有表头，或者第一列就是路径
    try:
        df_csv = pd.read_csv(csv_path, header=None)
        # 获取第一列并转为集合
        csv_files = set(df_csv[0].astype(str).str.strip())
    except Exception as e:
        print(f"读取 CSV 出错: {e}")
        return

    print(f"CSV 文件中共有 {len(csv_files)} 条记录")

    # 3. 对比找缺失 (在 TXT 中存在，但在 CSV 中不存在的文件)
    missing_files = []
    for file_path in txt_files:
        if file_path not in csv_files:
            missing_files.append(file_path)

    # 4. 输出结果
    print(f"发现 CSV 缺失文件数量: {len(missing_files)}")
    
    if missing_files:
        # 将缺失列表保存为新的文件，方便查看
        df_missing = pd.DataFrame(missing_files, columns=['Missing_File_Path'])
        df_missing.to_csv(output_csv, index=False, encoding='utf-8-sig')
        print(f"缺失列表已保存至: {output_csv}")
        
        # 打印前5个作为样例
        print("\n前 5 个缺失文件样例:")
        for item in missing_files[:5]:
            print(f"- {item}")
    else:
        print("恭喜！CSV 包含了 TXT 中的所有文件。")

# --- 配置参数 ---
input_txt = '/data_vepfs_st_byy/yangyiran/code/data_prepare/file_list_output.txt'    # 你的 TXT 文件
input_csv = '/data_vepfs_st_byy/yangyiran/code/data_prepare/video_info.csv'    # 你的 CSV 文件

# 执行函数
find_missing_files(input_txt, input_csv)