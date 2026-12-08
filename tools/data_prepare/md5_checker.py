# 文件：md5_checker.py
import os
import hashlib
from collections import defaultdict

def compute_md5(file_path, chunk_size=8192):
    md5 = hashlib.md5()
    try:
        with open(file_path, 'rb') as f:
            while chunk := f.read(chunk_size):
                md5.update(chunk)
        return md5.hexdigest()
    except Exception as e:
        print(f"Error reading {file_path}: {e}")
        return None

def find_duplicate_files_by_md5(directory):
    md5_dict = defaultdict(list)
    for root, _, files in os.walk(directory):
        for name in files:
            file_path = os.path.join(root, name)
            file_md5 = compute_md5(file_path)
            if file_md5:
                md5_dict[file_md5].append(file_path)
    duplicates = {md5: paths for md5, paths in md5_dict.items() if len(paths) > 1}
    return md5_dict, duplicates

def print_duplicates(duplicates):
    if not duplicates:
        print("No duplicate files found.")
    else:
        print("Duplicate files found:")
        for md5, files in duplicates.items():
            print(f"\nMD5: {md5}")
            for file in files:
                print(f"  {file}")

def write_all_md5s_to_file(md5_dict, output_path="md5_list.txt"):
    try:
        with open(output_path, 'w') as f:
            for md5, file_list in md5_dict.items():
                for file in file_list:
                    f.write(f"{md5}  {file}\n")
        print(f"✔ 所有文件的 MD5 已写入: {output_path}")
    except Exception as e:
        print(f"❌ 写入 MD5 文件时出错: {e}")

if __name__ == "__main__":
    folder_to_check = "/home/yangyiran/data/video"

    if os.path.isdir(folder_to_check):
        md5_dict, duplicates = find_duplicate_files_by_md5(folder_to_check)
        print_duplicates(duplicates)
        write_all_md5s_to_file(md5_dict)
    else:
        print("❌ 提供的路径无效或不是一个文件夹。")
