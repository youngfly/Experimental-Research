import os
import glob
import re
import py7zr
import zipfile

def merge_split_archive_and_extract(folder):
    # 找到所有分卷文件（支持 zip.* 或 7z.*）
    parts = sorted(glob.glob(os.path.join(folder, "*.*.[0-9][0-9][0-9]")), 
                   key=lambda x: int(x.split(".")[-1]))
    if not parts:
        print("❌ 未找到分卷文件，请检查路径。")
        return
    
    # 自动识别基名和格式
    base_name = re.sub(r"\.\d{3}$", "", parts[0])  # 去掉 .001
    output_file = base_name  # 合并后的完整文件名
    extract_folder = os.path.join(folder, "extracted_files")
    
    print(f"找到 {len(parts)} 个分卷文件，开始合并为：{output_file}")
    with open(output_file, 'wb') as outfile:
        for part in parts:
            print(f"  合并：{os.path.basename(part)}")
            with open(part, 'rb') as infile:
                outfile.write(infile.read())
    print("✅ 合并完成")

    # 解压
    print(f"开始解压到：{extract_folder}")
    os.makedirs(extract_folder, exist_ok=True)

    if output_file.lower().endswith(".zip"):
        with zipfile.ZipFile(output_file, 'r') as zip_ref:
            zip_ref.extractall(extract_folder)
    elif output_file.lower().endswith(".7z"):
        with py7zr.SevenZipFile(output_file, mode='r') as archive:
            archive.extractall(path=extract_folder)
    else:
        print("⚠ 暂不支持此压缩格式，请手动解压。")
        return
    
    print("✅ 解压完成")

if __name__ == "__main__":
    folder_path = "."  # 当前目录
    merge_split_archive_and_extract(folder_path)
