import os
import re

def write_non_chinese_content(source_directory, output_file):
    """
    遍历指定目录中的所有 .txt 文件，将不包含中文的非空内容写入新的文本文件。
    
    :param source_directory: 要搜索的目录路径
    :param output_file: 输出的文本文件路径
    """
    def contains_chinese(text):
        for char in text:
            if '\u4e00' <= char <= '\u9fff':  # 中文字符的范围
                return True
        return False

    with open(output_file, 'w', encoding='utf-8') as outfile:
        for root, _, files in os.walk(source_directory):
            for file in files:
                if file.lower().endswith('.txt'):
                    file_path = os.path.join(root, file)
                    with open(file_path, 'r', encoding='utf-8') as src_file:
                        lines = src_file.readlines()
                        # 过滤出非空行
                        non_empty_lines = [line for line in lines if line.strip() != '']
                        full_content = ''.join(non_empty_lines)
                        # 如果内容不包含中文且至少有一行非空行才写入
                        if non_empty_lines and not contains_chinese(full_content):
                            outfile.write(f"\n--- 内容来自文件: {file} ---\n")
                            outfile.writelines(non_empty_lines)

    print(f"✅ 完成：输出文件已生成 → {output_file}")



def write_non_english_content(source_directory, output_file):
    """
    遍历指定目录中的所有 .txt 文件，将不包含英文的内容写入新的文本文件。
    :param source_directory: 要搜索的目录路径
    :param output_file: 输出的文本文件路径
    """
    def contains_english(text):
        # 使用正则表达式检查文本中是否包含英文字符（大小写字母）
        return bool(re.search(r'[a-zA-Z]', text))
    with open(output_file, 'w', encoding='utf-8') as outfile:
        for root, _, files in os.walk(source_directory):
            for file in files:
                if file.lower().endswith('.txt'):
                    file_path = os.path.join(root, file)
                    with open(file_path, 'r', encoding='utf-8') as src_file:
                        content = src_file.read()
                        if not contains_english(content):
                            outfile.write(f"\n--- 内容来自文件: {file} ---\n")
                            outfile.write(content)


def count_lines_in_txt(file_path):
    """
    读取指定的 .txt 文件，并返回文件中的行数。
    
    :param file_path: 需要读取的 .txt 文件路径
    :return: 文件的行数
    """
    try:
        with open(file_path, 'r', encoding='utf-8') as file:
            lines = file.readlines()  # 读取所有行
            line_count = len(lines)   # 获取行数
            return line_count
    except FileNotFoundError:
        print(f"文件 {file_path} 未找到.")
        return 0
    except Exception as e:
        print(f"读取文件时发生错误: {e}")
        return 0


def write_english_and_chinese_content(source_directory, output_file):
    """
    遍历指定目录中的所有 .txt 文件，将既包含英文又包含中文的内容写入新的文本文件。

    :param source_directory: 要搜索的目录路径
    :param output_file: 输出的文本文件路径
    """
    def contains_english_and_chinese(text):
        # 检查是否包含英文
        has_english = bool(re.search(r'[a-zA-Z]', text))
        # 检查是否包含中文
        has_chinese = bool(re.search(r'[\u4e00-\u9fff]', text))
        return has_english and has_chinese  # 如果同时包含英文和中文，返回 True

    with open(output_file, 'w', encoding='utf-8') as outfile:
        for root, _, files in os.walk(source_directory):
            for file in files:
                if file.lower().endswith('.txt'):
                    file_path = os.path.join(root, file)
                    with open(file_path, 'r', encoding='utf-8') as src_file:
                        content = src_file.read()
                        if contains_english_and_chinese(content):
                            outfile.write(f"\n--- 内容来自文件: {file} ---\n")
                            outfile.write(content)


# 示例用法
print("demo")
source_directory = ".\9000组\交付数据_505组_20250126"  # 替换为你的目录路径
output_txt_file = ".\\en_check.txt"  # 替换为你的输出文件路径
write_non_chinese_content(source_directory, output_txt_file) # check en


output_txt_file = ".\\ch_check.txt"  # 替换为你的输出文件路径
write_non_english_content(source_directory, output_txt_file) # check ch

output_txt_file = ".\\eng_and_chinese.txt"  # 替换为你的输出文件路径
write_english_and_chinese_content(source_directory, output_txt_file)

line_count = count_lines_in_txt(".\\en_check.txt")
print(f"文件 eng 中的行数为: {(line_count - 1) /2}")

line_count = count_lines_in_txt(".\\ch_check.txt")
print(f"文件 ch 中的行数为: {(line_count - 1) /2}")