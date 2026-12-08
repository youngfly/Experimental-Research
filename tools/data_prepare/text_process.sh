#!/bin/sh

# 目标文件夹（cp 命令的目标目录）
TARGET_CP_DIR="/mnt/raid0/shiting_all/tmp/0409_1030_txt"

# Python 脚本的源参数 (-s) 修改过的_w.txt文件夹
PYTHON_SOURCE_DIR="/mnt/raid0/shiting_all/tmp/0409_1030"

# 源文件夹（cp 命令的源目录） # 未修改前的全量txt文件夹
SOURCE_CP_DIR="/mnt/raid0/shiting_all/tmp/text_data/"

# Python 脚本的目标参数 (-o) 替换后全量txt文件夹
PYTHON_OUTPUT_DIR="${TARGET_CP_DIR}"

# Python 脚本路径
PYTHON_SCRIPT_PATH="/mnt/raid0/tmp/code/replace_txt_0407.py"

echo "\n===== 步骤1 去重====="

# 删除空文件
find "${PYTHON_SOURCE_DIR}" -type f -name "*.txt" -size -200c -exec echo "删除空文件: {}" \; -exec rm {} \;

# 递归查找所有 .txt 文件，按“目录+基础前缀”分组，保留每组内时间戳最新的文件
# 用法：在目标目录下执行，或者将脚本放在父目录运行

find "${PYTHON_SOURCE_DIR}" -type f -name "*.txt" | while read -r file; do
    # 提取文件名（不含路径）
    fname=$(basename "$file")
    # 提取14位数字时间戳（假设紧跟在最后一个 '_' 之后，且后面跟 '_w.txt'）
    ts=$(echo "$fname" | sed -n 's/.*_\([0-9]\{14\}\)_w\.txt$/\1/p')
    if [ -z "$ts" ]; then
        continue  # 不符合格式，跳过
    fi
    # 提取基础前缀：去掉末尾的 "_时间戳_w.txt"
    prefix=$(echo "$fname" | sed "s/_${ts}_w\.txt$//")
    # 组合分组键：目录路径 + 前缀（确保不同目录的同名前缀不会合并）
    key="$(dirname "$file")/$prefix"
    
    # 记录每个分组的最新文件信息（使用临时文件存储）
    echo "$key|$ts|$file"
done | sort -t'|' -k1,1 -k2,2nr | awk -F'|' '
    {
        if (prev_key != $1) {
            # 新分组的第一行（即时间戳最大的文件）保留
            prev_key = $1
            keep_file = $3
            print "KEEP|" keep_file
        } else {
            # 同分组的后续文件需要删除
            print "DEL|" $3
        }
    }
' | while IFS='|' read -r action file; do
    if [ "$action" != "KEEP" ]; then
        # echo "保留文件: $file"
    # else
        echo "删除文件: $file"
        # 实际删除时去掉下面一行的注释
        rm "$file"
    fi
done

