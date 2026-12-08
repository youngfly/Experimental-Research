#!/bin/bash
if [ -z "$1" ]; then
    dir_path=./
else
    dir_path="$1"
fi
result_file="info.txt"

>$result_file

echo "filePath info start"
echo "-----------filePath-----------" >> $result_file
if command -v find >/dev/null 2>&1; then
	find $dir_path >> $result_file
elif command -v ls >/dev/null 2>&1; then
        ls $dir_path -R | grep : >> $result_file
else
        echo 'ls command does not execute' >> $result_file
fi
echo "filePath  info end"