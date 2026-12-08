import csv

input_csv = 'video_info.csv'
output_txt = 'short_videos.txt'

total_duration = 0.0  # 秒为单位

with open(input_csv, newline='', encoding='utf-8') as csvfile:
    reader = csv.DictReader(csvfile)
    
    with open(output_txt, 'w', encoding='utf-8') as txtfile:
        for row in reader:
            try:
                num_frames = int(row['num_frames'])
                fps = float(row['fps'])
                duration = round(num_frames / fps, 2)
                total_duration += duration  # 累加总时间

                if duration < 4.0:
                    txtfile.write(f"{row['video_id']} {duration:.2f}s\n")
            
            except (ValueError, ZeroDivisionError) as e:
                print(f"跳过无效行: {row} 错误: {e}")

# 输出总时间（单位：分钟，保留两位小数）
total_minutes = round(total_duration / 60, 2)
print(f"所有视频总时长为：{total_minutes} 分钟")
