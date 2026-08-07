import os
import math
import subprocess

def merge_videos_grid(input_dir, output_file):
    # 收集视频
    video_extensions = [".mp4", ".mov", ".avi", ".mkv", ".webm"]
    video_files = [
        os.path.join(input_dir, f) for f in os.listdir(input_dir)
        if os.path.splitext(f)[1].lower() in video_extensions
    ]
    if not video_files:
        print("❌ No video files found!")
        return

    n = len(video_files)
    cols = math.ceil(math.sqrt(n))
    rows = math.ceil(n / cols)

    # 每个视频 pad 40px 显示字幕
    filter_lines = []
    input_tags = []

    for i, file in enumerate(video_files):
        tag = f"v{i}"
        input_tags.append(tag)
        filename = os.path.basename(file).replace("'", r"\'")
        filter_lines.append(
            f"[{i}:v]pad=iw:ih+40:0:0:color=white,"
            f"drawbox=y=ih-40:color=white@0.5:width=iw:height=40:t=fill,"
            f"drawtext=text='{filename}':x=10:y=h-35:fontsize=24:fontcolor=black[{tag}];"
        )

    # 构建网格：hstack + vstack
    grid_lines = []
    for r in range(rows):
        row_tags = []
        for c in range(cols):
            idx = r*cols + c
            if idx < n:
                row_tags.append(f"[v{idx}]")
            else:
                # 空白占位
                row_tags.append(f"color=c=white:s=832x480:d=1 [blank{r}{c}];[blank{r}{c}]")
        grid_lines.append(f"{''.join(row_tags)}hstack=inputs={cols}[row{r}];")

    # 垂直堆叠
    vstack_inputs = "".join(f"[row{r}]" for r in range(rows))
    grid_lines.append(f"{vstack_inputs}vstack=inputs={rows}[out]")

    filter_complex = "".join(filter_lines) + "".join(grid_lines)

    print(f"🔧 FFmpeg 合并 {n} 个视频为 {rows}x{cols} 网格")

    # 构造 FFmpeg 命令
    cmd = ["ffmpeg"]
    for file in video_files:
        cmd += ["-i", file]

    cmd += [
        "-filter_complex", filter_complex,
        "-map", "[out]",
        "-c:v", "libx264",
        "-crf", "18",
        "-preset", "fast",
        "-y",
        output_file
    ]

    subprocess.run(cmd, check=True)
    print(f"✅ 合并完成，输出文件：{output_file}")


if __name__ == "__main__":
    input_folder = "/data/yangyiran/code/research/Self-Forcing-Plus/videos/sport"
    output_file = "merged_grid.mp4"
    merge_videos_grid(input_folder, output_file)
