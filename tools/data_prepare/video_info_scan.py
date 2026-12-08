"""Scan videos in a folder and export resolution / fps / duration to CSV.

Canonical replacement for `video_stat_recursive.py` + `video_check.py`.
Both originals share an identical `get_video_info`; the recursive version adds
os.walk traversal + total-duration summary, the non-recursive one writes only
the bare filename as the first column. This tool unifies them:

  - `video_stat_recursive.py` default -> --recursive --path-mode relpath --summary
  - `video_check.py`           default -> --no-recursive --path-mode name

Examples
--------
python video_info_scan.py --input DIR --output video_info.csv
python video_info_scan.py --input DIR --no-recursive --path-mode name
python video_info_scan.py --input DIR --summary
"""
import argparse
import csv
import cv2
import os

VIDEO_EXTS = [".mp4", ".avi", ".mov", ".mkv", ".flv"]


def get_video_info(video_path):
    """Return (width, height, fps, duration) for a single video, or None."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return None

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration = frame_count / fps if fps > 0 else 0

    cap.release()
    return width, height, fps, duration


def scan_videos_in_folder(folder_path, csv_path, recursive, path_mode):
    """Scan videos and write a CSV with columns [path, resolution, fps, duration]."""
    results = []
    if recursive:
        entries = []
        for root, _, files in os.walk(folder_path):
            for filename in files:
                entries.append((root, filename))
    else:
        entries = [(folder_path, f) for f in os.listdir(folder_path) if os.path.isfile(os.path.join(folder_path, f))]

    for root, filename in entries:
        if not any(filename.lower().endswith(ext) for ext in VIDEO_EXTS):
            continue
        video_path = os.path.join(root, filename)
        info = get_video_info(video_path)
        if info:
            width, height, fps, duration = info
            key = os.path.relpath(video_path, folder_path) if path_mode == "relpath" else filename
            results.append([key, f"{width}x{height}", f"{fps:.2f}", f"{duration:.2f}"])
        else:
            print(f"无法读取视频: {filename}")

    if results:
        header = "文件名" if path_mode == "name" else "文件路径"
        with open(csv_path, mode="w", newline="", encoding="utf-8-sig") as f:
            writer = csv.writer(f)
            writer.writerow([header, "分辨率", "帧率(FPS)", "时长(秒)"])
            writer.writerows(results)
        print(f"已导出 CSV 文件: {csv_path}")
    else:
        print("未发现可读取的视频文件。")


def get_total_duration_from_csv(csv_path):
    """Print and return total duration statistics read from the '时长(秒)' column."""
    total_seconds = 0.0
    row_count = 0

    with open(csv_path, mode="r", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for row in reader:
            total_seconds += float(row["时长(秒)"])
            row_count += 1

    total_minutes = total_seconds / 60
    total_hours = total_minutes / 60

    print("\n===== 视频时长统计 =====")
    print(f"视频总数量：{row_count}")
    print(f"总时长（秒）：{total_seconds:.2f} s")
    print(f"总时长（分钟）：{total_minutes:.2f} min")
    print(f"总时长（小时）：{total_hours:.2f} h")
    print("=======================\n")

    return row_count, total_seconds, total_minutes, total_hours


def parse_args():
    p = argparse.ArgumentParser(description="Scan videos and export resolution/fps/duration to CSV.")
    p.add_argument("--input", required=True, help="Video folder (root)")
    p.add_argument("--output", default="video_info.csv", help="Output CSV path")
    p.add_argument("--recursive", action="store_true", default=True, help="Recurse into subdirs (default on)")
    p.add_argument("--no-recursive", dest="recursive", action="store_false", help="Scan only the top folder")
    p.add_argument(
        "--path-mode",
        choices=["relpath", "name"],
        default="relpath",
        help="First CSV column: relpath (relative path) or name (bare filename)",
    )
    p.add_argument("--summary", action="store_true", help="Also print total-duration statistics after scanning")
    return p.parse_args()


def main():
    args = parse_args()
    scan_videos_in_folder(args.input, args.output, args.recursive, args.path_mode)
    if args.summary:
        get_total_duration_from_csv(args.output)


if __name__ == "__main__":
    main()
