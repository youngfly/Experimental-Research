"""Randomly sample videos (optionally paired with their _en.txt) into a folder.

Canonical replacement for `video_sample.py` (sample all subfolders, video only)
and `sample_video_text.py` (sample `video*` subfolders, also copy paired
`<base>_en.txt` from `text*` subfolders).

Examples
--------
# reproduce sample_video_text.py
python sample_data.py --root ROOT --dst DST --num 500 --video-prefix video --pair-text
# reproduce video_sample.py
python sample_data.py --root ROOT --dst DST --num 50 --all-folders
"""
import argparse
import os
import random
import shutil


def get_all_videos(root_dir, video_prefix, all_folders, video_exts):
    videos = []
    for folder in os.listdir(root_dir):
        folder_path = os.path.join(root_dir, folder)
        if not os.path.isdir(folder_path):
            continue
        if not all_folders and not folder.startswith(video_prefix):
            continue
        for dirpath, _, filenames in os.walk(folder_path):
            for f in filenames:
                if os.path.splitext(f)[1].lower() in video_exts:
                    videos.append(os.path.join(dirpath, f))
    return videos


def find_text_file(root_dir, video_name, text_prefix):
    base_name, _ = os.path.splitext(video_name)
    txt_name = f"{base_name}_en.txt"
    for folder in os.listdir(root_dir):
        folder_path = os.path.join(root_dir, folder)
        if os.path.isdir(folder_path) and folder.startswith(text_prefix):
            txt_path = os.path.join(folder_path, txt_name)
            if os.path.exists(txt_path):
                return txt_path
    return None


def parse_args():
    p = argparse.ArgumentParser(description="Randomly sample videos (and optional paired text).")
    p.add_argument("--root", required=True, help="Root directory containing video*/text* subfolders")
    p.add_argument("--dst", required=True, help="Destination folder")
    p.add_argument("--num", type=int, required=True, help="Number of videos to sample")
    p.add_argument("--seed", type=int, default=1042)
    p.add_argument("--video-prefix", default="video", help="Subfolder prefix for videos (ignored with --all-folders)")
    p.add_argument("--text-prefix", default="text", help="Subfolder prefix for paired _en.txt")
    p.add_argument("--all-folders", action="store_true", help="Scan every subfolder for videos (video_sample.py behavior)")
    p.add_argument("--pair-text", action="store_true", help="Also copy the matched <base>_en.txt (sample_video_text.py behavior)")
    p.add_argument("--video-exts", default=".mp4,.avi", help="Comma-separated video extensions")
    return p.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.dst, exist_ok=True)

    video_exts = tuple(e.strip().lower() for e in args.video_exts.split(",") if e.strip())
    videos = get_all_videos(args.root, args.video_prefix, args.all_folders, video_exts)
    if not videos:
        print("未找到视频文件")
        return
    print(f"共找到 {len(videos)} 个视频")

    random.seed(args.seed)
    selected = random.sample(videos, min(args.num, len(videos)))
    print(f"随机挑选 {len(selected)} 条视频：")

    for video_path in selected:
        video_name = os.path.basename(video_path)
        txt_path = find_text_file(args.root, video_name, args.text_prefix) if args.pair_text else None
        shutil.copy(video_path, args.dst)
        if txt_path:
            shutil.copy(txt_path, args.dst)
        print(f"- {video_name}" + (f" + {os.path.basename(txt_path)}" if txt_path else " (无文本)"))

    print(f"\n已复制 {len(selected)} 条到 {args.dst}")


if __name__ == "__main__":
    main()
