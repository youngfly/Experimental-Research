"""Batch transcode videos with ffmpeg.

Canonical replacement for `video_extend.py` (libx264, single dir),
`video_transcode_mjpeg.py` (mjpeg -> .avi, single dir) and
`video_extend_ggg.py` (mjpeg -> .avi, recursive, random-8-digit id).

Examples
--------
# reproduce video_extend.py
python video_transcode.py --input SRC --output DST --codec libx264 --bitrate 14000k
# reproduce video_transcode_mjpeg.py
python video_transcode.py --input SRC --output DST --codec mjpeg --qv 1 --naming ext-avi
# reproduce video_extend_ggg.py (recursive, random id) + keep a name mapping
python video_transcode.py --input SRC --output DST --recursive --codec mjpeg --qv 1 --naming random-id --name-map name_map.csv
"""
import argparse
import os
import random
import shutil
import string
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from tqdm import tqdm

VIDEO_EXTS = (".mp4", ".mov", ".avi", ".mkv", ".webm")


def collect_videos(input_folder, recursive):
    if recursive:
        return [str(p) for p in Path(input_folder).rglob("*") if p.suffix.lower() in VIDEO_EXTS]
    return [
        os.path.join(input_folder, f)
        for f in os.listdir(input_folder)
        if os.path.isfile(os.path.join(input_folder, f)) and f.lower().endswith(VIDEO_EXTS)
    ]


def build_cmd(input_path, output_path, codec, bitrate, qv):
    cmd = ["ffmpeg", "-i", input_path]
    if codec == "libx264":
        cmd += ["-c:v", "libx264", "-b:v", bitrate, "-c:a", "copy", "-y", output_path]
    else:  # mjpeg
        cmd += ["-c:v", "mjpeg", "-q:v", str(qv), "-c:a", "copy", "-y", output_path]
    return cmd


def process_video(input_path, output_folder, codec, bitrate, qv, naming, name_map, log_file, failure_count, lock):
    base = os.path.splitext(os.path.basename(input_path))[0]
    if naming == "keep":
        out_name = os.path.basename(input_path)
    elif naming == "ext-avi":
        out_name = base + ".avi"
    else:  # random-id
        out_name = "".join(random.choices(string.digits, k=8)) + ".avi"

    output_path = os.path.join(output_folder, out_name)
    if os.path.exists(output_path):
        return f"Skipped (already exists): {out_name}"

    cmd = build_cmd(input_path, output_path, codec, bitrate, qv)
    import subprocess

    try:
        subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
        if naming == "random-id":
            name_map[out_name] = input_path
        return f"Done: {os.path.basename(input_path)} -> {out_name}"
    except subprocess.CalledProcessError:
        if os.path.exists(output_path):
            os.remove(output_path)
        try:
            shutil.copy2(input_path, output_path)
            with open(log_file, "a") as log:
                log.write(f"[Fallback Copy] {input_path}\n")
            if naming == "random-id":
                name_map[out_name] = input_path
            with lock:
                failure_count += 1
            return f"FFmpeg failed, original copied: {os.path.basename(input_path)}"
        except Exception as e:  # noqa: BLE001
            with open(log_file, "a") as log:
                log.write(f"[!! COPY FAILED !!] {input_path} -- {e}\n")
            with lock:
                failure_count += 1
            return f"Copy failed: {os.path.basename(input_path)} ({e})"


def parse_args():
    p = argparse.ArgumentParser(description="Batch transcode videos with ffmpeg.")
    p.add_argument("--input", required=True, help="Input video folder")
    p.add_argument("--output", required=True, help="Output folder")
    p.add_argument("--recursive", action="store_true", help="Recurse into subdirs (rglob)")
    p.add_argument("--codec", choices=["libx264", "mjpeg"], default="libx264")
    p.add_argument("--bitrate", default="14000k", help="Video bitrate (libx264)")
    p.add_argument("--qv", type=int, default=1, help="MJPEG quality 0-31 (lower=better)")
    p.add_argument("--naming", choices=["keep", "ext-avi", "random-id"], default="keep")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--log", default="failed_videos.log", help="Log file for failed/fallback copies")
    p.add_argument("--name-map", default=None, help="When --naming random-id, write original->new id map CSV here")
    return p.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.output, exist_ok=True)

    video_files = collect_videos(args.input, args.recursive)
    with open(args.log, "w", encoding="utf-8") as log:
        log.write("=== Failed Video Conversion Log ===\n\n")

    name_map = {}
    failure_count = 0
    lock = threading.Lock()

    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {
            executor.submit(
                process_video, vp, args.output, args.codec, args.bitrate, args.qv,
                args.naming, name_map, args.log, failure_count, lock,
            ): vp
            for vp in video_files
        }
        with tqdm(total=len(futures), desc="Processing videos") as pbar:
            for future in as_completed(futures):
                result = future.result()
                pbar.set_description(f"Processing videos (failed: {failure_count})")
                pbar.update(1)
                print(result)

    if args.naming == "random-id" and args.name_map:
        import csv

        with open(args.name_map, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["new_name", "original_path"])
            for new_name, original in name_map.items():
                w.writerow([new_name, original])
        print(f"Name map written to {args.name_map} ({len(name_map)} entries)")


if __name__ == "__main__":
    main()
