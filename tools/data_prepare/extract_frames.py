"""Extract frames from videos.

Canonical replacement for `get_image_e_video.py` (interval sampling) and
`get_image_f_video.py` (first frame only).

  - `get_image_e_video.py` -> default (--interval 10)
  - `get_image_f_video.py` -> --first-only

Examples
--------
python extract_frames.py --input DIR --output DIR --interval 10
python extract_frames.py --input DIR --output DIR --first-only
"""
import argparse
import os

import cv2

VIDEO_EXTS = (".mp4", ".avi", ".mov", ".mkv", ".flv", ".wmv")


def extract_frames(video_folder, output_folder, interval=10, first_only=False):
    os.makedirs(output_folder, exist_ok=True)

    for filename in os.listdir(video_folder):
        if not filename.lower().endswith(VIDEO_EXTS):
            continue
        video_path = os.path.join(video_folder, filename)
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            print(f"Failed to open {filename}")
            continue

        base = os.path.splitext(filename)[0]

        if first_only:
            success, frame = cap.read()
            if success:
                image_path = os.path.join(output_folder, f"{base}.jpg")
                cv2.imwrite(image_path, frame)
                print(f"Saved first frame of {filename} to {image_path}")
            else:
                print(f"Failed to read {filename}")
            cap.release()
            continue

        frame_idx = 0
        saved_idx = 0
        while True:
            success, frame = cap.read()
            if not success:
                break
            if frame_idx % interval == 0:
                image_path = os.path.join(output_folder, f"{base}_frame{frame_idx}.jpg")
                cv2.imwrite(image_path, frame)
                saved_idx += 1
                print(f"Saved frame {frame_idx} of {filename} to {image_path}")
            frame_idx += 1
        cap.release()

    print("All videos processed. Exiting...")


def parse_args():
    p = argparse.ArgumentParser(description="Extract frames from videos.")
    p.add_argument("--input", required=True, help="Video folder")
    p.add_argument("--output", required=True, help="Output frame folder")
    p.add_argument("--interval", type=int, default=10, help="Save one frame every N frames (ignored with --first-only)")
    p.add_argument("--first-only", action="store_true", help="Save only the first frame of each video")
    return p.parse_args()


def main():
    args = parse_args()
    extract_frames(args.input, args.output, args.interval, args.first_only)


if __name__ == "__main__":
    main()
