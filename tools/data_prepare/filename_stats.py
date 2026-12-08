"""Filename prefix statistics and recursive listing.

Canonical replacement for `static.py` (count a single prefix),
`static2.py` (prefix-length distribution), `static3.py` (distribution after
deduping `_en_` timestamped versions), `static4.py` (export names matching a
prefix list) and `get_name.py` (recursive full listing).

Examples
--------
python filename_stats.py --dir DIR --mode count-prefix --prefix RMRW-
python filename_stats.py --dir DIR --mode dist --prefix-len 4
python filename_stats.py --dir DIR --mode dist --prefix-len 4 --dedup-by-en
python filename_stats.py --dir DIR --mode export --prefix-list KHRW,GMRW,RMRW --output sjt.txt
python filename_stats.py --dir DIR --mode list-all --output file_list.txt
"""
import argparse
import os
from collections import Counter

from tqdm import tqdm


def scan_files(folder):
    with os.scandir(folder) as it:
        return [e.name for e in it if e.is_file()]


def mode_count_prefix(folder, prefix):
    count = sum(1 for name in scan_files(folder) if name.startswith(prefix))
    print(f"文件夹: {folder}")
    print(f"前缀 '{prefix}': {count} 个文件")


def mode_dist(folder, prefix_len, dedup_by_en):
    if dedup_by_en:
        latest = {}
        for name in scan_files(folder):
            if "_en_" in name:
                parts = name.split("_en_")
                base = parts[0]
                ts = parts[1].split("_")[0]
                if base not in latest or ts > latest[base][1]:
                    latest[base] = (name, ts)
        files = [v[0] for v in latest.values()]
    else:
        files = scan_files(folder)

    stats = Counter(name[:prefix_len] for name in files)
    print("\n" + "=" * 40)
    print(f"{'前缀类型':<15} | {'文件数量':<10}")
    print("-" * 40)
    for p, c in stats.most_common():
        print(f"{p:<15} | {c:<10}")
    print("=" * 40)
    print(f"不同前缀种类: {len(stats)}" + (f"，去重后唯一文件: {len(files)}" if dedup_by_en else ""))


def mode_export(folder, prefix_list, output):
    count = 0
    with open(output, "w", encoding="utf-8") as f:
        for name in scan_files(folder):
            if any(name.startswith(p) for p in prefix_list):
                f.write(name + "\n")
                count += 1
    print(f"导出 {count} 个文件名到 {output}")


def mode_list_all(folder, output):
    with open(output, "w", encoding="utf-8") as f:
        for root, _, files in os.walk(folder):
            level = root.replace(folder, "").count(os.sep)
            sub = " " * 4 * (level + 1)
            for fn in files:
                if fn == os.path.basename(output):
                    continue
                f.write(f"{sub}{fn}\n")
    print(f"已导出文件列表到 {output}")


def parse_args():
    p = argparse.ArgumentParser(description="Filename prefix statistics / listing.")
    p.add_argument("--dir", required=True, help="Target folder")
    p.add_argument("--mode", choices=["count-prefix", "dist", "export", "list-all"], required=True)
    p.add_argument("--prefix", default="", help="count-prefix mode: single prefix to count")
    p.add_argument("--prefix-len", type=int, default=4, help="dist mode: take first N chars as prefix")
    p.add_argument("--dedup-by-en", action="store_true", help="dist mode: keep only latest _en_ version")
    p.add_argument("--prefix-list", default="", help="export mode: comma-separated prefixes")
    p.add_argument("--output", default=None, help="export/list-all output txt (default sjt.txt / file_list.txt)")
    return p.parse_args()


def main():
    args = parse_args()
    if args.mode == "count-prefix":
        mode_count_prefix(args.dir, args.prefix)
    elif args.mode == "dist":
        mode_dist(args.dir, args.prefix_len, args.dedup_by_en)
    elif args.mode == "export":
        out = args.output or "sjt.txt"
        plist = [s.strip() for s in args.prefix_list.split(",") if s.strip()]
        mode_export(args.dir, plist, out)
    elif args.mode == "list-all":
        out = args.output or "file_list.txt"
        mode_list_all(args.dir, out)


if __name__ == "__main__":
    main()
