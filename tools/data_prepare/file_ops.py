"""Unified file move / copy tool.

Single entry point that replaces the three former file-movement scripts:
  - `move_files.py`      -> --selection filter   (by ext / name suffix, move or copy)
  - `copy_by_list.py`    -> --selection manifest (CSV `path` column / TXT name list)
  - `move_weights.py`    -> --selection tree     (move/copy whole tree, keep structure)

Common
------
--op {move,copy}      move (default) or copy files.
--src / --dst         source and destination root directories.

Selection strategies
--------------------
1) filter    : select by --match (ext:.mp4 / ext:.txt / suffix:_en.txt / ext:video /
               custom). Add --recursive to walk subdirs. Add --preserve to keep the
               relative directory structure (default flattens into --dst).
2) manifest  : copy/move files enumerated in a CSV (--csv-column) or TXT name list.
               --source resolves relative names; --auto-ext appends an extension to
               names lacking one (txt mode). Always flattens into --dst.
3) tree      : move/copy the *entire* source tree, preserving relative structure.
               --conflict-guard (default on) aborts on any name collision;
               --no-conflict-guard ignores collisions. When --op move, empty source
               dirs are removed afterwards (--keep-empty-dirs to disable).

Examples
--------
# reproduce move_all_file.py (move *_en.txt, single dir, flatten)
python file_ops.py --op move --selection filter --src SRC --dst DST --match suffix:_en.txt

# reproduce move.py (move .mp4 + .txt, recursive, flatten)
python file_ops.py --op move --selection filter --src SRC --dst DST --match ext:.mp4 --recursive
python file_ops.py --op move --selection filter --src SRC --dst DST --match ext:.txt --recursive

# copy instead of move
python file_ops.py --op copy --selection filter --src SRC --dst DST --match ext:video

# reproduce movebycsv.py (CSV `path` column, dedup, by basename)
python file_ops.py --op copy --selection manifest --list file_list.csv --list-type csv --csv-column path --dst DST

# reproduce file_copy.py (TXT filename list, optional auto .txt)
python file_ops.py --op copy --selection manifest --list video_list.txt --list-type txt --source SRC --dst DST --auto-ext .txt

# reproduce move_weights.py (move whole tree, guard on, clean empty dirs)
python file_ops.py --op move --selection tree --src /data/yangyiran/model --dst /data/yangyiran/models_weights
"""
import argparse
import os
import shutil
import sys

VIDEO_EXTENSIONS = [".mp4", ".avi", ".mkv", ".mov", ".flv", ".wmv", ".webm", ".mpeg"]


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def iter_files(src, recursive):
    """Yield (dir, filename) pairs for files under src."""
    if recursive:
        for root, _, files in os.walk(src):
            for f in files:
                yield root, f
    else:
        for f in os.listdir(src):
            if os.path.isfile(os.path.join(src, f)):
                yield src, f


def match_filter(filename, match, custom_ext):
    """Return True if filename satisfies the --match selector."""
    low = filename.lower()
    if match == "ext:.mp4":
        return low.endswith(".mp4")
    if match == "ext:.txt":
        return low.endswith(".txt")
    if match == "suffix:_en.txt":
        return filename.endswith("_en.txt")
    if match == "ext:video":
        return any(low.endswith(e) for e in VIDEO_EXTENSIONS)
    if match == "custom":
        return low.endswith(custom_ext)
    return False


def op_func(op):
    return shutil.copy2 if op == "copy" else shutil.move


# --------------------------------------------------------------------------- #
# selection 1: filter
# --------------------------------------------------------------------------- #
def run_filter(src, dst, op, match, custom_ext, recursive, preserve):
    os.makedirs(dst, exist_ok=True)
    do = op_func(op)
    count = 0
    for root, f in iter_files(src, recursive):
        if not match_filter(f, match, custom_ext):
            continue
        src_path = os.path.join(root, f)
        if preserve and recursive:
            rel = os.path.relpath(root, src)
            dst_path = os.path.join(dst, rel, f)
        else:
            dst_path = os.path.join(dst, f)
        os.makedirs(os.path.dirname(dst_path), exist_ok=True)
        try:
            do(src_path, dst_path)
            count += 1
        except Exception as e:  # noqa: BLE001
            print(f"Error {op} {src_path}: {e}")
    print(f"Done(filter): {op} {count} file(s) from '{src}' to '{dst}' "
          f"(match={match}, recursive={recursive}, preserve={preserve})")


# --------------------------------------------------------------------------- #
# selection 2: manifest
# --------------------------------------------------------------------------- #
def run_manifest(list_path, list_type, csv_column, source, dst, auto_ext, op):
    # pandas / tqdm are only needed here (manifest mode); import lazily so that
    # the filter / tree strategies work without these heavy deps installed.
    # tqdm is optional: fall back to a plain iterator when unavailable.
    try:
        from tqdm import tqdm
    except ImportError:
        def tqdm(it, **_):
            return it

    os.makedirs(dst, exist_ok=True)
    do = op_func(op)

    if list_type == "csv":
        import pandas as pd

        df = pd.read_csv(list_path)
        items = df[csv_column].dropna().unique().tolist()

        def resolve(p):
            return os.path.join(source, os.path.basename(p)) if source else p
    else:  # txt
        with open(list_path, "r", encoding="utf-8") as f:
            items = [line.strip() for line in f if line.strip()]

        def resolve(name):
            if auto_ext and not name.lower().endswith(auto_ext):
                name += auto_ext
            return os.path.join(source, name) if source else name

    success = fail = 0
    for item in tqdm(items, desc=f"{op} by list"):
        src = resolve(item)
        if os.path.exists(src):
            try:
                do(src, os.path.join(dst, os.path.basename(src)))
                success += 1
            except Exception as e:  # noqa: BLE001
                print(f"失败 {src}: {e}")
                fail += 1
        else:
            print(f"缺失 {src}")
            fail += 1
    print(f"完成：成功 {success}，失败/缺失 {fail}，位置 {os.path.abspath(dst)}")


# --------------------------------------------------------------------------- #
# selection 3: tree
# --------------------------------------------------------------------------- #
def run_tree(src, dst, op, conflict_guard, clean_empty):
    if not os.path.exists(src):
        raise FileNotFoundError(f"源目录不存在: {src}")

    os.makedirs(dst, exist_ok=True)
    do = op_func(op)

    # conflict check (first pass)
    conflicts = []
    for root, _, files in os.walk(src):
        rel = os.path.relpath(root, src)
        for f in files:
            dst_path = os.path.join(dst, rel, f)
            if os.path.exists(dst_path):
                conflicts.append((os.path.join(root, f), dst_path))

    if conflicts and conflict_guard:
        print(f"发现 {len(conflicts)} 个同名冲突，停止操作！示例：")
        for s, d in conflicts[:10]:
            print("  源:", s)
            print("  目标:", d)
        sys.exit(1)

    # move / copy (second pass)
    count = 0
    for root, _, files in os.walk(src):
        rel = os.path.relpath(root, src)
        target_root = os.path.join(dst, rel)
        os.makedirs(target_root, exist_ok=True)
        for f in files:
            s = os.path.join(root, f)
            d = os.path.join(target_root, f)
            do(s, d)
            count += 1

    # cleanup empty source dirs (move only)
    if clean_empty and op == "move":
        for root, _, _ in os.walk(src, topdown=False):
            if not os.listdir(root):
                os.rmdir(root)
        print("源目录空目录已清理")

    print(f"完成(tree)：{op} {count} file(s) 从 '{src}' 到 '{dst}'")


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def parse_args():
    p = argparse.ArgumentParser(description="Unified file move / copy tool.")
    p.add_argument("--op", choices=["move", "copy"], default="move", help="move or copy")
    p.add_argument("--src", help="Source root directory")
    p.add_argument("--dst", required=True, help="Destination root directory")

    p.add_argument("--selection", required=True,
                   choices=["filter", "manifest", "tree"],
                   help="Selection strategy: filter / manifest / tree")

    # filter options
    p.add_argument("--match",
                   choices=["ext:.mp4", "ext:.txt", "suffix:_en.txt", "ext:video", "custom"],
                   default="suffix:_en.txt", help="(filter) file selector")
    p.add_argument("--ext", default=".txt", help="(filter, custom) extension to match")
    p.add_argument("--recursive", action="store_true", help="(filter) walk subdirs")
    p.add_argument("--preserve", action="store_true",
                   help="(filter) keep relative dir structure instead of flattening")

    # manifest options
    p.add_argument("--list", help="(manifest) manifest file (CSV or TXT)")
    p.add_argument("--list-type", choices=["csv", "txt"], default="csv")
    p.add_argument("--csv-column", default="path", help="(manifest, csv) column holding paths")
    p.add_argument("--source", default=None, help="(manifest, txt) base folder to resolve names")
    p.add_argument("--auto-ext", default=None, help="(manifest, txt) append ext to names lacking one")

    # tree options
    p.add_argument("--no-conflict-guard", dest="conflict_guard", action="store_false",
                   help="(tree) ignore name collisions instead of aborting")
    p.add_argument("--keep-empty-dirs", dest="clean_empty", action="store_false",
                   help="(tree, move) do not remove empty source dirs afterwards")
    p.set_defaults(conflict_guard=True, clean_empty=True)
    return p.parse_args()


def main():
    args = parse_args()

    if args.selection == "filter":
        if not args.src:
            raise SystemExit("--src is required for --selection filter")
        run_filter(args.src, args.dst, args.op, args.match, args.ext,
                   args.recursive, args.preserve)

    elif args.selection == "manifest":
        if not args.list:
            raise SystemExit("--list is required for --selection manifest")
        if args.list_type == "txt" and not args.source:
            raise SystemExit("--source is required for txt manifest mode")
        run_manifest(args.list, args.list_type, args.csv_column,
                     args.source, args.dst, args.auto_ext, args.op)

    elif args.selection == "tree":
        if not args.src:
            raise SystemExit("--src is required for --selection tree")
        run_tree(args.src, args.dst, args.op, args.conflict_guard, args.clean_empty)


if __name__ == "__main__":
    main()
