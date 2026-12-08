# 工具箱（tools）

一个汇集多类独立 Python 工具的工作区，按用途分为四块：

- **`data_prepare/`** —— 视频生成模型**训练数据预处理**工具集（本工作区最大、最核心的项目）。含一套 `tools/` 共享库（建 meta → 切镜 → 打标 → 打分过滤 → 补帧）和 21 个顶层脚本，顶层脚本已做过多轮合并重构。
- **`cv/`** —— CV 数据集工具箱：格式转换、可视化、统计分析（`cv/convert.py`、`cv/visualize.py`、`cv/stats.py`）。
- **`text2video/`** —— 基于 `diffusers` / `modelscope` 的文生视频 / 图生视频推理脚本（Wan2.1/2.2、Wan-VACE、HunyuanVideo、LTX、CogVideoX、SkyReelsV2 等）。
- **`program/`** —— GPU 占用与训练辅助脚本（显存/算力压测、进程启停）。

> 各子项目相互独立。`data_prepare/` 内部通过 `python -m tools.<subpackage>.<module>` 调用共享库；`cv/` 提供 `__init__.py` 支持 `from cv import ...`。

---

## 一、目录结构

```
tools/
├── README.md                 ← 本文档
├── data_prepare/             # 视频训练数据预处理（核心项目）
│   ├── README 见下方第二节
│   ├── *.py                  # 21 个顶层脚本（见 §2.2）
│   ├── a_dp.sh               # 主数据流水线（建 meta→补信息→切镜→切片）
│   ├── a_tag_label.sh        # 打标流水线（LLaVA caption + 清洗）
│   ├── a_video_information.sh# 最小版信息采集（建 meta + 补信息）
│   ├── flow.sh               # 光流打分流水线
│   ├── vbench.sh             # VBench 评测启动器
│   ├── file.sh / text_process.sh  # 纯 shell 辅助（快照 / txt 去重）
│   └── tools/                # 共享库（datasets/caption/frame_interpolation/scene_cut/scoring）
├── cv/                       # CV 数据集工具箱
│   ├── __init__.py
│   ├── convert.py            # 数据格式转换（拆分 / 检测 JSON→YOLO / XML→COCO·txt）
│   ├── visualize.py          # 可视化（检测框 + 分割掩膜）
│   └── stats.py              # 数据统计（实例数、面积/长宽比分布、按类别筛图）
├── program/                  # GPU 工具
│   ├── burn.py               # GPU 显存/算力压测
│   ├── run.sh                # 后台启动多个 burn.py 占用 GPU
│   └── kill.sh               # 终止所有 burn 进程
└── text2video/               # 文生视频 / 图生视频推理
    ├── wan2.1.py / wan2.2.py / wanvace.py / hunyuan.py / ltx.py / cog.py / skyreal_v2_df.py
    ├── diffuser_test.py      # 多模型冒烟测试
    ├── flux_control_net.py   # FLUX.1-dev + ControlNet 图像生成示例
    └── *_infer.sh            # 各模型推理启动包装脚本
```

---

## 二、`data_prepare/` 视频训练数据预处理

### 2.1 项目定位与五条主线

一套面向**视频生成模型训练**的数据预处理工具集，按功能可归纳为五条主线：

| 主线 | 涉及脚本 | 说明 |
|---|---|---|
| ① 采集与巡检 | `video_info_scan.py`、`md5_checker.py`、`compare.py`、`filename_stats.py`、`time.py`、`file.sh` | 扫描视频信息、查重、对账、前缀统计、短视频筛选 |
| ② 清洗与整理 | `file_ops.py`、`sample_data.py`、`txt_sample.py`、`merge_zip.py`、`data_check.py`、`text_process.sh` | 文件移动/复制、抽样、分卷解压、语言质检、txt 去重 |
| ③ 转码与抽帧 | `video_transcode.py`、`extract_frames.py` | ffmpeg 批量转码、按间隔/首帧抽帧 |
| ④ 核心流水线（`tools/`） | `a_dp.sh` / `a_tag_label.sh` / `flow.sh` | 建 meta → 切镜（`scene_cut`）→ 打标（`caption`）→ 打分过滤（`scoring`）→ 补帧（`frame_interpolation`） |
| ⑤ 评测与发布 | `evaluate.py` + `step.py` + `vbench.sh`；`analysis_ds.py` / `analysis_keyword.py` / `analysis_context.py` / `analysis_result.py`；`upload.py` | VBench 评测、LLM 语义分析统计、ModelScope 上传 |

### 2.2 顶层脚本总览（21 个）

| 文件 | 功能 | 输入 | 输出 | 依赖 | 是否规范文件 |
|---|---|---|---|---|---|
| `video_info_scan.py` | 扫描视频导出分辨率/帧率/时长 CSV，可选打印总时长 | `--input` 视频根目录 | `--output` CSV | cv2,csv | ✅ 合并自 `video_stat_recursive.py`+`video_check.py` |
| `extract_frames.py` | 按间隔抽帧或仅抽首帧 | `--input` 视频目录 | `--output` 目录 | cv2 | ✅ 合并自 `get_image_e_video.py`+`get_image_f_video.py` |
| `video_transcode.py` | ffmpeg 批量转码（线程池并发，失败降级复制） | `--input` 视频目录 | `--output` + `--log` | ffmpeg,tqdm | ✅ 合并自 `video_extend.py`+`video_transcode_mjpeg.py`+`video_extend_ggg.py` |
| `sample_data.py` | 从 `video*` 子目录随机抽样视频，可选复制配对 `_en.txt` | `--root` | `--dst` | os,random | ✅ 合并自 `video_sample.py`+`sample_video_text.py` |
| `filename_stats.py` | 文件名前缀统计与清单导出（4 模式） | `--dir` | 控制台 / `sjt.txt` / `file_list.txt` | os,tqdm | ✅ 合并自 `static*.py`+`get_name.py` |
| `file_ops.py` | 统一文件移动/复制（filter / manifest / tree 三策略） | `--src` 或 `--list` | `--dst` | os,shutil(manifest 懒加载 pandas/tqdm) | ✅ 合并自 `move_files.py`+`copy_by_list.py`+`move_weights.py` |
| `data_check.py` | 语言质检：筛出不含中文/不含英文/中英混杂三类并汇总 | 目录 | `en_check.txt`/`ch_check.txt`/`eng_and_chinese.txt` | os,re | — |
| `md5_checker.py` | 递归计算目录 MD5，查重并落盘清单 | 目录 | 控制台 + `md5_list.txt` | hashlib | — |
| `merge_zip.py` | 识别并合并分卷压缩包（`*.001/.002…`），再解压 | 当前目录分卷 | 整包 + `extracted_files/` | py7zr,zipfile | — |
| `time.py` | 由 `num_frames/fps` 算时长，挑 <4s 短视频并汇总总时长 | `video_info.csv` | `short_videos.txt` | csv | ⚠ 文件名与 stdlib `time` 同名 |
| `txt_sample.py` | 按文件名第 2 个下划线字段（类别）分组随机抽 N 个 `_en.txt` | 目录 | `…_sa` 目录 | os,shutil,random | — |
| `dataset_analysis.py` | 抽取 JSON 类 txt 中 `football==1` 的条目汇总 | 目录 | `football_data.json` | json | — |
| `compare.py` | 对账：找出 TXT 清单但缺失于 CSV 第一列的文件 | TXT + CSV | `missing_files.csv` | pandas | — |
| `evaluate.py` | VBench 视频质量评测入口（分布式） | `--videos_path` | `--output_path` 下结果 JSON | torch,vbench | — |
| `step.py` | 端到端评测编排：合成 prompt → 调 `evaluate.py` → 加权汇总分数 | 视频目录 + `_en.txt` | `video_prompt_map.json`、`evaluation_results/` | os,subprocess | — |
| `paddle_ocr_test.py` | PaddleOCR 逐帧识别视频下 1/3 字幕区 | 单个 mp4 | 控制台 | paddleocr,cv2 | ⚠ 含未定义变量 bug |
| `upload.py` | 上传本地目录到 ModelScope 数据集仓库 `learnai2/video-ai` | 本地目录 | 远端 repo | modelscope | ⚠ token 为占位符，需自行填入 |
| `analysis_ds.py` | 批量调内网 DeepSeek 接口抽 `camera_movement/style/context` 三字段（断点续跑） | `*_en.txt` 目录 | `result.json` | requests | ⚠ 凭据为占位符，需自行填入 |
| `analysis_keyword.py` | 对 GMRW 的 context 做英文分词统计 Top-100 高频词 | `result.json` | `top_100_keywords_GMRW.txt` | nltk | — |
| `analysis_result.py` | 统计 `camera_movement`/`style` 词频并出榜 + 条形图 | `result.json` | `*.txt`/`.png` | matplotlib | — |
| `analysis_context.py` | 用关键词表给 context 打分，取 Top-100 两种格式 | 关键词表 + `result.json` | `top_100_contexts*.txt` | json | — |

> 规范文件（✅）即"合并重构"产物：每个文件 docstring 顶部都记录了它替代了哪些历史脚本、以及用什么参数可精确复现旧行为。

### 2.3 合并后的规范文件（CLI 速查）

**`file_ops.py`** — 统一文件移动/复制
```bash
# filter：按扩展名/后缀筛选（reproduce move_all_file.py / move.py）
python file_ops.py --op move --selection filter --src SRC --dst DST --match suffix:_en.txt
python file_ops.py --op move --selection filter --src SRC --dst DST --match ext:video --recursive
# manifest：按 CSV(path 列)/TXT(文件名) 清单复制（reproduce movebycsv.py / file_copy.py）
python file_ops.py --op copy --selection manifest --list lst.csv --list-type csv --csv-column path --dst DST
python file_ops.py --op copy --selection manifest --list lst.txt --list-type txt --source SRC --dst DST --auto-ext .txt
# tree：整树保持结构移动，同名冲突即停止，move 后清空空目录（reproduce move_weights.py）
python file_ops.py --op move --selection tree --src SRC --dst DST
```
- `--op {move,copy}`（默认 move）；`--selection` 必填
- filter：`--match{ext:.mp4,ext:.txt,suffix:_en.txt,ext:video,custom}`、`--ext`、`--recursive`、`--preserve`（保留相对结构）
- manifest：`--list`、`--list-type{csv,txt}`、`--csv-column`(默认 path)、`--source`、`--auto-ext`
- tree：`--no-conflict-guard`、`--keep-empty-dirs`

**`video_info_scan.py`** — 视频信息扫描
```bash
python video_info_scan.py --input VIDEO_ROOT --output video_info.csv   # 默认递归
python video_info_scan.py --input VIDEO_ROOT --no-recursive --path-mode name --summary
```
- `--input`(必填)、`--output`(默认 `video_info.csv`)、`--recursive`(默认开)/`--no-recursive`、`--path-mode{relpath,name}`、`--summary`；

**`extract_frames.py`** — 抽帧
```bash
python extract_frames.py --input VIDEO_DIR --output FRAME_DIR --interval 10
python extract_frames.py --input VIDEO_DIR --output FRAME_DIR --first-only
```
- `--input`(必填)、`--output`(必填)、`--interval`(默认 10)、`--first-only`

**`video_transcode.py`** — ffmpeg 批量转码
```bash
python video_transcode.py --input SRC --output DST --codec libx264 --workers 4
python video_transcode.py --input SRC --output DST --codec mjpeg --naming random-id --name-map map.csv
```
- `--input`/`--output`(必填)、`--recursive`、`--codec{libx264,mjpeg}`(默认 libx264)、`--bitrate`(默认 14000k)、`--qv`(默认 1)、`--naming{keep,ext-avi,random-id}`(默认 keep)、`--workers`(默认 4)、`--log`(默认 failed_videos.log)、`--name-map`；已存在输出文件会跳过

**`sample_data.py`** — 随机抽样视频（可选配对文本）
```bash
python sample_data.py --root DATA_ROOT --dst SAMPLE_DIR --num 50 --pair-text
python sample_data.py --root DATA_ROOT --dst SAMPLE_DIR --num 50 --all-folders
```
- `--root`/`--dst`/`--num`(必填)、`--seed`(默认 1042)、`--video-prefix`(默认 video)、`--text-prefix`(默认 text)、`--all-folders`、`--pair-text`、`--video-exts`(默认 `.mp4,.avi`)

**`filename_stats.py`** — 文件名前缀统计 / 清单导出
```bash
python filename_stats.py --dir DIR --mode count-prefix --prefix-len 4
python filename_stats.py --dir DIR --mode dist --dedup-by-en
python filename_stats.py --dir DIR --mode list-all --output file_list.txt
```
- `--dir`(必填)、`--mode{count-prefix,dist,export,list-all}`(必填)、`--prefix`、`--prefix-len`(默认 4)、`--dedup-by-en`、`--prefix-list`(逗号分隔)、`--output`

### 2.4 `tools/` 共享库

源自 Open-Sora 数据处理工具链，已本地化改造。全流程统一以 `.csv`/`.parquet.gzip` 承载 meta，核心列：`path`(必需)、`text`、`num_frames`、`width/height/aspect_ratio`、`aes`/`flow`/`match`(打分过滤)、`cmotion`。

| 子库 | 能力 | 关键入口 |
|---|---|---|
| `datasets/` | 格式定义 + 增删改查中枢 | `convert.py`（原始文件夹→meta，支持 video/image/imagenet/ucf101/vidprom 五型）、`datautil.py`（合并/分片/补信息/帧数尺寸过滤/分数过滤/集合运算/字幕清洗的瑞士军刀）、`transform.py`（resize/抽帧/裁 Midjourney 四宫格） |
| `caption/` | 视频/图像自动打标 | `caption_llava.py`（LLaVA-1.6 多卡）、`pllava_dir/caption_pllava.py`（PLLaVA-13B 主力）、`caption_gpt4.py`（GPT-4V）、`caption_llama3.py`/`translation_llama3.py`（标签/翻译）、`camera_motion/detect.py`（运镜 8 类分类） |
| `frame_interpolation/` | 基于 AMT 的补帧 | `python -m tools.frame_interpolation.interpolation`（单文件或 `--folder`；`--niters`/`--fps`/`--ckpt`；适合慢镜头，不适合快速运动） |
| `scene_cut/` | 镜头检测 + 切片 | `convert_id_to_path.py`（补 path 列）→ `scene_detect.py`（PySceneDetect `AdaptiveDetector`）→ `cut.py --save_dir`（按时间码切片） |
| `scoring/` | 质量打分过滤（均 `torchrun --standalone --nproc_per_node 8`） | `aesthetic/inference.py`（CLIP 美学 1–10）、`optical_flow/inference.py`（UniMatch 运动幅度）、`ocr/inference.py`（DBNet++ 文字密度）、`matching/inference.py`（CLIP 图文匹配） |

**两个关键参数（保留历史差异）**
- `tools/scene_cut/scene_detect.py --threshold`（float，默认 `3.0`）：切镜灵敏度，**越小越敏感、片段越碎**。`data_prepare` 沿用 3.0，`data_prepare2` 历史上用 1.0，复现旧行为传 `--threshold 1.0`。
- `tools/scoring/optical_flow/inference.py --ckpt`（str，默认 `/root/yangyiran/code/model/optical_flow/gmflow-scale2-regrefine6-mixdata-train320x576-4e7b215d.pth`）：UniMatch 权重。**该默认值是特定机器绝对路径，换环境必须显式传 `--ckpt`**；官方权重可下到 `./pretrained_models/unimatch/`。

### 2.5 Shell 流水线

| 脚本 | 作用 | 调用关系 |
|---|---|---|
| `a_dp.sh` | **主数据流水线**：建 meta → 补信息并剔除损坏(`--fmin 1`) → 切镜 → 切片 → 为切片重建 meta 并按 `--fmin 121` 过滤 | `python -m tools.datasets.convert` / `datautil --info` / `scene_cut.scene_detect` / `scene_cut.cut` |
| `a_tag_label.sh` | **打标流水线**：LLaVA 双卡生成 caption → 合并 → 清洗（建 meta/切镜段已注释掉，假定切片已完成）；`exit` 后保留 Llama3 标签/翻译/运镜检测等备用配方 | `torchrun -m tools.caption.caption_llava` / `datautil --clean-caption` |
| `a_video_information.sh` | 最小版信息采集（仅 `a_dp.sh` 前两步，不做切镜） | `convert video` + `datautil --info --fmin 1` |
| `flow.sh` | 光流打分流水线（建 meta → `--fmin 121` 过滤 → 双卡 UniMatch） | `datautil --info --fmin 121` + `torchrun -m tools.scoring.optical_flow.inference` |
| `vbench.sh` | VBench 评测启动器（设 HF 镜像、7 号卡评 `dynamic_degree`） | 唯一调顶层 Python：`python evaluate.py --dimension dynamic_degree` |
| `file.sh` | 目录快照（纯 shell，`find`/`ls -R` → `info.txt`），与 `filename_stats.py --mode list-all` 重叠 | 不调 Python |
| `text_process.sh` | txt 去重清洗（删 <200B 空文件 + 按时间戳保留每组最新版）；头部定义的 python 变量未被使用 | 不调本仓库 Python |

### 2.6 凭据与风险

| 脚本 | 风险 | 建议 |
|---|---|---|
| `analysis_ds.py` | 原先第 12–13 行**写死 AppId / AppSecret**、URL 内嵌预计算 Signature；**现已脱敏**：`AppId` / `AppSecret` 为占位符 `xxxx`，内网地址改由环境变量 `DEEPSEEK_HOST` 注入（默认 `127.0.0.1:8080`） | 运行前填入凭据并 `export DEEPSEEK_HOST=<网关地址>` |
| `upload.py` | 原先第 3 行**写死 ModelScope `ms-` 访问令牌**并立即 `api.login()`（具备写权限）；**现已脱敏**：`YOUR_ACCESS_TOKEN` 为占位符 `xxxxxx`，本地目录改由 `UPLOAD_DIR` 注入（默认 `./video`） | 运行前填入 token，或改用 ModelScope CLI 登录态 |
| `paddle_ocr_test.py` | `ocr_detection()` 末尾 `return results_ocr, results_time, results_frame`，但三变量**从未定义**（仅 `print`），运行时必抛 `NameError` | 函数开头初始化三个空列表并在分支内 append |
| `time.py` | 文件名与 stdlib `time` 同名，根目录运行含 `import time` 的脚本时**会遮蔽标准库**导致 `AttributeError` | 重命名为 `video_duration_stat.py` |
| `analysis_result.py` / `data_check.py` / `txt_sample.py` / `dataset_analysis.py` / `compare.py` | **无 `__main__` 保护**，模块顶层直接执行业务逻辑，`import` 即触发读写 | 加 `if __name__ == "__main__":` |
| `video_transcode.py` | `failure_count` 按值传入线程，`+=1` 不回传主线程，tqdm 描述 `failed:` 恒为 0（日志文件正常） | 用 `threading.Lock` 或 `Queue` 计数 |

### 2.7 合并迁移说明

顶层脚本经历过两轮合并重构（详见工作区内的分析文档）：
- `data_prepare_merge_analysis.html` —— 合并可行性分析（P0/P1/P2 方案）
- `data_prepare_p1_plan.html` —— P1 顶层脚本合并执行计划（已完成）

合并要点：① 完全相同的 `tools/` 库以 `data_prepare` 为基准保留；② P0-2 将两个参数分歧文件（`scene_detect.py --threshold`、`optical_flow/inference.py --ckpt`）参数化统一两条流水线；③ P1 把 35 个顶层脚本合并为 21 个（删 19 旧脚本、新建 7 个规范文件）；④ 文件移动三合一为 `file_ops.py`。每个规范文件 docstring 都带 `reproduce` 示例，可精确复现被替代脚本的行为。

---

## 三、`cv/` CV 数据集工具箱

### 3.1 能做什么

| 能力 | 说明 | 入口模块 |
|---|---|---|
| 数据集拆分 | 按 `train.txt`/`test.txt` 列表复制图片或标注到训练/测试目录 | `cv/convert.py` |
| 检测 JSON → YOLO | BDD / 行人检测 JSON 转 YOLO txt | `cv/convert.py` |
| XML → COCO / txt | Pascal VOC、DOTA 的 XML 标注转 COCO JSON 或 txt 行 | `cv/convert.py` |
| 数据集统计 | 实例数、面积/长宽比分布、按类别筛图 | `cv/stats.py` |
| 检测框可视化 | 4 种来源（JSON/VOC XML/LabelMe/txt 结果）画框 | `cv/visualize.py` |
| 分割掩膜可视化/生成 | 多边形→mask、mask 叠加原图、COCO 实例分割可视化 | `cv/visualize.py` |

### 3.2 模块用法（路径已参数化，默认即内置路径）

```python
from cv.convert import (split_by_list, bdd_json_to_yolo, peo_json_to_yolo,
                        voc_xml_to_coco, dota_xml_to_coco, xml_to_txt)
from cv.visualize import (vis_json_objects, vis_labelme, vis_txt_results, vis_voc_xml,
                          seg_json_to_mask, vis_seg_png_overlay, vis_coco_mask)
from cv.stats import (coco_instance_stats, dota_stats, dota_count, voc_stats, voc_class_instance)
```

说明：
- `train.txt`/`test.txt` 每行为**不含扩展名**的文件名；匹配 `name+ext` 后复制。
- `convert()` 保留 `(x1+x2)/2 - 1` / `(y1+y2)/2 - 1` 的中心点写法（中心点再减 1）；`h` 误用 `dw` 归一化的笔误已修复。
- `xml_to_txt` 已修复 `bndbnx`→`bndbox` 笔误，以及 `os.listdir('..')` 无法匹配文件的 bug。
- `vis_txt_results` 依赖特定命名（第 3~6 字符为数字编号）；`vis_coco_mask` 为黑底掩膜。

### 3.3 运行方式

```bash
python cv/convert.py      # 直接运行（沿用脚本内置硬编码路径）
python cv/visualize.py
python cv/stats.py
# 或作为包 import
cd tools && python -c "from cv.stats import voc_stats; voc_stats('path/Annotations')"
```

---

## 四、`text2video/` 视频生成推理

基于 HuggingFace `diffusers`（少量 `modelscope`）的文生视频 / 图生视频推理脚本。公共约定：
- `--prompt` 传入 `.txt` 路径，脚本逐行读取，每行一个独立 prompt；输出 `<输出目录>/<行号>.mp4`。
- 通用 CLI：`--model_path`、`--output_path`、`--generate_type{t2v,i2v,v2v}`、`--image_or_video_path`、`--lora_path/--lora_rank`、`--num_inference_steps`(50)、`--guidance_scale`(6.0)、`--num_videos_per_prompt`(1)、`--seed`(42)、`--dtype`(bfloat16)。

| 脚本 | 模型 | 支持类型 | 关键参数 | 备注 |
|---|---|---|---|---|
| `wan2.1.py` | Wan2.1（1.3B/14B、I2V 480P/720P） | t2v/i2v | 81 帧, gs=5.0, fps=16 | `RESOLUTION_MAP` 按目录名选分辨率 |
| `wan2.2.py` | Wan2.2-T2V | t2v | 704×1280, 121 帧, 50 步, gs=5.0, fps=24 | 仅 T2V |
| `wanvace.py` | Wan2.1-VACE | FLF2V/I2V/L2V/Inpaint-V2V | 81 帧, 30 步, gs=5.0, fps=16 | 依赖 `modelscope`；4 个 `Inference_*` 类 |
| `hunyuan.py` | HunyuanVideo | t2v | 720×1280, 129 帧, 30 步, fps=15 | `enable_tiling()` |
| `ltx.py` | LTX-Video | t2v | 768×512, 161 帧, fps=24 | 支持 LoRA |
| `cog.py` | CogVideoX（2b/5b） | t2v/i2v/v2v | 49 帧, fps=8 | CogVideoXDPMScheduler；支持 LoRA |
| `skyreal_v2_df.py` | SkyReelsV2 | t2v | 544×960, 97 帧, fps=24 | Diffusion Forcing |
| `diffuser_test.py` | SD1.5 / T2V-MS / AudioLDM / SVD / Stable-Audio | t2i/t2v/t2a/i2v | 硬编码路径，import 即全跑 | 冒烟/调试 |
| `flux_control_net.py` | FLUX.1-dev + ControlNet-Union | 图像生成 | 1024×1024, 24 步, gs=3.5 | **图像**，非视频 |

推理包装 `*_infer.sh`：`CUDA_VISIBLE_DEVICES=1` 上调对应 py 并传 `./prompt.txt`。
```bash
cd text2video
CUDA_VISIBLE_DEVICES=0 python wan2.1.py --prompt ./prompt.txt --model_path /path/Wan2.1-T2V-14B-Diffusers --output_path ./out --generate_type t2v
```

---

## 五、`program/` GPU 工具

| 文件 | 作用 |
|---|---|
| `burn.py` | GPU 压测：`40000×40000` 随机矩阵 `features*weights` + sigmoid 循环占用 |
| `run.sh` | 后台启动 `burn.py` 占用 GPU 3~7 |
| `kill.sh` | 终止全部 burn 进程 |

```bash
python program/burn.py 3     # 压测 cuda:3
bash program/run.sh          # 批量占用 GPU 3~7
bash program/kill.sh         # 全部停掉
```

---

## 六、环境准备

```bash
# CV 数据集工具箱
pip install opencv-python numpy matplotlib tqdm pycocotools scikit-image

# data_prepare（核心，依赖较杂）
pip install opencv-python pandas tqdm numpy matplotlib requests nltk py7zr paddleocr modelscope vbench torch
# 视频处理还需系统安装 ffmpeg；tools/scoring 等需 torchrun + GPU

# text2video（文生视频）
pip install torch torchvision transformers diffusers modelscope soundfile scipy pillow

# program（GPU 压测）
pip install torch
```

各模块第三方依赖：

| 文件 | 依赖 |
|---|---|
| `cv/convert.py` | opencv-python, tqdm |
| `cv/visualize.py` | opencv-python, numpy, matplotlib, pycocotools, scikit-image |
| `cv/stats.py` | 无（仅标准库） |
| `data_prepare/file_ops.py` | 仅标准库（manifest 模式懒加载 pandas/tqdm，tqdm 缺失降级为普通迭代） |
| `data_prepare/video_transcode.py` | 系统 ffmpeg + tqdm |
| `data_prepare/extract_frames.py` / `video_info_scan.py` | opencv-python |
| `data_prepare/evaluate.py` / `step.py` | torch, vbench |
| `text2video/*.py` | torch, diffusers, transformers, torchvision, pillow；`wanvace.py` 另需 modelscope |

---

## 七、注意事项 / 已知问题

### 通用
1. **大量硬编码路径**：多数脚本内置本机路径（如 `/home/yangyiran/...`、`D:\code\...`），直接 `python xxx.py` 会沿用；新机器请传入实际路径或改默认值。
2. **凭据安全**：`analysis_ds.py`（AppId / AppSecret）、`upload.py`（ModelScope token）在公开版本中**已脱敏为占位符**，内网地址分别由 `DEEPSEEK_HOST` / `UPLOAD_DIR` 环境变量注入；使用前请自行填入凭据，**不要把自己的真实凭据提交回仓库**（见 §2.6）。

### data_prepare
3. `time.py` 文件名与 stdlib 冲突，根目录运行其他脚本时可能 `AttributeError`（见 §2.6）。
4. `paddle_ocr_test.py` 含未定义变量 bug，运行必崩（见 §2.6）。
5. `video_transcode.py` 的 tqdm `failed:` 计数恒为 0（日志正常）。
6. `file_ops.py --selection tree` 默认同名冲突即 `sys.exit(1)`，移动前请确认无冲突或加 `--no-conflict-guard`。
7. `tools/scene_cut/scene_detect.py` 默认阈值 3.0；`tools/scoring/optical_flow/inference.py` 默认 ckpt 为特定机器绝对路径，换环境必须显式传参。

### cv
8. `convert` 中心点 `-1` 为原坐标算法保留写法，按需调整。
9. `vis_txt_results` 依赖固定文件名约定（第 3~6 字符编号）；`vis_coco_mask` 为黑底掩膜。

### text2video
10. `*_infer.sh` 脚本名与 py 文件名不一致（`wan2.1_infer.sh` 内调 `python wan.py` 实际为 `wan2.1.py`；`cog_infer.sh` 内调 `cogvideo.py` 实际为 `cog.py`），直接 `bash` 会找不到文件。
11. `*_infer.sh` 的 `--model_path` 多为 CogVideoX 路径，喂给 HunyuanVideo/LTX/SkyReelsV2 会加载失败，需改成对应模型目录。
12. 包装脚本固定 `CUDA_VISIBLE_DEVICES=1`；`wanvace.py` 的 `__main__` 依次实例化 4 个 `Inference_*` 类，按需只保留要用的模式。

### 验证状态
- `cv/` 下 3 个模块已做逐项功能验证（2026-08-06），全部通过，修复 4 处真实缺陷（中心点 `dw`→`dh`、`os.path.join` 路径拼接、`reshape(-1,2)`、空 mask 跳过）。
- `data_prepare/` 合并重构（2026-08-07）：顶层脚本合并逻辑已用临时目录做功能等价测试（filter/tree 完整复现、manifest 逻辑一致），规范文件均 `py_compile` 通过。
- `text2video/`、`program/` 仅做代码阅读与文档化，未执行推理验证（依赖 GPU / 大模型权重）。

---

## 八、支持的数据格式速查

| 格式 | 关键结构 | 备注 |
|---|---|---|
| Pascal VOC XML | `<annotation>/<object>/<bndbox>` | 目标检测常用 |
| DOTA XML | 同上 + `ImageSets/Main/{split}.txt` | 遥感大图 |
| YOLO txt | 每行 `class x_center y_center w h`（归一化） | 训练标签 |
| COCO JSON | `images`/`annotations`(bbox,segmentation)/`categories` | 通用检测/分割 |
| 检测 JSON | `objects` 或 `frames[0].objects`，`box2d`(x1,y1,x2,y2) | BDD / 行人检测 |
| LabelMe JSON | `shapes`，`points` | 标注工具导出 |
| 分割 JSON | `objects[].segmentation` + `size{width,height}` | 多边形 mask |
| 分割 PNG | `*_seg.png` 单通道掩膜 | 黄色叠加使用 |
| meta CSV（data_prepare） | `path`(必需) + `text`/`num_frames`/`width`/`height`/`aes`/`flow`/`match`/`cmotion` | 全流程统一载体 |
