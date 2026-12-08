import os
import json
import subprocess
import shutil


os.environ['MASTER_PORT'] = '29140'


def clear_folder_if_not_empty(folder_path):
    # 检查路径是否存在
    if not os.path.exists(folder_path):
        print(f"❌ 文件夹不存在：{folder_path}")
        return

    # 检查文件夹内容
    if not os.listdir(folder_path):
        print(f"✅ 文件夹为空，无需清理：{folder_path}")
    else:
        # 删除文件夹内所有内容
        for item in os.listdir(folder_path):
            item_path = os.path.join(folder_path, item)
            try:
                if os.path.isfile(item_path) or os.path.islink(item_path):
                    os.remove(item_path)  # 删除文件或符号链接
                elif os.path.isdir(item_path):
                    shutil.rmtree(item_path)  # 删除子文件夹
            except Exception as e:
                print(f"⚠️ 删除失败：{item_path}，原因：{e}")
        print(f"🧹 已清空文件夹内容：{folder_path}")

def merge_specific_txt_files(source_folder, output_file):
    """
    只提取以 '_en.txt' 结尾的文件，按字符串顺序排序后合并
    
    :param source_folder: 存放原始 txt 的文件夹路径
    :param output_file: 合并后的文件名
    """
    # 1. 获取所有以 _en.txt 结尾的文件
    # 使用列表推导式进行高效过滤
    files = [f for f in os.listdir(source_folder) if f.endswith('_en.txt')]
    
    # 2. 字符串排序（Lexicographical order）
    # 这样 'GMRW_06393_en.txt' 会被正确排序，不会报 int 转换错误
    files.sort()

    print(f"检测到符合条件 (_en.txt) 的文件共: {len(files)} 个")

    if not files:
        print("文件夹中没有找到以 _en.txt 结尾的文件，请检查路径。")
        return

    try:
        with open(output_file, 'w', encoding='utf-8') as outfile:
            for i, filename in enumerate(files):
                file_path = os.path.join(source_folder, filename)
                print(file_path)
                
                # 读取并写入内容
                with open(file_path, 'r', encoding='utf-8', errors='ignore') as infile:
                    content = infile.read()
                    outfile.write(content)
                    
                    # 确保每个文件的内容结尾都有换行符，防止合并后内容粘连
                    if not content.endswith('\n'):
                        outfile.write('\n')
                
                # 进度打印（每处理 5% 打印一次，适合大批量任务）
                if (i + 1) % 5000 == 0 or (i + 1) == len(files):
                    print(f"进度: {i + 1} / {len(files)} ({(i+1)/len(files)*100:.1f}%)")

        print(f"--- 任务完成 ---")
        print(f"合并结果已保存至: {os.path.abspath(output_file)}")
        
    except Exception as e:
        print(f"合并过程中出现异常: {e}")


# === 修改为你自己的路径（统一管理）===
video_folder = "/data_vepfs_st_byy/yangyiran/data/wrong" 
prompt_txt_path = "/data_vepfs_st_byy/yangyiran/data/wrong/demo.txt" 
output_json_path = "/data_vepfs_st_byy/yangyiran/code/data_prepare/eva/video_prompt_map.json"
evaluate_py = "evaluate.py"
eva_results_path = "/data_vepfs_st_byy/yangyiran/code/data_prepare/evaluation_results"
gpu_id = 0  # 例如 0、1、2、3，根据你自己的显卡来填

clear_folder_if_not_empty(eva_results_path)

os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

# === Step 1: 生成 JSON ===

# 修改第 48-49 行
video_files = sorted([f for f in os.listdir(video_folder) if f.endswith('.mp4')])

print(video_files)

merge_specific_txt_files(video_folder, prompt_txt_path)

with open(prompt_txt_path, 'r', encoding='utf-8') as f:
    prompts = [line.strip() for line in f if line.strip()]

if len(video_files) != len(prompts):
    raise ValueError(f"视频数量 ({len(video_files)}) 与提示词数量 ({len(prompts)}) 不一致！")

video_prompt_dict = {}
for video_file, prompt in zip(video_files, prompts):
    full_video_path = os.path.abspath(os.path.join(video_folder, video_file))
    video_prompt_dict[full_video_path] = prompt

with open(output_json_path, 'w', encoding='utf-8') as f:
    json.dump(video_prompt_dict, f, ensure_ascii=False, indent=4)

print(f"[OK] 已生成 JSON：{output_json_path}")

# === Step 2: 自动评测 + 指定 GPU（修改重点在这里）===
print("\n开始执行视频质量评测任务 ...\n")
print("测试维度：aesthetic_quality, imaging_quality, overall_consistency\n")

def run_eval(dimension, extra_args=""):
    cmd = f"CUDA_VISIBLE_DEVICES={gpu_id} python {evaluate_py} --dimension {dimension} --videos_path {video_folder} {extra_args} --mode=custom_input --output_path {eva_results_path}"
    print(f"\n[RUN] {cmd}")
    subprocess.run(cmd, shell=True, check=True)

# overall_consistency（需要 JSON）
run_eval("overall_consistency", f"--prompt_file {output_json_path}")


print("\n✅ 全部评测任务执行完毕！并已固定运行在 GPU:", gpu_id)


def calculate_total_score(aesthetic, imaging, dynamics, consistency):
    """
    根据四项指标及其权重计算总分。
    权重：美学 0.2，成像 0.2，动态 0.2，一致性 0.4
    """
    total = (
        0.2 * aesthetic +
        0.2 * imaging +
        0.2 * dynamics +
        0.4 * consistency
    )
    return total

def parse_json_folder(folder_path):
    results = []

    # 遍历目录
    for root, _, files in os.walk(folder_path):
        for file in files:
            if file.endswith(".json"):
                json_path = os.path.join(root, file)

                try:
                    with open(json_path, 'r', encoding='utf-8') as f:
                        data = json.load(f)
                except json.JSONDecodeError:
                    print(f"[跳过] {json_path} 不是有效的 JSON 文件 (解析失败)")
                    continue
                except Exception as e:
                    print(f"[跳过] {json_path} 读取异常: {e}")
                    continue

                # ✅ 跳过非字典结构的 JSON（例如 list 或数字等）
                if not isinstance(data, dict):
                    print(f"[跳过] {json_path} JSON 根结构不是 dict，而是 {type(data).__name__}")
                    continue

                # 逐维度解析
                for category, value in data.items():
                    if (
                        isinstance(value, list)
                        and len(value) == 2
                        and isinstance(value[0], (float, int))
                        and isinstance(value[1], list)
                    ):
                        score = value[0]
                        sub_count = len(value[1])
                        results.append({
                            "file": json_path,
                            "category": category,
                            "score": score,
                            "sub_count": sub_count
                        })

    return results

def get_score_by_category(results, category_name):
    for item in results:
        if item["category"] == category_name:
            return item["score"]
    return None  # 没找到则返回 None

def get_score_by_sub_count(results, category_name):
    for item in results:
        if item["category"] == category_name:
            return item["sub_count"]
    return None  # 没找到则返回 None

# 计算总分
results = parse_json_folder(eva_results_path)
consistency = get_score_by_category(results, "overall_consistency")
print("overall_consistency", consistency)
