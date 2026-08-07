import os
from safetensors.torch import load_file
from typing import Union, List

def get_safetensors_keys_load(file_path: Union[str, os.PathLike]) -> List[str]:
    """
    加载一个 safetensors 文件，并返回其中所有的键 (keys)。
    注意: 此方法会将所有张量加载到内存中。

    参数:
        file_path: safetensors 文件的路径。

    返回:
        一个包含所有键名（张量名）的列表。
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"文件未找到: {file_path}")

    try:
        # 加载文件内容，返回一个字典
        tensors = load_file(file_path, device="cpu")
        
        # 字典的键就是张量的名字
        keys = list(tensors.keys())
        
        print(f"成功加载并提取 {len(keys)} 个键。")
        return keys

    except Exception as e:
        print(f"加载 safetensors 文件 {file_path} 时发生错误: {e}")
        return []

# --- 示例用法 (假设存在文件) ---
# 替换成您的实际 .safetensors 文件路径
safetensors_file_path = "/data/yangyiran/code/research/Self-Forcing-Plus/200.safetensors"


safetensors_file_path = "/data/yangyiran/model/Wan2.1-T2V-1.3B/diffusion_pytorch_model.safetensors"

safetensors_file_path = "/data/yangyiran/checkpoint/Wan2.2-TI2V-5B_lora2/epoch-0.safetensors"


all_keys = get_safetensors_keys_load(safetensors_file_path)
print("\n--- 提取到的所有 Key ---")
for key in all_keys:
    print(key)