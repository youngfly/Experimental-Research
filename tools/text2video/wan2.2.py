import torch
import numpy as np
from diffusers import WanPipeline, AutoencoderKLWan, WanTransformer3DModel, UniPCMultistepScheduler
from diffusers.utils import export_to_video, load_image

import os
import cv2
import numpy as np
from math import gcd
import torch.nn as nn
import argparse
from typing import Literal
from pathlib import Path

def check_and_create_directory(path):
    # 判断路径是否存在
    if not os.path.exists(path):
        # 如果路径不存在，创建文件夹
        os.makedirs(path)
        print(f"文件夹 '{path}' 已成功创建。")
    else:
        print(f"文件夹 '{path}' 已经存在。")


class Inference:
    def __init__(self, model_path):
        dtype = torch.bfloat16
        device = "cuda"
        vae = AutoencoderKLWan.from_pretrained(model_path, subfolder="vae", torch_dtype=torch.float32)
        self.pipe = WanPipeline.from_pretrained(model_path, vae=vae, torch_dtype=dtype)
        self.pipe.to("cuda")


    def generate_video(self,  prompt: str,  
                       output_path: str = "./output.mp4"
                       ):
        height = 704
        width = 1280
        num_frames = 121
        num_inference_steps = 50
        guidance_scale = 5.0
        negative_prompt = "色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，最差质量，低质量，JPEG压缩残留，丑陋的，残缺的，多余的手指，画得不好的手部，画得不好的脸部，畸形的，毁容的，形态畸形的肢体，手指融合，静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走"


        video_generate = self.pipe(
            prompt=prompt,
            negative_prompt=negative_prompt,
            height=height,
            width=width,
            num_frames=num_frames,
            guidance_scale=guidance_scale,
            num_inference_steps=num_inference_steps,
        ).frames[0]
        export_to_video(video_generate, output_path, fps=24)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate a video from a text prompt using CogVideoX")
    parser.add_argument("--prompt", type=str, required=True, help="The description of the video to be generated")
    parser.add_argument(
        "--image_or_video_path",
        type=str,
        default=None,
        help="The path of the image to be used as the background of the video",
    )
    parser.add_argument(
        "--model_path", type=str, default="Wan-AI/Wan2.1-T2V-14B-Diffusers", help="The path of the pre-trained model to be used"
    )
    parser.add_argument("--lora_path", type=str, default=None, help="The path of the LoRA weights to be used")
    parser.add_argument("--lora_rank", type=int, default=128, help="The rank of the LoRA weights")
    parser.add_argument(
        "--output_path", type=str, default="./output.mp4", help="The path where the generated video will be saved"
    )
    parser.add_argument("--guidance_scale", type=float, default=6.0, help="The scale for classifier-free guidance")
    parser.add_argument(
        "--num_inference_steps", type=int, default=50, help="Number of steps for the inference process"
    )
    parser.add_argument("--num_videos_per_prompt", type=int, default=1, help="Number of videos to generate per prompt")
    parser.add_argument(
        "--generate_type", type=str, default="t2v", help="The type of video generation (e.g., 't2v', 'i2v', 'v2v')"
    )
    parser.add_argument(
        "--dtype", type=str, default="bfloat16", help="The data type for computation (e.g., 'float16' or 'bfloat16')"
    )
    parser.add_argument("--seed", type=int, default=42, help="The seed for reproducibility")
    parser.add_argument("--guide_mode", type=str, default="prompt", help="The mode we use e.g., 'prompt' or 'image' ")
    args = parser.parse_args()
    dtype = torch.float16 if args.dtype == "float16" else torch.bfloat16
    
    model = Inference(args.model_path)

    file_path = args.prompt
    with open(file_path, 'r', encoding='utf-8') as file:
        # 遍历文件的每一行
        for line_number, line in enumerate(file, start=1):
            # 去掉行末的换行符（如果有）
            line = line.strip()
            # 打印每一行
            print(line)
            check_and_create_directory(args.output_path)
            save_name = args.output_path + "/{}.mp4".format(line_number)
            print(save_name)
            # generate the video
            model.generate_video(
                prompt = line,
                output_path = save_name,
            )