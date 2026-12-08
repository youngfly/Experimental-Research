import torch
from diffusers.utils import export_to_video, load_image
from diffusers import AutoencoderKLWan, WanPipeline
from diffusers.schedulers.scheduling_unipc_multistep import UniPCMultistepScheduler
from transformers import CLIPVisionModel
from diffusers import AutoencoderKLWan, WanImageToVideoPipeline

import os
import cv2
import numpy as np
from math import gcd
import torch.nn as nn
import argparse
from typing import Literal
from pathlib import Path

RESOLUTION_MAP = {
    "Wan2.1-T2V-1.3B-Diffusers": (480, 832),
    "Wan2.1-T2V-14B-Diffusers": (720, 1280),
    "Wan2.1-I2V-14B-480P-Diffusers": (480, 832),
    "Wan2.1-I2V-14B-720P-Diffusers": (480, 720),
}


def check_and_create_directory(path):
    # 判断路径是否存在
    if not os.path.exists(path):
        # 如果路径不存在，创建文件夹
        os.makedirs(path)
        print(f"文件夹 '{path}' 已成功创建。")
    else:
        print(f"文件夹 '{path}' 已经存在。")



class Inference:
    def __init__(self, model_path: str, 
                 generate_type: str = Literal["t2v", "i2v"],):
        filename = Path(model_path).name

        if generate_type == "i2v":
            image_encoder = CLIPVisionModel.from_pretrained(model_path, subfolder="image_encoder", torch_dtype=torch.float32)
            vae = AutoencoderKLWan.from_pretrained(model_path, subfolder="vae", torch_dtype=torch.float32)
            self.pipe = WanImageToVideoPipeline.from_pretrained(model_path, vae=vae, image_encoder=image_encoder, torch_dtype=torch.bfloat16)
        elif generate_type == "t2v":
            vae = AutoencoderKLWan.from_pretrained(model_path, subfolder="vae", torch_dtype=torch.float32)
            if filename == "Wan2.1-T2V-14B-Diffusers":
                flow_shift = 5.0 # 5.0 for 720P, 3.0 for 480P
            elif filename == "Wan2.1-T2V-1.3B-Diffusers":
                flow_shift = 3.0 # 5.0 for 720P, 3.0 for 480P
            self.pipe = WanPipeline.from_pretrained(model_path, vae=vae, torch_dtype=torch.bfloat16)
            self.pipe.scheduler = UniPCMultistepScheduler(prediction_type='flow_prediction', use_flow_sigmas=True, num_train_timesteps=1000, flow_shift=flow_shift)
        else:
            print("we can not support other methods")

        self.pipe.to("cuda")

    def generate_video(self,  prompt: str,  
                       model_path:str,
                       output_path: str = "./output.mp4",    
                       generate_type: str = Literal["t2v", "i2v"], 
                       image_or_video_path: str = "",):
        negative_prompt = "Bright tones, overexposed, static, blurred details, subtitles, style, works, paintings, images, static, overall gray, worst quality, low quality, JPEG compression residue, ugly, incomplete, extra fingers, poorly drawn hands, poorly drawn faces, deformed, disfigured, misshapen limbs, fused fingers, still picture, messy background, three legs, many people in the background, walking backwards"
        filename = Path(model_path).name
        if generate_type == "i2v":
            image =  load_image(image_or_video_path)
            if filename == "Wan2.1-I2V-14B-480P-Diffusers":
                max_area = 480 * 832
                aspect_ratio = image.height / image.width
                mod_value = self.pipe.vae_scale_factor_spatial * self.pipe.transformer.config.patch_size[1]
                height = round(np.sqrt(max_area * aspect_ratio)) // mod_value * mod_value
                width = round(np.sqrt(max_area / aspect_ratio)) // mod_value * mod_value
                image = image.resize((width, height))
                print(filename, max_area)
            elif filename == "Wan2.1-I2V-14B-720P-Diffusers":
                max_area = 720 * 1280
                aspect_ratio = image.height / image.width
                mod_value = self.pipe.vae_scale_factor_spatial * self.pipe.transformer.config.patch_size[1]
                height = round(np.sqrt(max_area * aspect_ratio)) // mod_value * mod_value
                width = round(np.sqrt(max_area / aspect_ratio)) // mod_value * mod_value
                image = image.resize((width, height))
                print(filename, max_area)
        elif generate_type == "t2v":
            if filename == "Wan2.1-T2V-14B-Diffusers":
                flow_shift = 5.0 # 5.0 for 720P, 3.0 for 480P
                height_input = 720
                width_input = 1280
                print(filename, flow_shift, height_input, width_input)
            elif filename == "Wan2.1-T2V-1.3B-Diffusers":
                flow_shift = 3.0 # 5.0 for 720P, 3.0 for 480P
                height_input = 480
                width_input = 832
                print(filename, flow_shift, height_input, width_input)
        else:
            print("some is wrong")
    

        
        if generate_type == "i2v":
                video_generate = self.pipe(
                    image=image, 
                    prompt=prompt, 
                    negative_prompt=negative_prompt, 
                    height=height, 
                    width=width, 
                    num_frames=81, 
                    guidance_scale=5.0
                ).frames[0]
        elif generate_type == "t2v":
                video_generate = self.pipe(
                    prompt=prompt,
                    negative_prompt=negative_prompt,
                    height=height_input,  # 720
                    width=width_input,   # 1280
                    num_frames=81,
                    guidance_scale=5.0,
                ).frames[0]

        export_to_video(video_generate, output_path, fps=16)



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
    
    model = Inference(args.model_path,args.generate_type)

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
                model_path = args.model_path,
                output_path = save_name,
                generate_type = args.generate_type,
                image_or_video_path = args.image_or_video_path
            )