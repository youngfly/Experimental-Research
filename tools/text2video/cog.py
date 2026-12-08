"""
This script demonstrates how to generate a video using the CogVideoX model with the Hugging Face `diffusers` pipeline.
The script supports different types of video generation, including text-to-video (t2v), image-to-video (i2v),
and video-to-video (v2v), depending on the input data and different weight.

- text-to-video: THUDM/CogVideoX-5b or THUDM/CogVideoX-2b
- video-to-video: THUDM/CogVideoX-5b or THUDM/CogVideoX-2b
- image-to-video: THUDM/CogVideoX-5b-I2V

Running the Script:
To run the script, use the following command with appropriate arguments:

```bash
$ python cli_demo.py --prompt "A girl riding a bike." --model_path THUDM/CogVideoX-5b --generate_type "t2v"
```

Additional options are available to specify the model path, guidance scale, number of inference steps, video generation type, and output paths.
"""
import argparse
from typing import Literal
import os
import torch
from diffusers import (
    CogVideoXPipeline,
    CogVideoXDDIMScheduler,
    CogVideoXDPMScheduler,
    CogVideoXImageToVideoPipeline,
    CogVideoXVideoToVideoPipeline,
)

from diffusers.utils import export_to_video, load_image, load_video
import numpy as np
from math import gcd
import torch.nn as nn
import torchvision.transforms as transforms
from diffusers.image_processor import VaeImageProcessor


def check_and_create_directory(path):
    # 判断路径是否存在
    if not os.path.exists(path):
        # 如果路径不存在，创建文件夹
        os.makedirs(path)
        print(f"文件夹 '{path}' 已成功创建。")
    else:
        print(f"文件夹 '{path}' 已经存在。")


class Inference:
    def __init__(self,     
                model_path: str,
                lora_path: str = None,
                generate_type: str = Literal["t2v", "i2v", "v2v"],
    ):

        if generate_type == "i2v":
            self.pipe = CogVideoXImageToVideoPipeline.from_pretrained(model_path, torch_dtype=dtype)
        elif generate_type == "t2v":
            self.pipe = CogVideoXPipeline.from_pretrained(model_path, torch_dtype=dtype)
        else:
            self.pipe = CogVideoXVideoToVideoPipeline.from_pretrained(model_path, torch_dtype=dtype)
        
        if lora_path:
            # original
            # pipe.load_lora_weights(lora_path, weight_name="pytorch_lora_weights.safetensors", adapter_name="test_1")
            # pipe.fuse_lora(lora_scale=1 / lora_rank)

            # cogvideo-factory
            lora_name = "lora_adapter"
            self.pipe.load_lora_weights(lora_path, weight_name="pytorch_lora_weights.safetensors", adapter_name=lora_name)
            self.pipe.set_adapters([lora_name], [1.0])
        
        self.pipe.scheduler = CogVideoXDPMScheduler.from_config(self.pipe.scheduler.config, timestep_spacing="trailing")

        self.pipe.to("cuda")
        self.pipe.vae.enable_slicing()
        self.pipe.vae.enable_tiling()

    def generate_video(self, 
                    prompt: str,
                    image_or_video_path: str = "",
                    output_path: str = "./output.mp4",
                    num_inference_steps: int = 50,
                    guidance_scale: float = 6.0,
                    num_videos_per_prompt: int = 1,
                    dtype: torch.dtype = torch.bfloat16,
                    generate_type: str = Literal["t2v", "i2v", "v2v"],  # i2v: image to video, v2v: video to video
                    seed: int = 42,):
        
        
        if generate_type == "i2v":
            image = load_image(image=image_or_video_path)
            video_generate = self.pipe(
                prompt=prompt,
                image=image,  # The path of the image to be used as the background of the video
                num_videos_per_prompt=num_videos_per_prompt,  # Number of videos to generate per prompt
                num_inference_steps=num_inference_steps,  # Number of inference steps
                num_frames=49,  # Number of frames to generate，changed to 49 for diffusers version `0.30.3` and after.
                use_dynamic_cfg=True,  # This id used for DPM Sechduler, for DDIM scheduler, it should be False
                guidance_scale=guidance_scale,
                generator=torch.Generator().manual_seed(seed),  # Set the seed for reproducibility
            ).frames[0]
        elif generate_type == "t2v":
            video_generate = self.pipe(
                prompt=prompt,
                num_videos_per_prompt=num_videos_per_prompt,
                num_inference_steps=num_inference_steps,
                num_frames=49,
                use_dynamic_cfg=True,
                guidance_scale=guidance_scale,
                generator=torch.Generator().manual_seed(seed),
            ).frames[0]
        else:
            video = load_video(image_or_video_path)
            video_generate = self.pipe(
                prompt=prompt,
                video=video,  # The path of the video to be used as the background of the video
                num_videos_per_prompt=num_videos_per_prompt,
                num_inference_steps=num_inference_steps,
                # num_frames=49,
                use_dynamic_cfg=True,
                guidance_scale=guidance_scale,
                generator=torch.Generator().manual_seed(seed),  # Set the seed for reproducibility
            ).frames[0]

        export_to_video(video_generate, output_path, fps=8)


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
        "--model_path", type=str, default="THUDM/CogVideoX-5b", help="The path of the pre-trained model to be used"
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
    
    model = Inference(args.model_path, generate_type=args.generate_type)

    file_path = args.prompt
    if args.guide_mode == "prompt":
        # we add another function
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

                model.generate_video(
                    prompt=line,
                    image_or_video_path=args.image_or_video_path,
                    output_path=save_name,
                    num_inference_steps=args.num_inference_steps,
                    guidance_scale=args.guidance_scale,
                    num_videos_per_prompt=args.num_videos_per_prompt,
                    dtype=dtype,
                    generate_type=args.generate_type,  
                    seed=args.seed,
                )
