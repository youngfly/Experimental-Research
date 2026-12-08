import torch
import PIL.Image
from modelscope import AutoencoderKLWan, WanVACEPipeline
from diffusers.schedulers.scheduling_unipc_multistep import UniPCMultistepScheduler
from diffusers.utils import export_to_video, load_image, load_video
import os
from pathlib import Path
from typing import Literal
import argparse
import numpy as np
from typing import List

RESOLUTION_MAP = {
    "Wan2.1-VACE-1.3B-diffusers": (480, 832),
    "Wan2.1-VACE-14B-diffusers": (720, 1280),
}

def check_and_create_directory(path):
    # 判断路径是否存在
    if not os.path.exists(path):
        # 如果路径不存在，创建文件夹
        os.makedirs(path)
        print(f"文件夹 '{path}' 已成功创建。")
    else:
        print(f"文件夹 '{path}' 已经存在。")


class Inference_FLF2V:
    def  __init__(self, model_path: str):
        filename = Path(model_path).name
        vae = AutoencoderKLWan.from_pretrained(model_path, subfolder="vae", torch_dtype=torch.float32)
        self.pipe = WanVACEPipeline.from_pretrained(model_path, vae=vae, torch_dtype=torch.bfloat16)
        if filename == "Wan2.1-VACE-14B-diffusers":
            flow_shift = 5.0 # 5.0 for 720P, 3.0 for 480P
        elif filename == "Wan2.1-VACE-1.3B-diffusers":
            flow_shift = 3.0  # 5.0 for 720P, 3.0 for 480P
        self.pipe.scheduler = UniPCMultistepScheduler.from_config(self.pipe.scheduler.config, flow_shift=flow_shift)
        self.pipe.to("cuda")


    def prepare_video_and_mask(self, first_img: PIL.Image.Image, last_img: PIL.Image.Image, height: int, width: int, num_frames: int):
        first_img = first_img.resize((width, height))
        last_img = last_img.resize((width, height))
        frames = []
        frames.append(first_img)
        # Ideally, this should be 127.5 to match original code, but they perform computation on numpy arrays
        # whereas we are passing PIL images. If you choose to pass numpy arrays, you can set it to 127.5 to
        # match the original code.
        frames.extend([PIL.Image.new("RGB", (width, height), (128, 128, 128))] * (num_frames - 2))
        frames.append(last_img)
        mask_black = PIL.Image.new("L", (width, height), 0)
        mask_white = PIL.Image.new("L", (width, height), 255)
        mask = [mask_black, *[mask_white] * (num_frames - 2), mask_black]
        return frames, mask
    

    def generate_video(self, prompt:str,model_path:str,output_path: str = "./output.mp4",):
        
        # prompt = "CG animation style, a small blue bird takes off from the ground, flapping its wings. The bird's feathers are delicate, with a unique pattern on its chest. The background shows a blue sky with white clouds under bright sunshine. The camera follows the bird upward, capturing its flight and the vastness of the sky from a close-up, low-angle perspective."
        negative_prompt = "Bright tones, overexposed, static, blurred details, subtitles, style, works, paintings, images, static, overall gray, worst quality, low quality, JPEG compression residue, ugly, incomplete, extra fingers, poorly drawn hands, poorly drawn faces, deformed, disfigured, misshapen limbs, fused fingers, still picture, messy background, three legs, many people in the background, walking backwards"

        first_frame = load_image("https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/diffusers/flf2v_input_first_frame.png")
        last_frame = load_image("https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/diffusers/flf2v_input_last_frame.png")



        filename = Path(model_path).name
        if filename == "Wan2.1-VACE-14B-diffusers":
            height_input = 720
            width_input = 1280
        elif filename == "Wan2.1-VACE-1.3B-diffusers":
            height_input = 480
            width_input = 832

        num_frames = 81
        video, mask = self.prepare_video_and_mask(first_frame, last_frame, height_input, width_input, num_frames)

        video_generate = self.pipe(
            video=video,
            mask=mask,
            prompt=prompt,
            negative_prompt=negative_prompt,
            height=height_input,
            width=width_input,
            num_frames=num_frames,
            num_inference_steps=30,
            guidance_scale=5.0,
            generator=torch.Generator().manual_seed(42),
        ).frames[0]

        export_to_video(video_generate, output_path, fps=16)

class Inference_I2V:
    def  __init__(self, model_path: str):
        filename = Path(model_path).name
        vae = AutoencoderKLWan.from_pretrained(model_path, subfolder="vae", torch_dtype=torch.float32)
        self.pipe = WanVACEPipeline.from_pretrained(model_path, vae=vae, torch_dtype=torch.bfloat16)
        if filename == "Wan2.1-VACE-14B-diffusers":
            flow_shift = 5.0 # 5.0 for 720P, 3.0 for 480P
        elif filename == "Wan2.1-VACE-1.3B-diffusers":
            flow_shift = 3.0  # 5.0 for 720P, 3.0 for 480P
        self.pipe.scheduler = UniPCMultistepScheduler.from_config(self.pipe.scheduler.config, flow_shift=flow_shift)
        self.pipe.to("cuda")
    

    def prepare_video_and_mask(self, img: PIL.Image.Image, height: int, width: int, num_frames: int):
        img = img.resize((width, height))
        frames = [img]
        # Ideally, this should be 127.5 to match original code, but they perform computation on numpy arrays
        # whereas we are passing PIL images. If you choose to pass numpy arrays, you can set it to 127.5 to
        # match the original code.
        frames.extend([PIL.Image.new("RGB", (width, height), (128, 128, 128))] * (num_frames - 1))
        mask_black = PIL.Image.new("L", (width, height), 0)
        mask_white = PIL.Image.new("L", (width, height), 255)
        mask = [mask_black, *[mask_white] * (num_frames - 1)]
        return frames, mask


    def generate_video(self, prompt:str,model_path:str,output_path: str = "./output.mp4",):
        prompt = "An astronaut emerging from a cracked, otherworldly egg on the barren surface of the Moon—his form silhouetted against the stark lunar dust, as if being born into silence. The vast darkness of space looms behind, punctuated by distant stars, capturing the immense depth and isolation of the cosmos. The scene is rendered in ultra-realistic, cinematic detail, with dramatic lighting and a breath-taking, movie-like camera angle that evokes awe and mystery—blending themes of rebirth, exploration, and the uncanny."
        negative_prompt = "Bright tones, overexposed, static, blurred details, subtitles, style, works, paintings, images, static, overall gray, worst quality, low quality, JPEG compression residue, ugly, incomplete, extra fingers, poorly drawn hands, poorly drawn faces, deformed, disfigured, misshapen limbs, fused fingers, still picture, messy background, three legs, many people in the background, walking backwards"
        image = load_image("https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/diffusers/astronaut.jpg")

        filename = Path(model_path).name
        if filename == "Wan2.1-VACE-14B-diffusers":
            height_input = 720
            width_input = 1280
        elif filename == "Wan2.1-VACE-1.3B-diffusers":
            height_input = 480
            width_input = 832
        num_frames = 81
        video, mask = self.prepare_video_and_mask(image, height_input, width_input, num_frames)

        output = self.pipe(
            video=video,
            mask=mask,
            prompt=prompt,
            negative_prompt=negative_prompt,
            height=height_input,
            width=width_input,
            num_frames=num_frames,
            num_inference_steps=30,
            guidance_scale=5.0,
            generator=torch.Generator().manual_seed(42),
        ).frames[0]
        export_to_video(output, output_path, fps=16)

class Inference_L2V:
    def  __init__(self, model_path: str):
        filename = Path(model_path).name
        vae = AutoencoderKLWan.from_pretrained(model_path, subfolder="vae", torch_dtype=torch.float32)
        self.pipe = WanVACEPipeline.from_pretrained(model_path, vae=vae, torch_dtype=torch.bfloat16)
        if filename == "Wan2.1-VACE-14B-diffusers":
            flow_shift = 5.0 # 5.0 for 720P, 3.0 for 480P
        elif filename == "Wan2.1-VACE-1.3B-diffusers":
            flow_shift = 3.0  # 5.0 for 720P, 3.0 for 480P
        self.pipe.scheduler = UniPCMultistepScheduler.from_config(self.pipe.scheduler.config, flow_shift=flow_shift)
        self.pipe.to("cuda")    


    def prepare_video_and_mask(self, img: PIL.Image.Image, height: int, width: int, num_frames: int):
        img = img.resize((width, height))
        frames = []
        # Ideally, this should be 127.5 to match original code, but they perform computation on numpy arrays
        # whereas we are passing PIL images. If you choose to pass numpy arrays, you can set it to 127.5 to
        # match the original code.
        frames.extend([PIL.Image.new("RGB", (width, height), (128, 128, 128))] * (num_frames - 1))
        frames.append(img)
        mask_black = PIL.Image.new("L", (width, height), 0)
        mask_white = PIL.Image.new("L", (width, height), 255)
        mask = [*[mask_white] * (num_frames - 1), mask_black]
        return frames, mask


    def generate_video(self, prompt:str,model_path:str,output_path: str = "./output.mp4",):

        prompt = "An astronaut emerging from a cracked, otherworldly egg on the barren surface of the Moon—his form silhouetted against the stark lunar dust, as if being born into silence. The vast darkness of space looms behind, punctuated by distant stars, capturing the immense depth and isolation of the cosmos. The scene is rendered in ultra-realistic, cinematic detail, with dramatic lighting and a breath-taking, movie-like camera angle that evokes awe and mystery—blending themes of rebirth, exploration, and the uncanny."
        negative_prompt = "Bright tones, overexposed, static, blurred details, subtitles, style, works, paintings, images, static, overall gray, worst quality, low quality, JPEG compression residue, ugly, incomplete, extra fingers, poorly drawn hands, poorly drawn faces, deformed, disfigured, misshapen limbs, fused fingers, still picture, messy background, three legs, many people in the background, walking backwards"
        image = load_image("https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/diffusers/astronaut.jpg")

        filename = Path(model_path).name
        if filename == "Wan2.1-VACE-14B-diffusers":
            height_input = 720
            width_input = 1280
        elif filename == "Wan2.1-VACE-1.3B-diffusers":
            height_input = 480
            width_input = 832
        num_frames = 81
        video, mask = self.prepare_video_and_mask(image, height_input, width_input, num_frames)

        output = self.pipe(
            video=video,
            mask=mask,
            prompt=prompt,
            negative_prompt=negative_prompt,
            height=height_input,
            width=width_input,
            num_frames=num_frames,
            num_inference_steps=30,
            guidance_scale=5.0,
            generator=torch.Generator().manual_seed(42),
        ).frames[0]
        export_to_video(output, output_path, fps=16)

class Inference_Inpaint_V2V:
    def __init__(self, model_path: str):
        filename = Path(model_path).name
        vae = AutoencoderKLWan.from_pretrained(model_path, subfolder="vae", torch_dtype=torch.float32)
        self.pipe = WanVACEPipeline.from_pretrained(model_path, vae=vae, torch_dtype=torch.bfloat16)

        # auto flow_shift
        if filename == "Wan2.1-VACE-14B-diffusers":
            flow_shift = 5.0  # 720P
        elif filename == "Wan2.1-VACE-1.3B-diffusers":
            flow_shift = 3.0  # 480P
        else:
            flow_shift = 3.0

        self.pipe.scheduler = UniPCMultistepScheduler.from_config(self.pipe.scheduler.config, flow_shift=flow_shift)
        self.pipe.to("cuda")

    def prepare_video_and_mask(self, video: List[PIL.Image.Image], height: int, width: int, num_frames: int):
        assert len(video) == num_frames
        frames = [frame.resize((width, height)) for frame in video]

        # Local mask (vertical editable strip in center)
        mask_black = PIL.Image.new("L", (width, height), 0)
        d = 80
        mask_white = PIL.Image.new("L", (2 * d, height), 255)
        mask_black.paste(mask_white, (width // 2 - d, 0))
        mask = [mask_black] * num_frames

        # Apply "gray background + inverse mask" logic
        for i in range(num_frames):
            bg = PIL.Image.new("RGB", (width, height), (128, 128, 128))
            mask_inverse = mask[i].point(lambda p: 255 - p)
            bg.paste(frames[i], mask=mask_inverse)
            frames[i] = bg

        return frames, mask

    def generate_video(self, prompt: str, input_video_path: str, output_path: str = "./output.mp4"):
        negative_prompt = (
            "Bright tones, overexposed, static, blurred details, subtitles, worst quality, low quality, "
            "JPEG compression residue, incomplete, deformed, still picture"
        )

        filename = Path(self.pipe.config._name_or_path).name
        if filename == "Wan2.1-VACE-14B-diffusers":
            height_input, width_input = 720, 1280
        else:
            height_input, width_input = 480, 832

        num_frames = 81
        video = load_video(input_video_path)[::2][:81]  # 按你的原逻辑取帧
        video, mask = self.prepare_video_and_mask(video, height_input, width_input, num_frames)

        output = self.pipe(
            video=video,
            mask=mask,
            prompt=prompt,
            negative_prompt=negative_prompt,
            height=height_input,
            width=width_input,
            num_frames=num_frames,
            num_inference_steps=30,
            guidance_scale=5.0,
            generator=torch.Generator().manual_seed(42),
        ).frames[0]

        export_to_video(output, output_path, fps=16)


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
    parser.add_argument("--mode", type=str, default="prompt", help=" ")
    args = parser.parse_args()
    dtype = torch.float16 if args.dtype == "float16" else torch.bfloat16
    
    model = Inference_FLF2V(args.model_path)
    model = Inference_I2V(args.model_path)
    model = Inference_L2V(args.model_path)
    model = Inference_Inpaint_V2V(args.model_path)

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
            )        