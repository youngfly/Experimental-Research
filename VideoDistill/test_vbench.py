import torch
from PIL import Image
from diffsynth import save_video, VideoData
import os
import shutil
import argparse
import random
from diffsynth.pipelines.wan_video_new import WanVideoPipeline, ModelConfig
os.environ["TOKENIZERS_PARALLELISM"] = "false"


def check_and_create_directory(path):
    # 判断路径是否存在
    if not os.path.exists(path):
        # 如果路径不存在，创建文件夹
        os.makedirs(path)
        print(f"文件夹 '{path}' 已成功创建。")
    else:
        print(f"文件夹 '{path}' 已经存在。")


class Inference:
    def __init__(self, lora_path):

        if lora_path == "1":
            self.pipe = WanVideoPipeline.from_pretrained(
                torch_dtype=torch.bfloat16,
                device="cuda",
                model_configs=[
                    ModelConfig(model_id="Wan-AI/Wan2.1-T2V-1.3B", 
                                origin_file_pattern="/data_vepfs_st_byy/yangyiran/model/Wan2.1-T2V-1.3B/diffusion_pytorch_model.safetensors", offload_device="cpu"),
                    ModelConfig(model_id="Wan-AI/Wan2.1-T2V-1.3B", 
                                origin_file_pattern="/data_vepfs_st_byy/yangyiran/model/Wan2.1-T2V-1.3B/models_t5_umt5-xxl-enc-bf16.pth", offload_device="cpu"),
                    ModelConfig(model_id="Wan-AI/Wan2.1-T2V-1.3B", 
                    origin_file_pattern="/data_vepfs_st_byy/yangyiran/model/Wan2.1-T2V-1.3B/Wan2.1_VAE.pth", offload_device="cpu"),
                ],
            )
        else :
            print("init the distill model")
            self.pipe = WanVideoPipeline.from_pretrained(
                torch_dtype=torch.bfloat16,
                device="cuda",
                model_configs=[
                    ModelConfig(model_id="Wan-AI/Wan2.1-T2V-1.3B", 
                                origin_file_pattern=lora_path, offload_device="cpu"),
                    ModelConfig(model_id="Wan-AI/Wan2.1-T2V-1.3B", 
                                origin_file_pattern="/data_vepfs_st_byy/yangyiran/model/Wan2.1-T2V-1.3B/models_t5_umt5-xxl-enc-bf16.pth", offload_device="cpu"),
                    ModelConfig(model_id="Wan-AI/Wan2.1-T2V-1.3B", 
                    origin_file_pattern="/data_vepfs_st_byy/yangyiran/model/Wan2.1-T2V-1.3B/Wan2.1_VAE.pth", offload_device="cpu"),
                ],
            )

            print("distill model is ok ")

        self.pipe.enable_vram_management()

    def generate_video(self,  
                       lora_path:str, 
                       prompt: str,  
                       output_path: str = "./output.mp4"):

        negative_prompt="色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，最差质量，低质量，JPEG压缩残留，丑陋的，残缺的，多余的手指，画得不好的手部，画得不好的脸部，畸形的，毁容的，形态畸形的肢体，手指融合，静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走"

        seed = random.randint(1, 100)
        if lora_path == "1":
            video = self.pipe(
                prompt=prompt,
                negative_prompt=negative_prompt,
                seed=seed, tiled=True,
            )
        else:
            video = self.pipe(
                prompt=prompt,
                negative_prompt=negative_prompt,
                seed=seed, tiled=True,
                num_inference_steps = 4,
                cfg_scale = 1
            )
        save_video(video, output_path, fps=15, quality=5)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate a video from a text prompt using wan")
    parser.add_argument("--filepath", type=str, default="./image/sm/prompts.txt", help="The prompt file or image file")
    parser.add_argument("--outputpath", type=str, default="./video/sm_t9",  help="save path")
    parser.add_argument("--lorapath", type=str, default="1", help="lora")
    parser.add_argument("--loraepoch", type=str, default="ep3", help="epoch")
    parser.add_argument("--mode", type=str, default="copy", help="copy or generate mode")        
    args = parser.parse_args()

    mode = args.mode
    print("mode", mode)

    file_path = args.filepath
    print("file_path:", file_path)
    outpath = args.outputpath
    print("outpath:", outpath)
    check_and_create_directory(outpath)

    lorapath=args.lorapath
    if lorapath=="1": 
        epoch = "base"
    model = Inference(lora_path=lorapath)
    print(" init the model is over")


    files_and_folders = os.listdir(file_path)
    files = [f for f in files_and_folders if os.path.isfile(os.path.join(file_path, f))]

    for file_txt in files:
        print(file_txt)
        file_txt_path = file_path + "/" + file_txt
        print(file_txt_path)
        sub_folder = outpath + '/' + file_txt.split(".")[0]
        print(sub_folder)
        os.makedirs(sub_folder, exist_ok=True)

        with open(file_txt_path, 'r', encoding='utf-8') as file:
            for line_number, line in enumerate(file, start=1):
                line = line.strip()

                if mode == "random":
                    # we generate all the random video
                    for index in range(5):
                        cur_save_path = f'{sub_folder}/{line}-{index}.mp4'
                        print(cur_save_path)
                        model.generate_video(
                            lora_path= lorapath ,
                            prompt = line,
                            output_path = cur_save_path,
                        )
                # For save the time, we copy from the the first video
                elif mode == "copy":
                    cur_save_path = f'{sub_folder}/{line}-0.mp4'
                    print(cur_save_path)
                    model.generate_video(
                        lora_path= lorapath ,
                        prompt = line,
                        output_path = cur_save_path,
                    )
                    shutil.copy2(cur_save_path, f'{sub_folder}/{line}-1.mp4')
                    shutil.copy2(cur_save_path, f'{sub_folder}/{line}-2.mp4')
                    shutil.copy2(cur_save_path, f'{sub_folder}/{line}-3.mp4')
                    shutil.copy2(cur_save_path, f'{sub_folder}/{line}-4.mp4')