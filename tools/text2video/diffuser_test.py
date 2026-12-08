from diffusers import DiffusionPipeline
from diffusers import AudioLDMPipeline
from diffusers import TextToVideoSDPipeline
from diffusers import StableVideoDiffusionPipeline


import soundfile as sf
from diffusers import StableAudioPipeline
from diffusers.utils import export_to_video
from diffusers.utils import load_image, export_to_video
import scipy
import torch


def stable_diffusion():
    print("begin start the t2i")
    pipeline = DiffusionPipeline.from_pretrained("/mnt/data/yangyiran/model/stable-diffusion-v1-5",torch_dtype=torch.float16)
    pipeline.to("cuda")
    print(pipeline)
    imagedemo = pipeline("An image of a squirrel in chinese style").images[0]
    imagedemo.save("./gen/picture_gen/demo_picture.png")

def text_to_video_ms():
    print("begin start the t2v")
    pipe = TextToVideoSDPipeline.from_pretrained("/home/yangyiran/code/model/text-to-video-ms-1.7b", torch_dtype=torch.float16, variant="fp16")
    pipe.enable_model_cpu_offload()
    print(pipe)


    pos_prompt = "best quality, ultra-detailed, masterpiece, hires, connection, harmony, balance, texture, detail,realism, depth, perspective, composition, color,其他生成配置reflection, refraction, tone,light, snaaowscontrast, foreground, middle ground, background,naturalistic,figurative, representational,impressionistic,expressionistic,abstractinnovative, experimental, unique"
    sub_prompt = "best quality, ultra-detailed, masterpiece"

    height =256
    width =256
    num_frames = 30
    fps = 10
    gen_nums = 0


    # 打开文件
    with open('prompt_short.txt', 'r', encoding='utf-8') as file:
    # 逐行读取文件内容
        for line in file:
            prompt = line.replace('\n', '').replace('\r', '') +  sub_prompt
            video_frames = pipe(prompt, height, width, num_frames).frames[0]
            video_path = export_to_video(video_frames,output_video_path="./gen/video_gen/demo_video_{}.mp4".format(gen_nums), fps=fps)
            print(video_path)
            gen_nums = gen_nums+1
    # print(video_path)

def audioldm():
    print("begin start the t2a")
    repo_id = "/home/yangyiran/code/model/audioldm-s-full-v2"
    pipe = AudioLDMPipeline.from_pretrained(repo_id, torch_dtype=torch.float16)
    pipe = pipe.to("cuda")
    print(pipe)

    prompt = "Techno music with a strong, upbeat tempo and high melodic riffs"
    audio = pipe(prompt, num_inference_steps=10, audio_length_in_s=10.0).audios[0]

    # save the audio sample as a .wav file
    scipy.io.wavfile.write("./gen/audio_gen/techno.wav", rate=16000, data=audio)

def stable_video():
    pipe = StableVideoDiffusionPipeline.from_pretrained("/home/yangyiran/code/model/stable-video-diffusion-img2vid-xt", torch_dtype=torch.float16, variant="fp16")
    pipe.to("cuda")

    image = load_image("./rocket.png")
    image = image.resize((1024, 576))

    frames = pipe(image, num_frames=25, decode_chunk_size=8).frames[0]
    export_to_video(frames, "./gen/image_video_gen/generated.mp4", fps=7)

def stable_audio():
    pipe = StableAudioPipeline.from_pretrained("/home/yangyiran/code/model/stable-audio-open-1.0", torch_dtype=torch.float16)
    pipe = pipe.to("cuda")

    # define the prompts
    prompt = "The sound of music of beautiful day."
    negative_prompt = "Low quality."

    # set the seed for generator
    generator = torch.Generator("cuda").manual_seed(0)

    # run the generation
    audio = pipe(
            prompt,
         negative_prompt=negative_prompt,
         num_inference_steps=200,
        audio_end_in_s=10.0,
       num_waveforms_per_prompt=3,
       generator=generator,).audios

    output = audio[0].T.float().cpu().numpy()
    sf.write("./gen/audio_gen_sd/hammer.wav", output, pipe.vae.sampling_rate)


stable_diffusion()
text_to_video_ms()
audioldm()
stable_video()
stable_audio()
