import torch
from diffusers.utils import load_image
from diffusers import FluxControlNetPipeline, FluxControlNetModel

base_model = 'black-forest-labs/FLUX.1-dev'
controlnet_model = 'InstantX/FLUX.1-dev-Controlnet-Union'

controlnet = FluxControlNetModel.from_pretrained(controlnet_model, torch_dtype=torch.bfloat16)
pipe = FluxControlNetPipeline.from_pretrained(base_model, controlnet=controlnet, torch_dtype=torch.bfloat16)
pipe.to("cuda")


def canny():
    control_image_canny = load_image("https://huggingface.co/InstantX/FLUX.1-dev-Controlnet-Union-alpha/resolve/main/images/canny.jpg")
    controlnet_conditioning_scale = 0.5
    control_mode = 0

    width, height = control_image_canny.size

    prompt = 'A bohemian-style female travel blogger with sun-kissed skin and messy beach waves.'

    image = pipe(
        prompt, 
        control_image=control_image_canny,
        control_mode=control_mode,
        width=width,
        height=height,
        controlnet_conditioning_scale=controlnet_conditioning_scale,
        num_inference_steps=24, 
        guidance_scale=3.5,
    ).images[0]
    image.save("image_canny.jpg")

def pose():
    control_image_pose = load_image("https://huggingface.co/InstantX/FLUX.1-dev-Controlnet-Union-alpha/resolve/main/images/canny.jpg")
    control_mode = 4

    width, height = 1024, 1024
    prompt = 'A human is running'
    image = pipe(
        prompt, 
        control_image=control_image_pose,
        control_mode=control_mode,
        width=width,
        height=height,
        controlnet_conditioning_scale=0.4,
        num_inference_steps=24, 
        guidance_scale=3.5,
        generator=torch.manual_seed(42),
    ).images[0]
    image.save("image_pose.jpg")

pose()

