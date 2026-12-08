# echo T2V Vbench
# CUDA_VISIBLE_DEVICES=1 python cogvideo_vbench.py \
#  --prompt  /home/yangyiran/code/VBench/prompts/all_dimension.txt  \
#  --model_path /home/yangyiran/model/CogVideoX-5b \
#  --output_path /home/yangyiran/code/yyr_tools/diffusers_inference/vbench

# echo T2V-1.5-loop-prompts
# CUDA_VISIBLE_DEVICES=1 python cogvideo_1.5.py \
#  --prompt  ./test1.txt  \
#  --model_path /home/yangyiran/model/CogVideoX1.5-5B \
#  --output_path /home/yangyiran/code/yyr_tools/diffusers_inference/b5_1.5

echo T2V-loop-prompts
CUDA_VISIBLE_DEVICES=1 python cogvideo.py \
 --prompt  /home/yangyiran/code/yyr_tools/diffusers_inference/prompts/prompt.txt  \
 --model_path /home/yangyiran/model/CogVideoX-5b \
 --output_path /home/yangyiran/vis/cog_demo


# echo I2V-loop-prompts 
# CUDA_VISIBLE_DEVICES=1 python cogvideo.py \
#     --prompt ./prompt.txt \
#     --generate_type i2v \
#     --model_path /home/yangyiran/model/CogVideoX-5b-I2V \
#     --image_or_video_path /home/yangyiran/data/A_demo/lxh.jpg \
#     --output_path /home/yangyiran/code/yyr_tools/diffusers_inference/b5_i2v

# echo I2V-loop-images
# CUDA_VISIBLE_DEVICES=1 python cogvideo.py \
#     --prompt "Woolly curls appear on the head" \
#     --generate_type i2v \
#     --model_path /home/yangyiran/model/CogVideoX-5b-I2V \
#     --image_or_video_path /home/yangyiran/code/yyr_tools/diffusers_inference/image.txt \
#     --guide_mode image\
#     --output_path /home/yangyiran/code/yyr_tools/diffusers_inference/b5_i2v