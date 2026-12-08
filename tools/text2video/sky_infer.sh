echo T2V-loop-prompts
CUDA_VISIBLE_DEVICES=1 python skyreal_v2_df.py \
 --prompt  ./prompt.txt   \
 --model_path /home/yangyiran/model/CogVideoX-5b \
 --output_path /home/yangyiran/vis/wan2_1
