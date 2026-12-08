echo T2V-loop-prompts
CUDA_VISIBLE_DEVICES=1 python hunyuan.py \
 --prompt  ./prompt.txt   \
 --generate_type t2v \
 --model_path /home/yangyiran/model/CogVideoX-5b \
 --output_path /home/yangyiran/vis/hunyuan


# echo I2V-loop-prompts
# CUDA_VISIBLE_DEVICES=1 python wan.py \
#  --prompt  ./prompt.txt   \
#  --generate_type i2v \
#  --model_path /home/yangyiran/model/CogVideoX-5b \
#  --output_path /home/yangyiran/vis/wan2_1