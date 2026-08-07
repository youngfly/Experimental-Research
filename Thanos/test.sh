set -xe

export NCCL_IB_DISABLE=1 
export NCCL_DEBUG=INFO 
export NCCL_P2P_DISABLE=1

echo "NODE_RANK: $RANK"
echo "GPU_NUM: $GPU_NUM"
echo "WORLD_SIZE: $WORLD_SIZE"
echo "MASTER_ADDR: $MASTER_ADDR"
echo "MASTER_PORT: $MASTER_PORT"

# # echo "begin to inference"
# accelerate launch --multi_gpu --num_processes=8 --num_machines=1 \
#     test.py \
#     --init_from_pretrained_2d=/root/yangyiran/code/model/ \
#     --resume_from_checkpoint=checkpoint-52500 \
#     --ckpt_resume_dir=/nas/yangyiran/checkpoint/thanos \
#     --prompt_file=./prompts.txt \
#     --prompt_suffix=", 卡通表情, 纯色背景" \
#     --save_img_dir=./vis/demo1/
 
# debug
CUDA_VISIBLE_DEVICES=0 python test.py \
    --init_from_pretrained_2d=/root/yangyiran/code/model/ \
    --resume_from_checkpoint=checkpoint-52500 \
    --ckpt_resume_dir=/nas/yangyiran/checkpoint/thanos \
    --prompt_file=./prompts.txt \
    --prompt_suffix="." \
    --save_img_dir=./vis/demo1/



