set -xe

export NCCL_IB_DISABLE=1 
export NCCL_DEBUG=INFO 
export NCCL_P2P_DISABLE=1

CUDA_VISIBLE_DEVICES=1 python test.py \
    --init_from_pretrained_2d=/home/yangyiran/model/text-to-video-ms-1.7b \
    --ckpt_resume_dir=/home/yangyiran/model/text-to-video-ms-1.7b \
    --prompt_file=/home/yangyiran/data/sjt/prompts.txt \
    --prompt_suffix="." \
    --save_img_dir=/home/yangyiran/vis/cog_demo


