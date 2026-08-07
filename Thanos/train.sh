set -xe

export NCCL_IB_DISABLE=1 
export NCCL_DEBUG=INFO 
export NCCL_P2P_DISABLE=1

echo "NODE_RANK: $RANK"
echo "GPU_NUM: $GPU_NUM"
echo "WORLD_SIZE: $WORLD_SIZE"
echo "MASTER_ADDR: $MASTER_ADDR"
echo "MASTER_PORT: $MASTER_PORT"

# multi-gpus
# echo "begin to train the model"
# $CONDA run -n diffusers \
CUDA_VISIBLE_DEVICES=2,3,4,5,6,7 accelerate launch --multi_gpu --num_processes=6 --num_machines=1 \
    train.py \
    --init_from_pretrained_2d=/root/yangyiran/code/model/ \
    --dataloader_num_workers=2 \
    --resolution=256 \
    --train_batch_size=4 \
    --max_train_steps=1000000 \
    --gradient_accumulation_steps=2 \
    --resume_from_checkpoint=latest \
    --checkpointing_steps=500 \
    --dataset_file /nas/yangyiran/data/travel/json_file/data_v100.json \
    --log_file logs/log2024_10_10.txt \
    --output_dir=/nas/yangyiran/checkpoint/thanos4

#debug
# CUDA_VISIBLE_DEVICES=4 python train.py \
#     --init_from_pretrained_2d=/root/yangyiran/code/model/ \
#     --dataloader_num_workers=2 \
#     --resolution=256 \
#     --train_batch_size=4 \
#     --max_train_steps=1000000 \
#     --gradient_accumulation_steps=2 \
#     --resume_from_checkpoint=latest \
#     --checkpointing_steps=5000 \
#     --dataset_file /nas/yangyiran/data/travel/json_file/data_v100.json \
#     --log_file logs/log2024_9_14.txt \
#     --output_dir=/nas/yangyiran/checkpoint/thanos

# python -u test.py > log.txt 2>&1 & 

