#!/bin/bash

# --- 1. 脚本与环境配置 ---
# 假设你的 Python 训练代码文件名为 train.py
PY_SCRIPT="sft.py"

# --- 2. 基础训练参数配置 ---
OUT_DIR="/data_vepfs_st_byy/yangyiran/checkpoint/llama2_0.08B_sft_ep1_2e4"
EPOCHS=5
BATCH_SIZE=512
LR="2e-4"
DTYPE="bfloat16"
DEVICE="cuda"


# --- 3. 数据与性能参数 ---
DATA_PATH="/data_vepfs_st_byy/yangyiran/data/text_sft/BelleGroup_sft.jsonl"
NUM_WORKERS=8
ACC_STEPS=8
GRAD_CLIP="1.0"
WARMUP_ITERS=0

# --- 4. 日志与保存设置 ---
LOG_INTERVAL=100
SAVE_INTERVAL=1000

# --- 5. 多卡与实验跟踪设置 ---
GPUS="0,1,2,3,4,5,6,7"
BASE_CKPT="/data_vepfs_st_byy/yangyiran/checkpoint/llama2_0.08B_2e4_n2/pretrain_epoch1_1024_18_6144.pth"
BASE_TOKENIZER="/data_vepfs_st_byy/yangyiran/data/text_pretrain/tokenizer_k2"
# 如果想使用 SwanLab，请将下面的变量改为 true
USE_SWANLAB=false

# --- 6. 构造命令 ---
# 设置 CUDA 可见设备，确保程序只使用你指定的 GPU
export CUDA_VISIBLE_DEVICES=$GPUS

CMD="python $PY_SCRIPT \
    --out_dir $OUT_DIR \
    --epochs $EPOCHS \
    --batch_size $BATCH_SIZE \
    --learning_rate $LR \
    --device $DEVICE \
    --dtype $DTYPE \
    --num_workers $NUM_WORKERS \
    --data_path $DATA_PATH \
    --accumulation_steps $ACC_STEPS \
    --grad_clip $GRAD_CLIP \
    --warmup_iters $WARMUP_ITERS \
    --log_interval $LOG_INTERVAL \
    --save_interval $SAVE_INTERVAL \
    --gpus $GPUS \
    --base_ckpt $BASE_CKPT \
    --base_tokenizer $BASE_TOKENIZER
    " 


# 处理 store_true 类型的布尔开关
if [ "$USE_SWANLAB" = true ]; then
    CMD="$CMD --use_swanlab"
fi

# --- 7. 打印并执行 ---
echo "==========================================="
echo "Starting Tiny-LLM SFT Training..."
echo "Command: $CMD"
echo "Using GPUs: $CUDA_VISIBLE_DEVICES"
echo "==========================================="

# 执行训练命令
eval $CMD