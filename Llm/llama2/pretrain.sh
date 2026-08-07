#!/bin/bash

export SWANLAB_MODE="disabled"

# --- 1. 基础环境配置 ---
# 建议指定 Python 脚本的文件名（假设你的脚本叫 train.py）
TRAIN_SCRIPT="pretrain.py"

# --- 2. 训练参数设置 ---
OUT_DIR="/data_vepfs_st_byy/yangyiran/checkpoint/llama2_0.08B_2e4_n2"
EPOCHS=10
BATCH_SIZE=512
LEARNING_RATE="2e-4"
DEVICE="cuda"
DTYPE="bfloat16"

# 数据与加载
DATA_PATH="/data_vepfs_st_byy/yangyiran/data/text_pretrain/seq_monkey_datawhale.jsonl"
NUM_WORKERS=8

# 优化器参数
ACC_STEPS=8
GRAD_CLIP="1.0"
WARMUP_ITERS=0

# 日志与保存
LOG_INTERVAL=100
SAVE_INTERVAL=1000

# 设备与实验跟踪
GPUS="0,1,2,3,4,5,6,7"
BASE_TOKENIZER="/data_vepfs_st_byy/yangyiran/data/text_pretrain/tokenizer_k2"
USE_SWANLAB=true  # 设置为 true 则开启 swanlab 跟踪

# --- 3. 构造运行命令 ---
# 注意：对于 store_true 类型的参数（如 --use_swanlab），需要特殊处理
CMD="python $TRAIN_SCRIPT \
    --out_dir $OUT_DIR \
    --epochs $EPOCHS \
    --batch_size $BATCH_SIZE \
    --learning_rate $LEARNING_RATE \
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
    --base_tokenizer $BASE_TOKENIZER
    
    "

# 如果 USE_SWANLAB 为 true，则添加该标志位
if [ "$USE_SWANLAB" = true ]; then
    CMD="$CMD --use_swanlab"
fi

# --- 4. 执行命令 ---
echo "---------------------------------------"
echo "Starting Training with the following command:"
echo "$CMD"
echo "---------------------------------------"

# 指定可见的 GPU 设备（对应参数中的 gpus）
export CUDA_VISIBLE_DEVICES=$GPUS

# 执行
eval $CMD