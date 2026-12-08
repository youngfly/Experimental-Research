export HF_ENDPOINT=https://hf-mirror.com
FAPTH="/data_vepfs_st_byy/yangyiran/data/football" 
export MASTER_PORT=29527

CUDA_VISIBLE_DEVICES=7 python evaluate.py \
    --dimension dynamic_degree\
    --videos_path $FAPTH \
    --mode=custom_input