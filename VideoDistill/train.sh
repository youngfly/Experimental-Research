CUDA_VISIBLE_DEVICES=2,3 torchrun --nproc_per_node=2 --master_port=29501 train.py \
--config_path configs/wan21_1.3b_dmd.yaml \
--logdir /data_vepfs_st_byy/yangyiran/checkpoint/distill_vbench/dmd \
--no_visualize \
--disable-wandb