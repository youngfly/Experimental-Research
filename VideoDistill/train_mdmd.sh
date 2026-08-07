CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --nproc_per_node=4 --master_port=29505 train_mdmd.py \
--config_path configs/wan21_1.3b_dmd.yaml \
--logdir /data_vepfs_st_byy/yangyiran/checkpoint/distill_vbench/demo_f4_weight \
--no_visualize \
--disable-wandb