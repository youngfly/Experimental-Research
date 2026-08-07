#!/usr/bin/env bash
# 可切换融合策略的训练入口示例。
#   --fusion_mode gated       : FusionModel3 姿态门控融合（默认，与 human_t2v.py 行为一致）
#   --fusion_mode deformable   : FusionModel2 可变形交叉注意力融合（现已可运行，纯 PyTorch 实现）
#
# 二选一修改下面的 --fusion_mode 即可在两种融合策略间自由切换。

CUDA_VISIBLE_DEVICES="0" python ./train_switchable.py \
  --task train \
  --fusion_mode gated \
  --train_architecture full \
  --dataset_path /home/yangyiran/data/human \
  --output_path /home/yangyiran/checkpoint/wan_human \
  --dit_path "/home/yangyiran/model/Wan2.1-T2V-1.3B/diffusion_pytorch_model.safetensors" \
  --pose_path "/home/yangyiran/model/posenet/pose_net.pth" \
  --steps_per_epoch 1000 \
  --max_epochs 2 \
  --learning_rate 1e-4 \
  --accumulate_grad_batches 1 \
  --use_gradient_checkpointing
