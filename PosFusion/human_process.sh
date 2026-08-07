CUDA_VISIBLE_DEVICES="0" python ./human_t2v.py \
  --task data_process \
  --dataset_path /home/yangyiran/data/human \
  --output_path /home/yangyiran/checkpoint/wan_human \
  --text_encoder_path "/home/yangyiran/model/Wan2.1-T2V-1.3B/models_t5_umt5-xxl-enc-bf16.pth" \
  --vae_path "/home/yangyiran/model/Wan2.1-T2V-1.3B/Wan2.1_VAE.pth" \
  --tiled \
  --num_frames 81 \
  --height 480 \
  --width 832