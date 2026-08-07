ROOT_VIDEO="/mnt/data/yangyiran/data/travel/video_audio_data_source"
ROOT_CLIPS="/mnt/data/yangyiran/data/travel/video_clip"
ROOT_META="/mnt/data/yangyiran/data/travel/meta"

cd ..
cd ..
cd Open-Sora
pwd

echo "Predict aesthetic scores"
# 3.1 Predict aesthetic scores. This should output ${ROOT_META}/meta_clips_info_fmin1_aes.csv
CUDA_VISIBLE_DEVICES=1 torchrun --nproc_per_node 1 -m tools.scoring.aesthetic.inference \
  ${ROOT_META}/meta_clips_info_fmin1.csv \
  --bs 512 \
  --num_workers 16
echo "3.1 finish"

echo "Filter by aesthetic scores"


# 3.2 Filter by aesthetic scores. This should output ${ROOT_META}/meta_clips_info_fmin1_aes_aesmin5.csv
python -m tools.datasets.datautil ${ROOT_META}/meta_clips_info_fmin1_aes.csv --aesmin 5
echo "3.2 finish"


echo "Generate caption"
# 4.1 Generate caption. This should output ${ROOT_META}/meta_clips_info_fmin1_aes_aesmin5_caption_part*.csv
CUDA_VISIBLE_DEVICES=1 torchrun --nproc_per_node 1 --standalone -m tools.caption.caption_llava \
  ${ROOT_META}/meta_clips_info_fmin1_aes_aesmin5.0.csv \
  --bs 1\
  --dp-size 1 \
  --tp-size 1 \
  --model-path /home/yangyiran/code/model/llava-v1.6-mistral-7b \
  --prompt video
echo "4.1 finish"
echo "4.1 finish"


echo "Merge caption results"
# 4.2 Merge caption results. This should output ${ROOT_META}/meta_clips_caption.csv
python -m tools.datasets.datautil ${ROOT_META}/meta_clips_info_fmin1_aes_aesmin5.0_caption_part*.csv --output ${ROOT_META}/meta_clips_caption.csv
echo "4.2 finish"

echo "Clean caption"
# 4.3 Clean caption. This should output ${ROOT_META}/meta_clips_caption_cleaned.csv
python -m tools.datasets.datautil \
  ${ROOT_META}/meta_clips_caption.csv \
  --clean-caption \
  --refine-llm-caption \
  --remove-empty-caption \
  --output ${ROOT_META}/meta_clips_caption_cleaned.csv
echo "4.3 finish"