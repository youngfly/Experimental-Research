ROOT_VIDEO="/mnt/data/yangyiran/data/travel/video_audio_data_source"
ROOT_CLIPS="/mnt/data/yangyiran/data/travel/video_clip"
ROOT_META="/mnt/data/yangyiran/data/travel/meta"

cd ..
cd ..
cd Open-Sora
pwd

echo "Create a meta file from a video folder "
# 1.1 Create a meta file from a video folder. This should output ${ROOT_META}/meta.csv
python -m tools.datasets.convert video ${ROOT_VIDEO} --output ${ROOT_META}/meta.csv
echo "1.1 finish "

echo "Get video information and remove broken videos "
# 1.2 Get video information and remove broken videos. This should output ${ROOT_META}/meta_info_fmin1.csv
python -m tools.datasets.datautil ${ROOT_META}/meta.csv --info --fmin 1
echo "1.2 finish "



echo "Detect scenes"
# 2.1 Detect scenes. This should output ${ROOT_META}/meta_info_fmin1_timestamp.csv
python -m tools.scene_cut.scene_detect ${ROOT_META}/meta_info_fmin1.csv
echo "2.1 finish "

echo "Cut video into clips based on scenes"
# 2.2 Cut video into clips based on scenes. This should produce video clips under ${ROOT_CLIPS}
python -m tools.scene_cut.cut ${ROOT_META}/meta_info_fmin1_timestamp.csv --save_dir ${ROOT_CLIPS}
echo "2.2 finish"

echo "Create a meta file for video clips"
# 2.3 Create a meta file for video clips. This should output ${ROOT_META}/meta_clips.csv
python -m tools.datasets.convert video ${ROOT_CLIPS} --output ${ROOT_META}/meta_clips.csv
echo "2.3 finish"

echo "Get clips information and remove broken ones"
# 2.4 Get clips information and remove broken ones. This should output ${ROOT_META}/meta_clips_info_fmin1.csv
python -m tools.datasets.datautil ${ROOT_META}/meta_clips.csv --info --fmin 1
echo "2.4 finish"



echo "Predict aesthetic scores"
# 3.1 Predict aesthetic scores. This should output ${ROOT_META}/meta_clips_info_fmin1_aes.csv
torchrun --nproc_per_node 2 -m tools.scoring.aesthetic.inference \
  ${ROOT_META}/meta_clips_info_fmin1.csv \
  --bs 1024 \
  --num_workers 16
echo "3.1 finish"

echo "Filter by aesthetic scores"
# 3.2 Filter by aesthetic scores. This should output ${ROOT_META}/meta_clips_info_fmin1_aes_aesmin5.csv
python -m tools.datasets.datautil ${ROOT_META}/meta_clips_info_fmin1_aes.csv --aesmin 5
echo "3.2 finish"


echo "Generate caption"
# 4.1 Generate caption. This should output ${ROOT_META}/meta_clips_info_fmin1_aes_aesmin5_caption_part*.csv
torchrun --nproc_per_node 2 --standalone -m tools.caption.caption_llava \
  ${ROOT_META}/meta_clips_info_fmin1_aes_aesmin5.0.csv \
  --bs 1\
  --dp-size 2 \
  --tp-size 1 \
  --model-path /home/yangyiran/code/model/llava-v1.6-mistral-7b \
  --prompt video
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

exit
# 4.4 Optionally generate tags (e.g., objects) based on the captions. This should output your_output_prefix_{key}.csv
torchrun --nproc_per_node 8 --standalone -m tools.caption.caption_llama3 ${ROOT_META}/meta_clips_caption_cleaned.csv --key objects --output_prefix your_output_prefix

# scoing computing choose you like
# aesthetic scoring
torchrun --standalone --nproc_per_node 8 -m tools.scoring.aesthetic.inference DATA.csv
# merge
python -m tools.datasets.datautil meta_caption_processed_part*.csv --output meta_caption_processed_aes.csv
# filter the dataset by aesthetic score output: DATA_aesmin_0.5.csv
python -m tools.datasets.datautil meta_caption_processed_aes.csv --aesmin 0.5

# matching scoring
torchrun --standalone --nproc_per_node 8 -m tools.scoring.matching.inference DATA.csv
# sort the dataset by clip score output: DATA_sort.csv
python -m tools.datasets.datautil DATA.csv --sort clip_score
# filter the dataset by clip score output: DATA_matchmin_0.5.csv
python -m tools.datasets.datautil DATA.csv --matchmin 0.5

# optical flow scoring
torchrun --standalone --nproc_per_node 8 -m tools.scoring.optical_flow.inference DATA.csv

# camera motion
python -m tools.caption.camera_motion_detect DATA.csv