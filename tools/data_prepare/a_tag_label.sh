# all
ROOT_VIDEO="/home/yangyiran/data/xhc/videos"
ROOT_CLIPS="/home/yangyiran/data/xhc/clips"
ROOT_META="/home/yangyiran/data/xhc/meta"



echo "1.1 Create a meta file from a video folder, This should output ${ROOT_META}/meta.csv"
python -m tools.datasets.convert video ${ROOT_VIDEO} --output ${ROOT_META}/meta.csv
echo "1.1 finish "

echo "1.2 Get video information and remove broken videos. This should output ${ROOT_META}/meta_info_fmin1.csv"
python -m tools.datasets.datautil ${ROOT_META}/meta.csv --info --fmin 1
echo "1.2 finish "

echo "*************************************detect the scences and split***********************************************"
echo "Detect scenes. This should output ${ROOT_META}/meta_info_fmin1_timestamp.csv"
python -m tools.scene_cut.scene_detect ${ROOT_META}/meta_info_fmin1.csv
echo "2.1 finish "

echo "2.2 Cut video into clips based on scenes. This should produce video clips under ${ROOT_CLIPS}"
python -m tools.scene_cut.cut ${ROOT_META}/meta_info_fmin1_timestamp.csv --save_dir ${ROOT_CLIPS}
echo "2.2 finish"

echo "2.3 Create a meta file for video clips. This should output ${ROOT_META}/meta_clips.csv"
python -m tools.datasets.convert video ${ROOT_CLIPS} --output ${ROOT_META}/meta_clips.csv
echo "2.3 finish"

echo "2.4 Get clips information and remove broken ones. This should output ${ROOT_META}/meta_clips_info_fmin1.csv"
python -m tools.datasets.datautil ${ROOT_META}/meta_clips.csv --info --fmin 101
echo "2.4 finish"


echo "*****************************************make the caption base different model************************************"
echo "4.1 Generate llava caption. This should output ${ROOT_META}/meta_clips_info_fmin1_aes_aesmin5_caption_part*.csv"
CUDA_VISIBLE_DEVICES=0,1 torchrun --nproc_per_node 2 --standalone -m tools.caption.caption_llava \
  ${ROOT_META}/meta_clips_info_fmin101.csv \
  --bs 1\
  --dp-size 2 \
  --tp-size 1 \
  --model-path /home/yangyiran/model/llava-v1.6-mistral-7b \
  --prompt video
echo "4.1 finish"

echo "4.2 Merge caption results. This should output ${ROOT_META}/meta_clips_caption.csv"
python -m tools.datasets.datautil ${ROOT_META}/meta_clips_info_fmin101_caption_part*.csv --output ${ROOT_META}/meta_clips_caption.csv
echo "4.2 finish"

echo "4.3 Clean caption. This should output ${ROOT_META}/meta_clips_caption_cleaned.csv"
python -m tools.datasets.datautil \
  ${ROOT_META}/meta_clips_caption.csv \
  --clean-caption \
  --refine-llm-caption \
  --remove-empty-caption \
  --output ${ROOT_META}/meta_clips_caption_cleaned.csv
echo "4.3 finish"

exit



CUDA_VISIBLE_DEVICES=2,3,4,5,6 torchrun --nproc_per_node 5 --standalone -m tools.caption.caption_llama3 \
      ${ROOT_META}/final2.csv \
      --key obejcts \
      --output_prefix ${ROOT_META}/ \
      --model-id /root/yangyiran/model/Meta-Llama-3-8B-Instruct
exit

CUDA_VISIBLE_DEVICES=2 torchrun --nproc_per_node 1 --standalone -m tools.caption.translation_llama3 \
      ${ROOT_META}/f_actions.csv \
      --key translate \
      --output_prefix ${ROOT_META}/f \
      --model-id /root/yangyiran/model/Meta-Llama-3-8B-Instruct
exit


python /root/yangyiran/code/yyr_tools/video/merge_csv.py
exit




python -m tools.caption.camera_motion_detect ${ROOT_META}/meta_info_fmin1.csv
exit

# for Name in camera-movement person environment food animals
for Name in all camera-movement person environment food animals
do
    echo "*****************************${Name}**********************************************"
    CUDA_VISIBLE_DEVICES=2 torchrun --nproc_per_node 1 --standalone -m tools.caption.caption_llava \
      ${ROOT_META}/meta_info_fmin1.csv \
      --bs 1\
      --dp-size 1 \
      --tp-size 1 \
      --model-path /root/yangyiran/model/llava-v1.6-mistral-7b \
      --prompt video-mini-${Name} \
      --num-frames 1
    python -m tools.datasets.datautil ${ROOT_META}/meta_info_fmin1_caption_part*.csv --output ${ROOT_META}/meta_clips_caption.csv
    python -m tools.datasets.datautil \
      ${ROOT_META}/meta_clips_caption.csv \
      --clean-caption \
      --refine-llm-caption \
      --remove-empty-caption \
      --output ${ROOT_META}/meta_clips_caption_cleaned.csv


    mkdir ${ROOT_META}/${Name}
    mv ${ROOT_META}/meta_clips_caption_cleaned.csv ${ROOT_META}/${Name}/
done



