ROOT_VIDEO="/data_vepfs_st_byy/yangyiran/data/datasets/all"
ROOT_CLIPS="/data_vepfs_st_byy/yangyiran/data/datasets/all3_1.0"
ROOT_META="/data_vepfs_st_byy/yangyiran/data/datasets/all3_meta"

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
python -m tools.datasets.datautil ${ROOT_META}/meta_clips.csv --info --fmin 121
echo "2.4 finish"