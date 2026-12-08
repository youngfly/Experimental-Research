ROOT_VIDEO="/data_vepfs_st_byy/yangyiran/data/football"
ROOT_CLIPS="/data_vepfs_st_byy/yangyiran/data/football"
ROOT_META="/data_vepfs_st_byy/yangyiran/data/footmeta"

echo "1.1 Create a meta file from a video folder, This should output ${ROOT_META}/meta.csv"
python -m tools.datasets.convert video ${ROOT_VIDEO} --output ${ROOT_META}/meta.csv
echo "1.1 finish "

echo "1.2 Get video information and remove broken videos. This should output ${ROOT_META}/meta_info_fmin121.csv"
python -m tools.datasets.datautil ${ROOT_META}/meta.csv --info --fmin 121
echo "1.2 finish "


CUDA_VISIBLE_DEVICES=0,1 torchrun -m tools.scoring.optical_flow.inference ${ROOT_META}/meta_info_fmin121.csv

# CUDA_VISIBLE_DEVICES=0,1 torchrun --standalone --nproc_per_node 2 -m tools.scoring.optical_flow.inference ${ROOT_META}/meta_info_fmin121.csv