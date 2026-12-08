# all
ROOT_VIDEO="/home/yangyiran/data/sjt/Video"
ROOT_META="/home/yangyiran/data/sjt/meta"



echo "1.1 Create a meta file from a video folder, This should output ${ROOT_META}/meta.csv"
python -m tools.datasets.convert video ${ROOT_VIDEO} --output ${ROOT_META}/meta.csv
echo "1.1 finish "

echo "1.2 Get video information and remove broken videos. This should output ${ROOT_META}/meta_info_fmin1.csv"
python -m tools.datasets.datautil ${ROOT_META}/meta.csv --info --fmin 1
echo "1.2 finish "