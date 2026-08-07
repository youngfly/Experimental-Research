# !/bin/bash

LOCAL_DIR="/data_vepfs_st_byy/yangyiran/data/text2/pt"  # <--- 想换目录时，直接修改双引号里的路径即可
DATASET_NAME="BAAI/IndustryCorpus2"

echo "📂 当前指定的数据下载根目录为: ${LOCAL_DIR}"
echo "----------------------------------------"

modelscope download --dataset "${DATASET_NAME}" --include 'film_entertainment/chinese/high*' --local_dir "${LOCAL_DIR}" 


# ---- 模块：accommodation_catering_hotel (住宿餐饮酒店) ----
echo "🚀 开始下载 ${DATASET_NAME} (accommodation_catering_hotel/chinese)..."
modelscope download --dataset "${DATASET_NAME}" --include 'accommodation_catering_hotel/chinese/high*' --local_dir "${LOCAL_DIR}"
echo "----------------------------------------"

# ---- 模块：aerospace (航空航天) ----
echo "🚀 开始下载 ${DATASET_NAME} (aerospace/chinese)..."
modelscope download --dataset "${DATASET_NAME}" --include 'aerospace/chinese/high*' --local_dir "${LOCAL_DIR}"
echo "----------------------------------------"

# ---- 模块：agriculture_forestry_animal_husbandry_fishery (农林牧渔) ----
echo "🚀 开始下载 ${DATASET_NAME} (agriculture_forestry_animal_husbandry_fishery/chinese)..."
modelscope download --dataset "${DATASET_NAME}" --include 'agriculture_forestry_animal_husbandry_fishery/chinese/high*' --local_dir "${LOCAL_DIR}"
echo "----------------------------------------"

# ---- 模块：artificial_intelligence_machine_learning (人工智能与机器学习) ----
echo "🚀 开始下载 ${DATASET_NAME} (artificial_intelligence_machine_learning/chinese)..."
modelscope download --dataset "${DATASET_NAME}" --include 'artificial_intelligence_machine_learning/chinese/high*' --local_dir "${LOCAL_DIR}"
echo "----------------------------------------"

# ---- 模块：automobile (汽车) ----
echo "🚀 开始下载 ${DATASET_NAME} (automobile/chinese)..."
modelscope download --dataset "${DATASET_NAME}" --include 'automobile/chinese/high*' --local_dir "${LOCAL_DIR}"
echo "----------------------------------------"

# ---- 模块：biomedicine (生物医药) ----
echo "🚀 开始下载 ${DATASET_NAME} (biomedicine/chinese)..."
modelscope download --dataset "${DATASET_NAME}" --include 'biomedicine/chinese/high*' --local_dir "${LOCAL_DIR}"
echo "----------------------------------------"

# ---- 模块：computer_communication (计算机通信) ----
echo "🚀 开始下载 ${DATASET_NAME} (computer_communication/chinese)..."
modelscope download --dataset "${DATASET_NAME}" --include 'computer_communication/chinese/high*' --local_dir "${LOCAL_DIR}"
echo "----------------------------------------"

# ---- 模块：computer_programming_code (计算机编程代码) ----
echo "🚀 开始下载 ${DATASET_NAME} (computer_programming_code/chinese)..."
modelscope download --dataset "${DATASET_NAME}" --include 'computer_programming_code/chinese/high*' --local_dir "${LOCAL_DIR}"
echo "----------------------------------------"

# ---- 模块：current_affairs_government_administration (时政政务) ----
echo "🚀 开始下载 ${DATASET_NAME} (current_affairs_government_administration/chinese)..."
modelscope download --dataset "${DATASET_NAME}" --include 'current_affairs_government_administration/chinese/high*' --local_dir "${LOCAL_DIR}"
echo "----------------------------------------"

# ---- 模块：electric_power_energy (电力能源) ----
echo "🚀 开始下载 ${DATASET_NAME} (electric_power_energy/chinese)..."
modelscope download --dataset "${DATASET_NAME}" --include 'electric_power_energy/chinese/high*' --local_dir "${LOCAL_DIR}"
echo "----------------------------------------"

# ---- 模块：film_entertainment (影视娱乐) ----
echo "🚀 开始下载 ${DATASET_NAME} (film_entertainment/chinese)..."
modelscope download --dataset "${DATASET_NAME}" --include 'film_entertainment/chinese/high*' --local_dir "${LOCAL_DIR}"
echo "----------------------------------------"

# ---- 模块：finance_economics (金融经济) ----
echo "🚀 开始下载 ${DATASET_NAME} (finance_economics/chinese)..."
modelscope download --dataset "${DATASET_NAME}" --include 'finance_economics/chinese/high*' --local_dir "${LOCAL_DIR}"
echo "----------------------------------------"

# ---- 模块：fire_safety_food_safety (消防安全与食品安全) ----
echo "🚀 开始下载 ${DATASET_NAME} (fire_safety_food_safety/chinese)..."
modelscope download --dataset "${DATASET_NAME}" --include 'fire_safety_food_safety/chinese/high*' --local_dir "${LOCAL_DIR}"
echo "----------------------------------------"

# ---- 模块：game (游戏) ----
echo "🚀 开始下载 ${DATASET_NAME} (game/chinese)..."
modelscope download --dataset "${DATASET_NAME}" --include 'game/chinese/high*' --local_dir "${LOCAL_DIR}"
echo "----------------------------------------"

# ---- 模块：law_judiciary (法律司法) ----
echo "🚀 开始下载 ${DATASET_NAME} (law_judiciary/chinese)..."
modelscope download --dataset "${DATASET_NAME}" --include 'law_judiciary/chinese/high*' --local_dir "${LOCAL_DIR}"
echo "----------------------------------------"

# ---- 模块：literature_emotion (文学情感) ----
echo "🚀 开始下载 ${DATASET_NAME} (literature_emotion/chinese)..."
modelscope download --dataset "${DATASET_NAME}" --include 'literature_emotion/chinese/high*' --local_dir "${LOCAL_DIR}"
echo "----------------------------------------"

# ---- 模块：mathematics_statistics (数学统计) ----
echo "🚀 开始下载 ${DATASET_NAME} (mathematics_statistics/chinese)..."
modelscope download --dataset "${DATASET_NAME}" --include 'mathematics_statistics/chinese/high*' --local_dir "${LOCAL_DIR}"
echo "----------------------------------------"

# ---- 模块：medicine_health_psychology_traditional_chinese_medicine (医药健康心理与中医) ----
echo "🚀 开始下载 ${DATASET_NAME} (medicine_health_psychology_traditional_chinese_medicine/chinese)..."
modelscope download --dataset "${DATASET_NAME}" --include 'medicine_health_psychology_traditional_chinese_medicine/chinese/high*' --local_dir "${LOCAL_DIR}"
echo "----------------------------------------"

# ---- 模块：mining (采矿业) ----
echo "🚀 开始下载 ${DATASET_NAME} (mining/chinese)..."
modelscope download --dataset "${DATASET_NAME}" --include 'mining/chinese/high*' --local_dir "${LOCAL_DIR}"
echo "----------------------------------------"

# ---- 模块：news_media (新闻媒体) ----
echo "🚀 开始下载 ${DATASET_NAME} (news_media/chinese)..."
modelscope download --dataset "${DATASET_NAME}" --include 'news_media/chinese/high*' --local_dir "${LOCAL_DIR}"
echo "----------------------------------------"

# ---- 模块：other_information_services_information_security (其他信息服务与信息安全) ----
echo "🚀 开始下载 ${DATASET_NAME} (other_information_services_information_security/chinese)..."
modelscope download --dataset "${DATASET_NAME}" --include 'other_information_services_information_security/chinese/high*' --local_dir "${LOCAL_DIR}"
echo "----------------------------------------"

# ---- 模块：other_manufacturing (其他制造业) ----
echo "🚀 开始下载 ${DATASET_NAME} (other_manufacturing/chinese)..."
modelscope download --dataset "${DATASET_NAME}" --include 'other_manufacturing/chinese/high*' --local_dir "${LOCAL_DIR}"
echo "----------------------------------------"

# ---- 模块：petrochemical (石油化工) ----
echo "🚀 开始下载 ${DATASET_NAME} (petrochemical/chinese)..."
modelscope download --dataset "${DATASET_NAME}" --include 'petrochemical/chinese/high*' --local_dir "${LOCAL_DIR}"
echo "----------------------------------------"

# ---- 模块：real_estate_construction (房地产与建筑) ----
echo "🚀 开始下载 ${DATASET_NAME} (real_estate_construction/chinese)..."
modelscope download --dataset "${DATASET_NAME}" --include 'real_estate_construction/chinese/high*' --local_dir "${LOCAL_DIR}"
echo "----------------------------------------"



LOCAL_DIR="/data_vepfs_st_byy/yangyiran/data/text2/dpo"  # <--- 想换目录时，直接修改双引号里的路径即可
DATASET_NAME="BAAI/Infinity-Preference"

echo "🚀 开始下载 ${DATASET_NAME}"
modelscope download --dataset "${DATASET_NAME}"  --local_dir "${LOCAL_DIR}"
echo "----------------------------------------"


LOCAL_DIR="/data_vepfs_st_byy/yangyiran/data/text2/sft"  # <--- 想换目录时，直接修改双引号里的路径即可
DATASET_NAME="BAAI/Infinity-Instruct"

echo "🚀 开始下载 ${DATASET_NAME}"
modelscope download --dataset "${DATASET_NAME}"  --local_dir "${LOCAL_DIR}"
echo "----------------------------------------"
