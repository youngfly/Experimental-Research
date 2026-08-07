export HF_ENDPOINT=https://hf-mirror.com
FAPTH="/data_vepfs_st_byy/yangyiran/code/videodisitll/vis_vbench/demo_o3_ep4"
GPU="1"
master_port="29525"
export MASTER_ADDR=localhost
OP="eva_results/demo_o3_ep4"
echo $FAPTH
echo $GPU

CUDA_VISIBLE_DEVICES=$GPU MASTER_PORT=$master_port vbench evaluate --videos_path "$FAPTH/subject_consistency" --dimension "dynamic_degree" --output_path $OP
CUDA_VISIBLE_DEVICES=$GPU MASTER_PORT=$master_port vbench evaluate --videos_path "$FAPTH/overall_consistency" --dimension "aesthetic_quality" --output_path $OP
CUDA_VISIBLE_DEVICES=$GPU MASTER_PORT=$master_port vbench evaluate --videos_path "$FAPTH/overall_consistency" --dimension "imaging_quality" --output_path $OP
CUDA_VISIBLE_DEVICES=$GPU MASTER_PORT=$master_port vbench evaluate --videos_path "$FAPTH/overall_consistency" --dimension "overall_consistency" --output_path $OP
CUDA_VISIBLE_DEVICES=$GPU MASTER_PORT=$master_port vbench evaluate --videos_path "$FAPTH/subject_consistency" --dimension "subject_consistency" --output_path $OP
CUDA_VISIBLE_DEVICES=$GPU MASTER_PORT=$master_port vbench evaluate  --videos_path "$FAPTH/scene" --dimension "background_consistency" --output_path $OP
CUDA_VISIBLE_DEVICES=$GPU MASTER_PORT=$master_port vbench evaluate --videos_path "$FAPTH/subject_consistency" --dimension "motion_smoothness" --output_path $OP



exit

CUDA_VISIBLE_DEVICES=$GPU vbench evaluate --videos_path "$FAPTH/appearance_style" --dimension "appearance_style"

CUDA_VISIBLE_DEVICES=$GPU vbench evaluate --videos_path "$FAPTH/object_class" --dimension "object_class"

CUDA_VISIBLE_DEVICES=$GPU vbench evaluate --videos_path "$FAPTH/multiple_objects" --dimension "multiple_objects"

CUDA_VISIBLE_DEVICES=$GPU vbench evaluate --videos_path "$FAPTH/color" --dimension "color"

CUDA_VISIBLE_DEVICES=$GPU vbench evaluate --videos_path "$FAPTH/spatial_relationship" --dimension "spatial_relationship"

CUDA_VISIBLE_DEVICES=$GPU vbench evaluate --videos_path "$FAPTH/scene" --dimension "scene"

CUDA_VISIBLE_DEVICES=$GPU vbench evaluate --videos_path "$FAPTH/human_action" --dimension "human_action"

CUDA_VISIBLE_DEVICES=$GPU vbench evaluate --videos_path "$FAPTH/temporal_flickering" --dimension "temporal_flickering"

CUDA_VISIBLE_DEVICES=$GPU vbench evaluate --videos_path "$FAPTH/temporal_style" --dimension "temporal_style"






