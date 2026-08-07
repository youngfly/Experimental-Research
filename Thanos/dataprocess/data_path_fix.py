import pandas as pd 

ROOT_META="/nas/yangyiran/data/travel/meta"


old_path_prefix = '/mnt/data/yangyiran/'  
new_path_prefix = '/nas/yangyiran/' 

# fix the data path is wrong problem
final_file_path =  ROOT_META + "/meta_clips_caption_cleaned.csv"
new_file_path = ROOT_META +  '/meta_clips_caption_cleaned_v100.csv'
f_df = pd.read_csv(final_file_path)
f_df['path'] = f_df['path'].str.replace(old_path_prefix, new_path_prefix) 
f_df.to_csv(new_file_path, index=False)
