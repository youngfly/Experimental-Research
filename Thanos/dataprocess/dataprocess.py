import pandas as pd
from moviepy.editor import AudioFileClip, VideoFileClip
import ast 
import json

# 时间转换函数，将字符串数据代表时间转化为具体的第几秒
def time_to_seconds(time_str):  
    # 分割时间字符串  
    hours, minutes, seconds_ms = time_str.split(':')  
    # 分割秒和毫秒  
    seconds, milliseconds = seconds_ms.split('.')  
      
    # 将字符串转换为整数或浮点数  
    hours = float(hours)  
    minutes = float(minutes)  
    seconds = float(seconds)  
    milliseconds = float(milliseconds)  
      
    # 计算总秒数  
    total_seconds = hours * 3600 + minutes * 60 + seconds + milliseconds / 1000  
      
    # 返回整数部分，因为题目要求整数  
    # return int(total_seconds)  
    return total_seconds
  
# read something from the csv 读取数据
def read_csv(path):
    data = pd.read_csv(path)
    print(data.info())  # 打印DataFrame的摘要信息
    video_time =data["timestamp"] 
    video_path = data["path"] 
    return video_time, video_path

# read something from the csv 读取数据
def read_caption_csv(path):
    data = pd.read_csv(path)
    print(data.info())  # 打印DataFrame的摘要信息
    video_time =data["num_frames"] 
    video_path = data["path"] 
    video_caption = data["text"]
    return video_time, video_path, video_caption

# extract the audio
def extract_audio(video_path, video_time, save_path):
    video_nums = len(video_path)
    for i in range (video_nums):
        str_clip_time = video_time[i] # str 数据
        list_clip_time = ast.literal_eval(str_clip_time) # 将列表转为数组
        video_name = video_path[i].split("/")[-1].split(".")[0]
        # 读取视频
        video = VideoFileClip(video_path[i])  
        for index, time in enumerate(list_clip_time): # 读取视频中的每一个时间单元 ('00:08:51.321', '00:09:01.622')
            # 注意：moviepy中的时间单位默认为秒  
            # 开始时间 ，需要将其转化为s
            start_time = time_to_seconds(time[0])  
            # 结束时间
            end_time = time_to_seconds(time[1])      
            # 从视频中截取音频
            audio_clip = video.subclip(start_time, end_time).audio 
            save_path_audio = save_path + "/"  + video_name+"_scene-{}.mp3".format(index)
            print(save_path_audio)
            # 导出截取的音频到文件,如果需要其他格式，比如wav，只需更改文件扩展名即可  
            audio_clip.write_audiofile(save_path_audio)  
            
        # 关闭视频clip释放资源（可选，但推荐）  
        video.close()
        audio_clip.close()   
        print("音频截取完成并已保存到文件。")

# we use the opensora to clip the data which style is csv， the we will translate the csv to json
def trans_csv2json(csv_path, json_save_path):
    video_time, video_path, video_caption = read_caption_csv(csv_path)
    video_nums = len(video_path)
    data_all = []
    for i in range (video_nums):
        clip_frames = video_time[i] # str 数据
        clip_video_path = video_path[i]
        clip_video_caption = video_caption[i]
        clip_audio_path = video_path[i].replace(".mp4", ".mp3").replace("video_clip", "audio_clip")  
        
        data_clip = {}
        data_clip["video_path"] = clip_video_path
        data_clip["audio_path"] = clip_audio_path
        data_clip["caption"] = clip_video_caption
        data_clip["frames"] = int(clip_frames)
        data_all.append(data_clip)
        # print(data_all)
    json_data = json.dumps(data_all)  
    json_save_path = json_save_path + "/data_v100.json"
    # json_save_path = "./data.json"
    with open(json_save_path, 'w') as f:  
        # 使用json.dump()将字典写入文件  
        json.dump(json_data, f, ensure_ascii=False, indent=4)
    with open(json_save_path, 'r') as f:  
        # 使用json.dump()将字典写入文件  
        k = json.load(f)
        print(k)

def main():
    csv_path =  "/nas/yangyiran/data/travel/meta/meta_info_fmin1_timestamp.csv"
    audio_save_path = "/nas/yangyiran/data/travel/audio_clip"
    json_save_path = "/nas/yangyiran/data/travel/json_file"
    caption_csv_path = "/nas/yangyiran/data/travel/meta/meta_clips_caption_cleaned_v100.csv"

    # extract the audio, else trans the json
    extract = 0

    if extract == 1:
        # get the adudio and video
        video_time, video_path = read_csv(csv_path)
        extract_audio(video_path, video_time, audio_save_path)
    else:
        # trans its to json
        trans_csv2json(caption_csv_path, json_save_path)

if __name__ == "__main__":
    main()