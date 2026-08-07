import io
import json
import numpy as np
import random
# import lmdb
import torch
from functools import partial
from PIL import Image
from PIL import Image, ImageSequence
import cv2

from torch.utils import data
import torch.nn.functional as F
from pathlib import Path
from torchvision import transforms as T
import ast 
# from pedalboard.io import AudioFile
from torchaudio import transforms as Ta
import torchaudio
import time



import math
import random
import torch

from torch import nn
from typing import Tuple

# we do not have this thing
# frame_lmdb_file = '/mnt/chongqinggeminiceph1fs/geminicephfs/wx-mm-spr-xxxx/jiapeizhang/emoticon_processed/frames.lmdb'
# frames_env = lmdb.open(
#     frame_lmdb_file, map_size=int(1e11),
#     readonly=True, lock=False,
# ) # map_size: 100G
# frames_txn = frames_env.begin(buffers=True)


CHANNELS_TO_MODE = {
    1 : 'L',
    3 : 'RGB',
    4 : 'RGBA'
}



class PadCrop(nn.Module):
    def __init__(self, n_samples, randomize=True):
        super().__init__()
        self.n_samples = n_samples
        self.randomize = randomize

    def __call__(self, signal):
        n, s = signal.shape
        start = 0 if (not self.randomize) else torch.randint(0, max(0, s - self.n_samples) + 1, []).item()
        end = start + self.n_samples
        output = signal.new_zeros([n, self.n_samples])
        output[:, :min(s, self.n_samples)] = signal[:, start:end]
        return output

class PadCrop_Normalized_T(nn.Module):
    
    def __init__(self, n_samples: int, sample_rate: int, randomize: bool = True):
        
        super().__init__()
        
        self.n_samples = n_samples
        self.sample_rate = sample_rate
        self.randomize = randomize

    def __call__(self, source: torch.Tensor) -> Tuple[torch.Tensor, float, float, int, int]:
        
        n_channels, n_samples = source.shape
        
        # If the audio is shorter than the desired length, pad it
        upper_bound = max(0, n_samples - self.n_samples)
        
        # If randomize is False, always start at the beginning of the audio
        offset = 0
        if(self.randomize and n_samples > self.n_samples):
            offset = random.randint(0, upper_bound)

        # Calculate the start and end times of the chunk
        t_start = offset / (upper_bound + self.n_samples)
        t_end = (offset + self.n_samples) / (upper_bound + self.n_samples)

        # Create the chunk
        chunk = source.new_zeros([n_channels, self.n_samples])

        # Copy the audio into the chunk
        chunk[:, :min(n_samples, self.n_samples)] = source[:, offset:offset + self.n_samples]
        
        # Calculate the start and end times of the chunk in seconds
        seconds_start = math.floor(offset / self.sample_rate)
        seconds_total = math.ceil(n_samples / self.sample_rate)

        # Create a mask the same length as the chunk with 1s where the audio is and 0s where it isn't
        padding_mask = torch.zeros([self.n_samples])
        padding_mask[:min(n_samples, self.n_samples)] = 1
        
        
        return (
            chunk,
            t_start,
            t_end,
            seconds_start,
            seconds_total,
            padding_mask
        )

class PhaseFlipper(nn.Module):
    "Randomly invert the phase of a signal"
    def __init__(self, p=0.5):
        super().__init__()
        self.p = p
    def __call__(self, signal):
        return -signal if (random.random() < self.p) else signal
        
class Mono(nn.Module):
  def __call__(self, signal):
    return torch.mean(signal, dim=0, keepdims=True) if len(signal.shape) > 1 else signal

class Stereo(nn.Module):
  def __call__(self, signal):
    signal_shape = signal.shape
    # Check if it's mono
    if len(signal_shape) == 1: # s -> 2, s
        signal = signal.unsqueeze(0).repeat(2, 1)
    elif len(signal_shape) == 2:
        if signal_shape[0] == 1: #1, s -> 2, s
            signal = signal.repeat(2, 1)
        elif signal_shape[0] > 2: #?, s -> 2,s
            signal = signal[:2, :]    

    return signal


def preprocess_img(img, channels = 3):
    assert channels in CHANNELS_TO_MODE, f'channels {channels} invalid'
    mode = CHANNELS_TO_MODE[channels]
    img = Image.fromarray(img)  
    img = img.copy().convert('RGBA')
    bg = Image.new('RGBA', img.size, (255,255,255,255))
    bg.paste(img, mask=img)
    bg = bg.convert(mode)
    return bg

def seek_all_images(img, channels = 3):
    assert channels in CHANNELS_TO_MODE, f'channels {channels} invalid'
    mode = CHANNELS_TO_MODE[channels]

    for frame in ImageSequence.Iterator(img):
        frame = frame.copy().convert('RGBA')
        bg = Image.new('RGBA', (256, 256), (255,255,255,255))
        bg.paste(frame, (8, 8), mask=frame)
        yield bg.convert(mode)

# tensor of shape (channels, frames, height, width) -> gif

def video_tensor_to_gif(tensor, path, duration = 120, loop = 0, optimize = True):
    images = map(T.ToPILImage(), tensor.unbind(dim = 1))
    first_img, *rest_imgs = images
    first_img.save(path, save_all = True, append_images = rest_imgs, duration = duration, loop = loop, optimize = optimize)
    return images

# gif -> (channels, frame, height, width) tensor

def frames_to_tensor(frames, channels = 3, transform = T.ToTensor()):
    tensors = [transform(preprocess_img(f, channels = channels)) for f in frames]
    return torch.stack(tensors, dim = 1)

def identity(t, *args, **kwargs):
    return t

def cast_num_frames(t, *, frames):
    f = t.shape[1]

    if f == frames:
        return t

    if f > frames:
        return t[:, :frames]

    return torch.cat((t, t[:, :frames-f]), dim=1)
    # return F.pad(t, (0, 0, 0, 0, 0, frames - f))

class Dataset(data.Dataset):
    def __init__(
        self,
        json_file,
        image_size,
        channels = 3,
        num_frames = 8,
        # horizontal_flip = False,
        force_num_frames = True,
        sample_size = 65536,
        sample_rate = 48000,
        force_channels = "mono",
        random_crop=True,
    ):
        super().__init__()
        self.data = self.load_data(json_file) # 这个东西好像就是个字符串？
        self.image_size = image_size
        self.channels = channels
        self.num_frames = num_frames

        self.cast_num_frames_fn = partial(cast_num_frames, frames = num_frames) if force_num_frames else identity

        self.transform = T.Compose([
            T.Resize(image_size),
            # T.RandomHorizontalFlip() if horizontal_flip else T.Lambda(identity),
            T.CenterCrop(image_size),
            T.ToTensor(),
            T.Normalize([0.5], [0.5]),
    ])

        # do some audio process
        self.sr = sample_rate
        self.force_channels = None
        self.augs = torch.nn.Sequential(
            PhaseFlipper(),
        )
        self.pad_crop = PadCrop_Normalized_T(sample_size, sample_rate, randomize=random_crop)
        self.force_channels = force_channels
        self.encoding = torch.nn.Sequential(
            Stereo() if self.force_channels == "stereo" else torch.nn.Identity(),
            Mono() if self.force_channels == "mono" else torch.nn.Identity(),
        )

        # print all the nums
        print(f'Found {len(self.data)} files')



    def load_data(self, file):
        with open(file, 'r') as f:  
            data = json.load(f)
        data = ast.literal_eval(data) # 将列表转为数组
        return data

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        item = self.data[index]
        caption = item["caption"]
        video_path = item["video_path"]
        audio_path = item["audio_path"]
        frames_nums = item["frames"]
        video_frame = self.get_frames(video_path,frames_nums)
        audio_tensor = self.get_aduio(audio_path)

        # process the video frames to tensor and other aug
        video_tensor = frames_to_tensor(video_frame, self.channels, transform = self.transform)
        video_tensor = self.cast_num_frames_fn(video_tensor)
        # video_tensor = [3, 8, 256, 256] audio_tensor = [2, 65536]
        return {'caption': caption, 'tensor': video_tensor, 'audio_tensor': audio_tensor}

    def get_frames(self, video_path, frames_nums):
        frames = []
        # 这个地方应该指的是最多只能去读取8帧的图片
        for idx in range(min(frames_nums, self.num_frames)):    
            cap = cv2.VideoCapture(video_path)
            ret, frame = cap.read() 
            frames.append(frame)
        return frames
    
    # def get_audio(self, audio_path):
        

    def get_aduio(self, audio_path):
        
        # load the audio with audiofile
        # with AudioFile(audio_path) as f:
        #     audio = f.read(f.frames)
        #     audio = torch.from_numpy(audio)
        #     in_sr = f.samplerate
        #     print(audio.shape)
        #     print(in_sr)
        # exit()

        # we use the torchaudio to load the audio
        audio, in_sr = torchaudio.load(audio_path)
        # print(audio.shape)
        # print(in_sr)


        if in_sr != self.sr:
            resample_tf = Ta.Resample(in_sr, self.sr)
            audio = resample_tf(audio)
        
        audio, t_start, t_end, seconds_start, seconds_total, padding_mask = self.pad_crop(audio)


        # Run augmentations on this sample (including random crop)
        if self.augs is not None:
            audio = self.augs(audio)

        audio = audio.clamp(-1, 1)

        # Encode the file to assist in prediction [2, 65536]
        if self.encoding is not None:
            audio = self.encoding(audio) # [1, 65536]

        specgram = torchaudio.transforms.MelSpectrogram(n_mels=128, hop_length=512, n_fft=1024)(audio)
        return specgram







