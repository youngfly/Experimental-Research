import torch, os, imageio, argparse
from torchvision.transforms import v2
from einops import rearrange
import lightning as pl
import pandas as pd
from diffsynth import WanVideoPipeline, ModelManager, load_state_dict
from peft import LoraConfig, inject_adapter_in_model
import torchvision
from PIL import Image
import numpy as np

# we add the new pose process model part
import math
import matplotlib
import cv2
import decord  # isort:skip
from dwpose_utils.dwpose_detector import dwpose_detector_aligned
from dwpose_utils.pose_net import PoseNet
eps = 0.01
import torch.nn as nn
from human_fusion_net import FusionModel3
from human_fusion_net import FusionModel2
from human_fusion_net import TemporalChannelReducer


def print_tensor_statistics(tensor):
    # 确保输入是一个 tensor
    if not isinstance(tensor, torch.Tensor):
        print("输入不是一个有效的 tensor！")
        return
    
    # 打印 tensor 的基本信息
    print("Tensor 信息:")
    print(f"形状 (Shape): {tensor.shape}")
    print(f"数据类型 (Data Type): {tensor.dtype}")
    print(f"设备 (Device): {tensor.device}")
    print(f"元素总数 (Total Elements): {tensor.numel()}")
    
    # 打印统计信息
    print("\n统计信息:")
    print(f"最小值 (Min): {tensor.min()}")
    print(f"最大值 (Max): {tensor.max()}")
    print(f"均值 (Mean): {tensor.mean()}")
    print(f"标准差 (Standard Deviation): {tensor.std()}")
    print(f"中位数 (Median): {tensor.median()}")
    print(f"总和 (Sum): {tensor.sum()}")
    print("\n---------------------------------")


# dataprocess
class TextVideoDataset(torch.utils.data.Dataset):
    def __init__(self, base_path, metadata_path, max_num_frames=81, frame_interval=1, num_frames=81, height=480, width=832, is_i2v=False):
        metadata = pd.read_csv(metadata_path)
        self.path = [os.path.join(base_path, "train", file_name) for file_name in metadata["file_name"]]
        self.text = metadata["text"].to_list()
        
        self.max_num_frames = max_num_frames
        self.frame_interval = frame_interval
        self.num_frames = num_frames
        self.height = height
        self.width = width
        self.is_i2v = is_i2v
        print("self.is_i2v:", self.is_i2v)
            
        self.frame_process = v2.Compose([
            v2.CenterCrop(size=(height, width)),
            v2.Resize(size=(height, width), antialias=True),
            v2.ToTensor(),
            v2.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
        ])
        
        
    def crop_and_resize(self, image):
        width, height = image.size
        scale = max(self.width / width, self.height / height)
        image = torchvision.transforms.functional.resize(
            image,
            (round(height*scale), round(width*scale)),
            interpolation=torchvision.transforms.InterpolationMode.BILINEAR
        )
        return image


    def load_frames_using_imageio(self, file_path, max_num_frames, start_frame_id, interval, num_frames, frame_process):
        reader = imageio.get_reader(file_path)
        if reader.count_frames() < max_num_frames or reader.count_frames() - 1 < start_frame_id + (num_frames - 1) * interval:
            reader.close()
            return None
        
        frames = []
        first_frame = None
        for frame_id in range(num_frames):
            frame = reader.get_data(start_frame_id + frame_id * interval)
            frame = Image.fromarray(frame)
            frame = self.crop_and_resize(frame)
            if first_frame is None:
                first_frame = np.array(frame)
            frame = frame_process(frame)
            frames.append(frame)
        reader.close()

        frames = torch.stack(frames, dim=0)
        frames = rearrange(frames, "T C H W -> C T H W")

        if self.is_i2v:
            return frames, first_frame
        else:
            return frames


    def load_video(self, file_path):
        start_frame_id = torch.randint(0, self.max_num_frames - (self.num_frames - 1) * self.frame_interval, (1,))[0]
        frames = self.load_frames_using_imageio(file_path, self.max_num_frames, start_frame_id, self.frame_interval, self.num_frames, self.frame_process)
        return frames
    

    def is_image(self, file_path):
        file_ext_name = file_path.split(".")[-1]
        if file_ext_name.lower() in ["jpg", "jpeg", "png", "webp"]:
            return True
        return False
    

    def load_image(self, file_path):
        frame = Image.open(file_path).convert("RGB")
        frame = self.crop_and_resize(frame)
        first_frame = frame
        frame = self.frame_process(frame)
        frame = rearrange(frame, "C H W -> C 1 H W")
        return frame


    def __getitem__(self, data_id):
        text = self.text[data_id]
        path = self.path[data_id]
        if self.is_image(path):
            if self.is_i2v:
                raise ValueError(f"{path} is not a video. I2V model doesn't support image-to-image training.")
            video = self.load_image(path)
        else:
            video = self.load_video(path) # [3, 81, 480, 832] 此处应该还是图像本身
        if self.is_i2v:
            video, first_frame = video
            data = {"text": text, "video": video, "path": path, "first_frame": first_frame}
        else:
            data = {"text": text, "video": video, "path": path}
        return data
    

    def __len__(self):
        return len(self.path)


class LightningModelForDataProcess(pl.LightningModule):
    def __init__(self, text_encoder_path, vae_path, image_encoder_path=None, tiled=False, tile_size=(34, 34), tile_stride=(18, 16)):
        super().__init__()
        model_path = [text_encoder_path, vae_path]
        if image_encoder_path is not None:
            model_path.append(image_encoder_path)
        model_manager = ModelManager(torch_dtype=torch.bfloat16, device="cpu")
        model_manager.load_models(model_path)
        self.pipe = WanVideoPipeline.from_model_manager(model_manager)

        self.tiler_kwargs = {"tiled": tiled, "tile_size": tile_size, "tile_stride": tile_stride}
        
        # our pose feature net we will transfer it to the model training part for do not save the huge latents
        # print("get the pose model")
        # device = "cuda:0"
        # pose_net_path = "/home/yangyiran/model/posenet/pose_net.pth"
        # pose_net = PoseNet() # channel = pose feature
        # pose_net_state_dict = torch.load(pose_net_path, weights_only=True, map_location="cpu")
        # pose_net.load_state_dict(pose_net_state_dict, strict=True)
        # pose_net.to(device)
        # pose_net.requires_grad_(False)
        # self.pose_net = pose_net

    def test_step(self, batch, batch_idx):
        text, video, path = batch["text"][0], batch["video"], batch["path"][0]
        
        self.pipe.device = self.device
        if video is not None:
            # prompt
            prompt_emb = self.pipe.encode_prompt(text)
            # video
            video = video.to(dtype=self.pipe.torch_dtype, device=self.pipe.device) # torch.Size([1, 3, 81, 480, 832])
            # print_tensor_statistics(video)
            latents = self.pipe.encode_video(video, **self.tiler_kwargs)[0] # torch.Size([16, 21, 60, 104])
            # print_tensor_statistics(latents)
            # image
            if "first_frame" in batch:
                first_frame = Image.fromarray(batch["first_frame"][0].cpu().numpy())
                _, _, num_frames, height, width = video.shape
                image_emb = self.pipe.encode_image(first_frame, num_frames, height, width)
            else:
                image_emb = {}

            # here we use the posenet get the latents, but we found the latents is so big to save which is can not be accept
            # we will get the pose net for each frames
            video_down = self.downsample_video_temporally(video, target_frames=21)
            pose_feature = self.get_the_video_pose(video_down)
            exit(0)
            # pose_feature = pose_feature.to(torch.float32) # torch.Size([21, 3, 480, 832])
            # pose_latents = self.pose_net(pose_feature) # torch.Size([21, 320, 60, 104])
            # pose_latents = pose_latents.permute(1,0,2,3)  # torch.Size([320, 21, 60, 104] )
            # save all the tensors for save the pth
            # data = {"latents": latents, "prompt_emb": prompt_emb, "image_emb": image_emb, "pose_latents": pose_latents}

            # although we cannot save the pose latents, we can save the path 
            data = {"latents": latents, "prompt_emb": prompt_emb, "image_emb": image_emb, "video_path": path}
            # data = {"latents": latents, "prompt_emb": prompt_emb, "image_emb": image_emb}
            torch.save(data, path + ".tensors.pth")

    # our model to get the posefeature
    def alpha_blend_color(self, color, alpha):
        """blend color according to point conf
        """
        return [int(c * alpha) for c in color]

    def draw_bodypose(self, canvas, candidate, subset, score):
        H, W, C = canvas.shape
        candidate = np.array(candidate)
        subset = np.array(subset)

        stickwidth = 4

        limbSeq = [[2, 3], [2, 6], [3, 4], [4, 5], [6, 7], [7, 8], [2, 9], [9, 10], \
                [10, 11], [2, 12], [12, 13], [13, 14], [2, 1], [1, 15], [15, 17], \
                [1, 16], [16, 18], [3, 17], [6, 18]]

        colors = [[255, 0, 0], [255, 85, 0], [255, 170, 0], [255, 255, 0], [170, 255, 0], [85, 255, 0], [0, 255, 0], \
                [0, 255, 85], [0, 255, 170], [0, 255, 255], [0, 170, 255], [0, 85, 255], [0, 0, 255], [85, 0, 255], \
                [170, 0, 255], [255, 0, 255], [255, 0, 170], [255, 0, 85]]

        for i in range(17):
            for n in range(len(subset)):
                index = subset[n][np.array(limbSeq[i]) - 1]
                conf = score[n][np.array(limbSeq[i]) - 1]
                if conf[0] < 0.3 or conf[1] < 0.3:
                    continue
                Y = candidate[index.astype(int), 0] * float(W)
                X = candidate[index.astype(int), 1] * float(H)
                mX = np.mean(X)
                mY = np.mean(Y)
                length = ((X[0] - X[1]) ** 2 + (Y[0] - Y[1]) ** 2) ** 0.5
                angle = math.degrees(math.atan2(X[0] - X[1], Y[0] - Y[1]))
                polygon = cv2.ellipse2Poly((int(mY), int(mX)), (int(length / 2), stickwidth), int(angle), 0, 360, 1)
                cv2.fillConvexPoly(canvas, polygon, self.alpha_blend_color(colors[i], conf[0] * conf[1]))

        canvas = (canvas * 0.6).astype(np.uint8)

        for i in range(18):
            for n in range(len(subset)):
                index = int(subset[n][i])
                if index == -1:
                    continue
                x, y = candidate[index][0:2]
                conf = score[n][i]
                x = int(x * W)
                y = int(y * H)
                cv2.circle(canvas, (int(x), int(y)), 4, self.alpha_blend_color(colors[i], conf), thickness=-1)

        return canvas

    def draw_handpose(self, canvas, all_hand_peaks, all_hand_scores):
        H, W, C = canvas.shape

        edges = [[0, 1], [1, 2], [2, 3], [3, 4], [0, 5], [5, 6], [6, 7], [7, 8], [0, 9], [9, 10], \
                [10, 11], [11, 12], [0, 13], [13, 14], [14, 15], [15, 16], [0, 17], [17, 18], [18, 19], [19, 20]]

        for peaks, scores in zip(all_hand_peaks, all_hand_scores):

            for ie, e in enumerate(edges):
                x1, y1 = peaks[e[0]]
                x2, y2 = peaks[e[1]]
                x1 = int(x1 * W)
                y1 = int(y1 * H)
                x2 = int(x2 * W)
                y2 = int(y2 * H)
                score = int(scores[e[0]] * scores[e[1]] * 255)
                if x1 > eps and y1 > eps and x2 > eps and y2 > eps:
                    cv2.line(canvas, (x1, y1), (x2, y2),
                            matplotlib.colors.hsv_to_rgb([ie / float(len(edges)), 1.0, 1.0]) * score, thickness=2)

            for i, keyponit in enumerate(peaks):
                x, y = keyponit
                x = int(x * W)
                y = int(y * H)
                score = int(scores[i] * 255)
                if x > eps and y > eps:
                    cv2.circle(canvas, (x, y), 4, (0, 0, score), thickness=-1)
        return canvas

    def draw_facepose(self, canvas, all_lmks, all_scores):
        H, W, C = canvas.shape
        for lmks, scores in zip(all_lmks, all_scores):
            for lmk, score in zip(lmks, scores):
                x, y = lmk
                x = int(x * W)
                y = int(y * H)
                conf = int(score * 255)
                if x > eps and y > eps:
                    cv2.circle(canvas, (x, y), 3, (conf, conf, conf), thickness=-1)
        return canvas

    def draw_pose(self, pose, H, W, ref_w=2160):
        """vis dwpose outputs

        Args:
            pose (List): DWposeDetector outputs in dwpose_detector.py
            H (int): height
            W (int): width
            ref_w (int, optional) Defaults to 2160.

        Returns:
            np.ndarray: image pixel value in RGB mode
        """
        bodies = pose['bodies']
        faces = pose['faces']
        hands = pose['hands']
        candidate = bodies['candidate']
        subset = bodies['subset']

        sz = min(H, W)
        sr = (ref_w / sz) if sz != ref_w else 1

        ########################################## create zero canvas ##################################################
        canvas = np.zeros(shape=(int(H*sr), int(W*sr), 3), dtype=np.uint8)

        ########################################### draw body pose #####################################################
        canvas = self.draw_bodypose(canvas, candidate, subset, score=bodies['score'])

        ########################################### draw hand pose #####################################################
        canvas = self.draw_handpose(canvas, hands, pose['hands_score'])

        ########################################### draw face pose #####################################################
        canvas = self.draw_facepose(canvas, faces, pose['faces_score'])

        return cv2.cvtColor(cv2.resize(canvas, (W, H)), cv2.COLOR_BGR2RGB).transpose(2, 0, 1)

    def inverse_transform(self, x):
        mean = torch.tensor([0.5, 0.5, 0.5]).view(3, 1, 1).cuda()  # 均值是 [0.5, 0.5, 0.5]
        std = torch.tensor([0.5, 0.5, 0.5]).view(3, 1, 1).cuda()  # 标准差是 [0.5, 0.5, 0.5]
        x = x * std + mean  # 反向归一化
        x = x * 255.0  # 恢复到 [0, 255] 范围
        return x

    def get_the_video_pose(self, video_poses):

        # new video_pose [B, C, F, H, W][1, 3, 81, 480, 832]
        video_poses = video_poses.permute(0,2,1,3,4)
        # vidoe_pose [B, F, C, H, W] [1, 49, 3, 512, 288]
        video_poses = video_poses.squeeze(0) # [F, C, H, W] [49, 3, 512, 288]
        # here we need to do inverse transform 
        # video_pose = torch.stack([inverse_transform(frame) for frame in video_poses], dim=0)
        video_pose = torch.stack([self.inverse_transform(frame) for frame in video_poses])
        video_pose = video_pose.permute(0,2,3,1) # [F, H, W, C] [49, 512, 288,3]
        frames, height, width, _ = video_pose.shape


        # we first get the ref slices
        ref_slices = video_pose[0] # [H, W, C] [512, 288, 3]
        ref_slices_numpy = ref_slices.cpu().numpy() # (1280, 720, 3) unit 8 numpy 数组
        ref_pose = dwpose_detector_aligned(ref_slices_numpy) # is ok


        ref_keypoint_id = [0, 1, 2, 5, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17]
        ref_keypoint_id = [i for i in ref_keypoint_id \
            if len(ref_pose['bodies']['subset']) > 0 and ref_pose['bodies']['subset'][0][i] >= .0]
        ref_body = ref_pose['bodies']['candidate'][ref_keypoint_id]

        detected_poses = []
        # we detect all the pose
        for f in range(len(video_pose)):
            driven_image = video_pose[f] # [H, W, C] [512, 288, 3]
            driven_image_numpy = driven_image.cpu().numpy()
            driven_pose = dwpose_detector_aligned(driven_image_numpy)
            detected_poses.append(driven_pose)

        detected_bodies = np.stack(
            [p['bodies']['candidate'] for p in detected_poses if p['bodies']['candidate'].shape[0] == 18])[:,
                        ref_keypoint_id]
        ay, by = np.polyfit(detected_bodies[:, :, 1].flatten(), np.tile(ref_body[:, 1], len(detected_bodies)), 1)
        fh = height
        fw = width
        ax = ay / (fh / fw / height * width)
        bx = np.mean(np.tile(ref_body[:, 0], len(detected_bodies)) - detected_bodies[:, :, 0].flatten() * ax)
        a = np.array([ax, ay])
        b = np.array([bx, by])

        output_pose = []
        # pose rescale
        for detected_pose in detected_poses:
            detected_pose['bodies']['candidate'] = detected_pose['bodies']['candidate'] * a + b
            detected_pose['faces'] = detected_pose['faces'] * a + b
            detected_pose['hands'] = detected_pose['hands'] * a + b
            im = self.draw_pose(detected_pose, height, width)
            output_pose.append(np.array(im))

        detected_maps = np.stack(output_pose)

        # we draw the photo
        # this loc we need to test the frames is ok
        if True:
            print("we draw the frames to evaluate we get the real pose")
            poses_folder_path = "/home/yangyiran/data/human/vis"
            os.makedirs(poses_folder_path, exist_ok=True)
            for i in range(detected_maps.shape[0]):
                pose_image = np.transpose(detected_maps[i], (1, 2, 0))
                # pose_image = detected_maps[i]
                pose_save_path = os.path.join(poses_folder_path, f"frame_{i}.png")
                cv2.imwrite(pose_save_path, pose_image)

        detected_maps = torch.from_numpy(detected_maps).cuda()
        return detected_maps

    def downsample_video_temporally(self, video: torch.Tensor, target_frames: int) -> torch.Tensor:
        """
        对视频 tensor 在时间维度（第3维）进行均匀下采样到 target_frames 帧。
        
        参数：
            video: torch.Tensor，形状为 [B, C, T, H, W]
            target_frames: int，目标帧数

        返回：
            torch.Tensor，形状为 [B, C, target_frames, H, W]
        """
        B, C, T, H, W = video.shape
        if target_frames >= T:
            raise ValueError(f"目标帧数 {target_frames} 必须小于原始帧数 {T}")
        
        # 计算采样索引（等间隔取值）
        indices = torch.linspace(0, T - 1, target_frames).long()
        
        # 选择对应帧
        video_downsampled = video[:, :, indices, :, :]
        return video_downsampled


# model training
class TensorDataset(torch.utils.data.Dataset):
    def __init__(self, base_path, metadata_path, steps_per_epoch):
        # we get the metadata from the original 
        metadata = pd.read_csv(metadata_path)
        self.path = [os.path.join(base_path, "train", file_name) for file_name in metadata["file_name"]]
        print(len(self.path), "videos in metadata.")
        self.path = [i + ".tensors.pth" for i in self.path if os.path.exists(i + ".tensors.pth")]
        print(len(self.path), "tensors cached in metadata.")
        assert len(self.path) > 0

        self.steps_per_epoch = steps_per_epoch


    def __getitem__(self, index):
        data_id = torch.randint(0, len(self.path), (1,))[0]
        data_id = (data_id + index) % len(self.path) # For fixed seed.
        path = self.path[data_id]
        data = torch.load(path, weights_only=True, map_location="cpu")
        return data
    

    def __len__(self):
        return self.steps_per_epoch


class LightningModelForTrain(pl.LightningModule):
    def __init__(
        self,
        dit_path,
        pose_path,
        learning_rate=1e-5,
        lora_rank=4, lora_alpha=4, 
        train_architecture="lora", lora_target_modules="q,k,v,o,ffn.0,ffn.2", init_lora_weights="kaiming",
        use_gradient_checkpointing=True, use_gradient_checkpointing_offload=False,
        pretrained_lora_path=None,
        fusion_mode="gated",  # "gated" (FusionModel3, default) | "deformable" (FusionModel2)

    ):
        super().__init__()
        model_manager = ModelManager(torch_dtype=torch.bfloat16, device="cpu")
        if os.path.isfile(dit_path):
            model_manager.load_models([dit_path])
        else:
            dit_path = dit_path.split(",")
            model_manager.load_models([dit_path])
        
        self.pipe = WanVideoPipeline.from_model_manager(model_manager)
        self.pipe.scheduler.set_timesteps(1000, training=True)
        self.freeze_parameters()
        if train_architecture == "lora":
            self.add_lora_to_model(
                self.pipe.denoising_model(),
                lora_rank=lora_rank,
                lora_alpha=lora_alpha,
                lora_target_modules=lora_target_modules,
                init_lora_weights=init_lora_weights,
                pretrained_lora_path=pretrained_lora_path,
            )
        else:
            self.pipe.denoising_model().requires_grad_(True)
        
        self.learning_rate = learning_rate
        self.use_gradient_checkpointing = use_gradient_checkpointing
        self.use_gradient_checkpointing_offload = use_gradient_checkpointing_offload

        # we use the posenet to get the future
        # some video 参数
        self.max_num_frames = 81
        self.num_frames = 81
        self.frame_interval = 1
        height=480
        width=832
        self.height = height
        self.width = width
        self.frame_process = v2.Compose([
            v2.CenterCrop(size=(height, width)),
            v2.Resize(size=(height, width), antialias=True),
            v2.ToTensor(),
            v2.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
        ])

        pose_net_path = pose_path
        pose_net = PoseNet() # channel = pose feature
        pose_net_state_dict = torch.load(pose_net_path, weights_only=True, map_location="cpu")
        pose_net.load_state_dict(pose_net_state_dict, strict=True)
        # device = "cuda:0"
        pose_net.to(self.device)
        pose_net.requires_grad_(False)
        self.pose_net = pose_net


        # we should construct a down dimneson net
        self.d_sample = TemporalChannelReducer(in_channels=320, out_channels=16)

        # fusion net we make some fusion
        self.fusion_mode = fusion_mode
        if fusion_mode == "deformable":
            # Deformable Cross-Attention fusion (now runnable without mmcv)
            self.fusion_net = FusionModel2(embed_dim=16)
        else:
            # default: Pose-Gated Latent Fusion (FusionModel3) -- zero-extra-param gating
            self.fusion_net = FusionModel3()
        self.fusion_net.to(self.device)
        
        
    def freeze_parameters(self):
        # Freeze parameters
        self.pipe.requires_grad_(False)
        self.pipe.eval()
        self.pipe.denoising_model().train()
        
        
    def add_lora_to_model(self, model, lora_rank=4, lora_alpha=4, lora_target_modules="q,k,v,o,ffn.0,ffn.2", init_lora_weights="kaiming", pretrained_lora_path=None, state_dict_converter=None):
        # Add LoRA to UNet
        self.lora_alpha = lora_alpha
        if init_lora_weights == "kaiming":
            init_lora_weights = True
            
        lora_config = LoraConfig(
            r=lora_rank,
            lora_alpha=lora_alpha,
            init_lora_weights=init_lora_weights,
            target_modules=lora_target_modules.split(","),
        )
        model = inject_adapter_in_model(lora_config, model)
        for param in model.parameters():
            # Upcast LoRA parameters into fp32
            if param.requires_grad:
                param.data = param.to(torch.float32)
                
        # Lora pretrained lora weights
        if pretrained_lora_path is not None:
            state_dict = load_state_dict(pretrained_lora_path)
            if state_dict_converter is not None:
                state_dict = state_dict_converter(state_dict)
            missing_keys, unexpected_keys = model.load_state_dict(state_dict, strict=False)
            all_keys = [i for i, _ in model.named_parameters()]
            num_updated_keys = len(all_keys) - len(missing_keys)
            num_unexpected_keys = len(unexpected_keys)
            print(f"{num_updated_keys} parameters are loaded from {pretrained_lora_path}. {num_unexpected_keys} parameters are unexpected.")
    

    def training_step(self, batch, batch_idx):
        # print(batch.keys()) # dict_keys(['latents', 'prompt_emb', 'image_emb', 'video_path'])
        # Data
        latents = batch["latents"].to(self.device) # torch.size([1, 16, 21, 60, 104])
        prompt_emb = batch["prompt_emb"]
        prompt_emb["context"] = prompt_emb["context"][0].to(self.device)
        image_emb = batch["image_emb"]
        if "clip_feature" in image_emb:
            image_emb["clip_feature"] = image_emb["clip_feature"][0].to(self.device)
        if "y" in image_emb:
            image_emb["y"] = image_emb["y"][0].to(self.device)
        
        # our pose latents
        video_path = batch['video_path'][0]

        # here we should change the video dim
        video = self.load_video(video_path)
        video = video.unsqueeze(0) 
        video = video.to(dtype=self.pipe.torch_dtype, device=self.device) # torch.Size([1, 3, 81, 480, 832])
        video_down = self.downsample_video_temporally(video, target_frames=21).to(device=self.device)
        pose_feature = self.get_the_video_pose(video_down).to(device=self.device)
        pose_feature = pose_feature.to(torch.bfloat16).to(device=self.device) # torch.Size([21, 3, 480, 832])
        pose_latents = self.pose_net(pose_feature) # torch.Size([21, 320, 60, 104])
        pose_latents = pose_latents.permute(1,0,2,3)  # torch.Size([320, 21, 60, 104] )
        pose_latents = pose_latents.unsqueeze(0).to(torch.bfloat16) # torch.Size([1, 320, 21, 60, 104] )
        pose_latents = self.d_sample(pose_latents) # torch.Size([1, 16, 21, 60, 104] )


        # fusion: inject the pose condition into the video latent (see _apply_fusion)
        latents = self._apply_fusion(pose_latents, latents) # query, key

        # Loss
        self.pipe.device = self.device
        noise = torch.randn_like(latents) # 
        timestep_id = torch.randint(0, self.pipe.scheduler.num_train_timesteps, (1,))
        timestep = self.pipe.scheduler.timesteps[timestep_id].to(dtype=self.pipe.torch_dtype, device=self.pipe.device)
        extra_input = self.pipe.prepare_extra_input(latents)
        noisy_latents = self.pipe.scheduler.add_noise(latents, noise, timestep)
        training_target = self.pipe.scheduler.training_target(latents, noise, timestep)

        # Compute loss
        # get the prediction，maybe here we should adding the pose_feature
        noise_pred = self.pipe.denoising_model()(
            noisy_latents, timestep=timestep, **prompt_emb, **extra_input, **image_emb,
            use_gradient_checkpointing=self.use_gradient_checkpointing,
            use_gradient_checkpointing_offload=self.use_gradient_checkpointing_offload
        )
        loss = torch.nn.functional.mse_loss(noise_pred.float(), training_target.float())
        loss = loss * self.pipe.scheduler.training_weight(timestep)

        # Record log
        self.log("train_loss", loss, prog_bar=True)
        return loss


    def _apply_fusion(self, pose_latents, latents):
        """Combine the pose latent (condition) into the video latent.

        - gated (default): FusionModel3 does element-wise pose-gated modulation on
          the 4D latent [B, C, F, H, W]; no extra parameters, no temporal mixing.
        - deformable: FusionModel2 is a Deformable Cross-Attention over per-frame 2D
          features; we fold the temporal axis into the batch dim, run it, then unfold.
        """
        if getattr(self, "fusion_mode", "gated") == "deformable":
            B, C, F, H, W = pose_latents.shape
            pose_3d = pose_latents.reshape(B * F, C, H, W)
            vid_3d = latents.reshape(B * F, C, H, W)
            fused = self.fusion_net(pose_3d, vid_3d)
            return fused.reshape(B, C, F, H, W)
        return self.fusion_net(pose_latents, latents)


    def configure_optimizers(self):
        trainable_modules = filter(lambda p: p.requires_grad, self.pipe.denoising_model().parameters())
        optimizer = torch.optim.AdamW(trainable_modules, lr=self.learning_rate)
        return optimizer
    

    def on_save_checkpoint(self, checkpoint):
        checkpoint.clear()
        trainable_param_names = list(filter(lambda named_param: named_param[1].requires_grad, self.pipe.denoising_model().named_parameters()))
        trainable_param_names = set([named_param[0] for named_param in trainable_param_names])
        state_dict = self.pipe.denoising_model().state_dict()
        lora_state_dict = {}
        for name, param in state_dict.items():
            if name in trainable_param_names:
                lora_state_dict[name] = param
        checkpoint.update(lora_state_dict)


    # our video reading module
    def load_frames_using_imageio(self, file_path, max_num_frames, start_frame_id, interval, num_frames, frame_process):
        reader = imageio.get_reader(file_path)
        if reader.count_frames() < max_num_frames or reader.count_frames() - 1 < start_frame_id + (num_frames - 1) * interval:
            reader.close()
            return None
        
        frames = []
        first_frame = None
        for frame_id in range(num_frames):
            frame = reader.get_data(start_frame_id + frame_id * interval)
            frame = Image.fromarray(frame)
            frame = self.crop_and_resize(frame)
            if first_frame is None:
                first_frame = np.array(frame)
            frame = frame_process(frame)
            frames.append(frame)
        reader.close()

        frames = torch.stack(frames, dim=0)
        frames = rearrange(frames, "T C H W -> C T H W")


        return frames

    def load_video(self, file_path):

        start_frame_id = torch.randint(0, self.max_num_frames - (self.num_frames - 1) * self.frame_interval, (1,))[0]
        frames = self.load_frames_using_imageio(file_path, self.max_num_frames, start_frame_id, self.frame_interval, self.num_frames, self.frame_process)
        return frames

    def crop_and_resize(self, image):
        width, height = image.size
        scale = max(self.width / width, self.height / height)
        image = torchvision.transforms.functional.resize(
            image,
            (round(height*scale), round(width*scale)),
            interpolation=torchvision.transforms.InterpolationMode.BILINEAR
        )
        return image


    # our model to get the posefeature
    def alpha_blend_color(self, color, alpha):
        """blend color according to point conf
        """
        return [int(c * alpha) for c in color]

    def draw_bodypose(self, canvas, candidate, subset, score):
        H, W, C = canvas.shape
        candidate = np.array(candidate)
        subset = np.array(subset)

        stickwidth = 4

        limbSeq = [[2, 3], [2, 6], [3, 4], [4, 5], [6, 7], [7, 8], [2, 9], [9, 10], \
                [10, 11], [2, 12], [12, 13], [13, 14], [2, 1], [1, 15], [15, 17], \
                [1, 16], [16, 18], [3, 17], [6, 18]]

        colors = [[255, 0, 0], [255, 85, 0], [255, 170, 0], [255, 255, 0], [170, 255, 0], [85, 255, 0], [0, 255, 0], \
                [0, 255, 85], [0, 255, 170], [0, 255, 255], [0, 170, 255], [0, 85, 255], [0, 0, 255], [85, 0, 255], \
                [170, 0, 255], [255, 0, 255], [255, 0, 170], [255, 0, 85]]

        for i in range(17):
            for n in range(len(subset)):
                index = subset[n][np.array(limbSeq[i]) - 1]
                conf = score[n][np.array(limbSeq[i]) - 1]
                if conf[0] < 0.3 or conf[1] < 0.3:
                    continue
                Y = candidate[index.astype(int), 0] * float(W)
                X = candidate[index.astype(int), 1] * float(H)
                mX = np.mean(X)
                mY = np.mean(Y)
                length = ((X[0] - X[1]) ** 2 + (Y[0] - Y[1]) ** 2) ** 0.5
                angle = math.degrees(math.atan2(X[0] - X[1], Y[0] - Y[1]))
                polygon = cv2.ellipse2Poly((int(mY), int(mX)), (int(length / 2), stickwidth), int(angle), 0, 360, 1)
                cv2.fillConvexPoly(canvas, polygon, self.alpha_blend_color(colors[i], conf[0] * conf[1]))

        canvas = (canvas * 0.6).astype(np.uint8)

        for i in range(18):
            for n in range(len(subset)):
                index = int(subset[n][i])
                if index == -1:
                    continue
                x, y = candidate[index][0:2]
                conf = score[n][i]
                x = int(x * W)
                y = int(y * H)
                cv2.circle(canvas, (int(x), int(y)), 4, self.alpha_blend_color(colors[i], conf), thickness=-1)

        return canvas

    def draw_handpose(self, canvas, all_hand_peaks, all_hand_scores):
        H, W, C = canvas.shape

        edges = [[0, 1], [1, 2], [2, 3], [3, 4], [0, 5], [5, 6], [6, 7], [7, 8], [0, 9], [9, 10], \
                [10, 11], [11, 12], [0, 13], [13, 14], [14, 15], [15, 16], [0, 17], [17, 18], [18, 19], [19, 20]]

        for peaks, scores in zip(all_hand_peaks, all_hand_scores):

            for ie, e in enumerate(edges):
                x1, y1 = peaks[e[0]]
                x2, y2 = peaks[e[1]]
                x1 = int(x1 * W)
                y1 = int(y1 * H)
                x2 = int(x2 * W)
                y2 = int(y2 * H)
                score = int(scores[e[0]] * scores[e[1]] * 255)
                if x1 > eps and y1 > eps and x2 > eps and y2 > eps:
                    cv2.line(canvas, (x1, y1), (x2, y2),
                            matplotlib.colors.hsv_to_rgb([ie / float(len(edges)), 1.0, 1.0]) * score, thickness=2)

            for i, keyponit in enumerate(peaks):
                x, y = keyponit
                x = int(x * W)
                y = int(y * H)
                score = int(scores[i] * 255)
                if x > eps and y > eps:
                    cv2.circle(canvas, (x, y), 4, (0, 0, score), thickness=-1)
        return canvas

    def draw_facepose(self, canvas, all_lmks, all_scores):
        H, W, C = canvas.shape
        for lmks, scores in zip(all_lmks, all_scores):
            for lmk, score in zip(lmks, scores):
                x, y = lmk
                x = int(x * W)
                y = int(y * H)
                conf = int(score * 255)
                if x > eps and y > eps:
                    cv2.circle(canvas, (x, y), 3, (conf, conf, conf), thickness=-1)
        return canvas

    def draw_pose(self, pose, H, W, ref_w=2160):
        """vis dwpose outputs

        Args:
            pose (List): DWposeDetector outputs in dwpose_detector.py
            H (int): height
            W (int): width
            ref_w (int, optional) Defaults to 2160.

        Returns:
            np.ndarray: image pixel value in RGB mode
        """
        bodies = pose['bodies']
        faces = pose['faces']
        hands = pose['hands']
        candidate = bodies['candidate']
        subset = bodies['subset']

        sz = min(H, W)
        sr = (ref_w / sz) if sz != ref_w else 1

        ########################################## create zero canvas ##################################################
        canvas = np.zeros(shape=(int(H*sr), int(W*sr), 3), dtype=np.uint8)

        ########################################### draw body pose #####################################################
        canvas = self.draw_bodypose(canvas, candidate, subset, score=bodies['score'])

        ########################################### draw hand pose #####################################################
        canvas = self.draw_handpose(canvas, hands, pose['hands_score'])

        ########################################### draw face pose #####################################################
        canvas = self.draw_facepose(canvas, faces, pose['faces_score'])

        return cv2.cvtColor(cv2.resize(canvas, (W, H)), cv2.COLOR_BGR2RGB).transpose(2, 0, 1)

    def inverse_transform(self, x):
        mean = torch.tensor([0.5, 0.5, 0.5]).view(3, 1, 1).to(device=self.device) # 均值是 [0.5, 0.5, 0.5]
        std = torch.tensor([0.5, 0.5, 0.5]).view(3, 1, 1).to(device=self.device)  # 标准差是 [0.5, 0.5, 0.5]
        x = x * std + mean  # 反向归一化
        x = x * 255.0  # 恢复到 [0, 255] 范围
        return x

    def get_the_video_pose(self, video_poses):

        # new video_pose [B, C, F, H, W][1, 3, 81, 480, 832]
        video_poses = video_poses.permute(0,2,1,3,4)
        # vidoe_pose [B, F, C, H, W] [1, 49, 3, 512, 288]
        video_poses = video_poses.squeeze(0) # [F, C, H, W] [49, 3, 512, 288]
        # here we need to do inverse transform 
        # video_pose = torch.stack([inverse_transform(frame) for frame in video_poses], dim=0)
        video_pose = torch.stack([self.inverse_transform(frame) for frame in video_poses])
        video_pose = video_pose.permute(0,2,3,1) # [F, H, W, C] [49, 512, 288,3]
        frames, height, width, _ = video_pose.shape


        # we first get the ref slices
        ref_slices = video_pose[0] # [H, W, C] [512, 288, 3]
        ref_slices_numpy = ref_slices.cpu().numpy() # (1280, 720, 3) unit 8 numpy 数组
        ref_pose = dwpose_detector_aligned(ref_slices_numpy) # is ok


        ref_keypoint_id = [0, 1, 2, 5, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17]
        ref_keypoint_id = [i for i in ref_keypoint_id \
            if len(ref_pose['bodies']['subset']) > 0 and ref_pose['bodies']['subset'][0][i] >= .0]
        ref_body = ref_pose['bodies']['candidate'][ref_keypoint_id]

        detected_poses = []
        detected_bodies_list = []
        # we detect all the pose
        for f in range(len(video_pose)):
            driven_image = video_pose[f] # [H, W, C] [512, 288, 3]
            driven_image_numpy = driven_image.cpu().numpy()
            driven_pose = dwpose_detector_aligned(driven_image_numpy)
            detected_poses.append(driven_pose)

                # 若检测成功且有18个关键点
            if driven_pose and \
            'bodies' in driven_pose and \
            'candidate' in driven_pose['bodies'] and \
            driven_pose['bodies']['candidate'].shape[0] == 18:
                detected_bodies_list.append(driven_pose['bodies']['candidate'][ref_keypoint_id])
            else:
                # 如果失败，插入一个全0数组
                detected_bodies_list.append(np.full((len(ref_keypoint_id), 2), 0))
        
        # 转为 ndarray： [num_frames, num_keypoints, 2] [21, 14, 2]
        detected_bodies = np.stack(detected_bodies_list)


        # 我们需要在这个地方，一旦上述的身体检测为我们自己设计的全0数组，直接在下面
        if np.all(detected_bodies == 0):
            detected_maps = torch.zeros(21, 3, 480, 832, device='cuda')  # 创建在 GPU 上
            return detected_maps
        else:
            ay, by = np.polyfit(detected_bodies[:, :, 1].flatten(), np.tile(ref_body[:, 1], len(detected_bodies)), 1)
            fh = height
            fw = width
            ax = ay / (fh / fw / height * width)
            bx = np.mean(np.tile(ref_body[:, 0], len(detected_bodies)) - detected_bodies[:, :, 0].flatten() * ax)
            a = np.array([ax, ay])
            b = np.array([bx, by])

            output_pose = []
            # pose rescale
            for detected_pose in detected_poses:
                detected_pose['bodies']['candidate'] = detected_pose['bodies']['candidate'] * a + b
                detected_pose['faces'] = detected_pose['faces'] * a + b
                detected_pose['hands'] = detected_pose['hands'] * a + b
                im = self.draw_pose(detected_pose, height, width)
                output_pose.append(np.array(im))

            detected_maps = np.stack(output_pose)
            # we draw the photo
            # this loc we need to test the frames is ok
            if False:
                print("we draw the frames to evaluate we get the real pose")
                poses_folder_path = "/home/yangyiran/data/human/vis"
                os.makedirs(poses_folder_path, exist_ok=True)
                for i in range(detected_maps.shape[0]):
                    pose_image = np.transpose(detected_maps[i], (1, 2, 0))
                    # pose_image = detected_maps[i]
                    pose_save_path = os.path.join(poses_folder_path, f"frame_{i}.png")
                    cv2.imwrite(pose_save_path, pose_image)

            detected_maps = torch.from_numpy(detected_maps).cuda()
            return detected_maps

    def get_the_video_pose_bk(self, video_poses):

        # new video_pose [B, C, F, H, W][1, 3, 81, 480, 832]
        video_poses = video_poses.permute(0,2,1,3,4)
        # vidoe_pose [B, F, C, H, W] [1, 49, 3, 512, 288]
        video_poses = video_poses.squeeze(0) # [F, C, H, W] [49, 3, 512, 288]
        # here we need to do inverse transform 
        # video_pose = torch.stack([inverse_transform(frame) for frame in video_poses], dim=0)
        video_pose = torch.stack([self.inverse_transform(frame) for frame in video_poses])
        video_pose = video_pose.permute(0,2,3,1) # [F, H, W, C] [49, 512, 288,3]
        frames, height, width, _ = video_pose.shape


        # we first get the ref slices
        ref_slices = video_pose[0] # [H, W, C] [512, 288, 3]
        ref_slices_numpy = ref_slices.cpu().numpy() # (1280, 720, 3) unit 8 numpy 数组
        ref_pose = dwpose_detector_aligned(ref_slices_numpy) # is ok


        ref_keypoint_id = [0, 1, 2, 5, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17]
        ref_keypoint_id = [i for i in ref_keypoint_id \
            if len(ref_pose['bodies']['subset']) > 0 and ref_pose['bodies']['subset'][0][i] >= .0]
        ref_body = ref_pose['bodies']['candidate'][ref_keypoint_id]

        detected_poses = []
        # we detect all the pose
        for f in range(len(video_pose)):
            driven_image = video_pose[f] # [H, W, C] [512, 288, 3]
            driven_image_numpy = driven_image.cpu().numpy()
            driven_pose = dwpose_detector_aligned(driven_image_numpy)
            detected_poses.append(driven_pose)

        detected_bodies = np.stack(
            [p['bodies']['candidate'] for p in detected_poses if p['bodies']['candidate'].shape[0] == 18])[:,ref_keypoint_id]
        ay, by = np.polyfit(detected_bodies[:, :, 1].flatten(), np.tile(ref_body[:, 1], len(detected_bodies)), 1)
        fh = height
        fw = width
        ax = ay / (fh / fw / height * width)
        bx = np.mean(np.tile(ref_body[:, 0], len(detected_bodies)) - detected_bodies[:, :, 0].flatten() * ax)
        a = np.array([ax, ay])
        b = np.array([bx, by])

        output_pose = []
        # pose rescale
        for detected_pose in detected_poses:
            detected_pose['bodies']['candidate'] = detected_pose['bodies']['candidate'] * a + b
            detected_pose['faces'] = detected_pose['faces'] * a + b
            detected_pose['hands'] = detected_pose['hands'] * a + b
            im = self.draw_pose(detected_pose, height, width)
            output_pose.append(np.array(im))

        detected_maps = np.stack(output_pose)

        # we draw the photo
        # this loc we need to test the frames is ok
        if False:
            print("we draw the frames to evaluate we get the real pose")
            poses_folder_path = "/home/yangyiran/data/human/vis"
            os.makedirs(poses_folder_path, exist_ok=True)
            for i in range(detected_maps.shape[0]):
                pose_image = np.transpose(detected_maps[i], (1, 2, 0))
                # pose_image = detected_maps[i]
                pose_save_path = os.path.join(poses_folder_path, f"frame_{i}.png")
                cv2.imwrite(pose_save_path, pose_image)

        detected_maps = torch.from_numpy(detected_maps).cuda()
        return detected_maps

    def downsample_video_temporally(self, video: torch.Tensor, target_frames: int) -> torch.Tensor:
        """
        对视频 tensor 在时间维度（第3维）进行均匀下采样到 target_frames 帧。
        
        参数：
            video: torch.Tensor，形状为 [B, C, T, H, W]
            target_frames: int，目标帧数

        返回：
            torch.Tensor，形状为 [B, C, target_frames, H, W]
        """
        B, C, T, H, W = video.shape
        if target_frames >= T:
            raise ValueError(f"目标帧数 {target_frames} 必须小于原始帧数 {T}")
        
        # 计算采样索引（等间隔取值）
        indices = torch.linspace(0, T - 1, target_frames).long()
        
        # 选择对应帧
        video_downsampled = video[:, :, indices, :, :]
        return video_downsampled


def parse_args():
    parser = argparse.ArgumentParser(description="Simple example of a training script.")
    parser.add_argument(
        "--task",
        type=str,
        default="data_process",
        required=True,
        choices=["data_process", "train"],
        help="Task. `data_process` or `train`.",
    )
    parser.add_argument(
        "--dataset_path",
        type=str,
        default=None,
        required=True,
        help="The path of the Dataset.",
    )
    parser.add_argument(
        "--output_path",
        type=str,
        default="./",
        help="Path to save the model.",
    )
    parser.add_argument(
        "--text_encoder_path",
        type=str,
        default=None,
        help="Path of text encoder.",
    )
    parser.add_argument(
        "--image_encoder_path",
        type=str,
        default=None,
        help="Path of image encoder.",
    )
    parser.add_argument(
        "--vae_path",
        type=str,
        default=None,
        help="Path of VAE.",
    )
    parser.add_argument(
        "--dit_path",
        type=str,
        default=None,
        help="Path of DiT.",
    )
    parser.add_argument(
        "--pose_path",
        type=str,
        default=None,
        help="Path of pose_net.",
    )
    parser.add_argument(
        "--tiled",
        default=False,
        action="store_true",
        help="Whether enable tile encode in VAE. This option can reduce VRAM required.",
    )
    parser.add_argument(
        "--tile_size_height",
        type=int,
        default=34,
        help="Tile size (height) in VAE.",
    )
    parser.add_argument(
        "--tile_size_width",
        type=int,
        default=34,
        help="Tile size (width) in VAE.",
    )
    parser.add_argument(
        "--tile_stride_height",
        type=int,
        default=18,
        help="Tile stride (height) in VAE.",
    )
    parser.add_argument(
        "--tile_stride_width",
        type=int,
        default=16,
        help="Tile stride (width) in VAE.",
    )
    parser.add_argument(
        "--steps_per_epoch",
        type=int,
        default=500,
        help="Number of steps per epoch.",
    )
    parser.add_argument(
        "--num_frames",
        type=int,
        default=81,
        help="Number of frames.",
    )
    parser.add_argument(
        "--height",
        type=int,
        default=480,
        help="Image height.",
    )
    parser.add_argument(
        "--width",
        type=int,
        default=832,
        help="Image width.",
    )
    parser.add_argument(
        "--dataloader_num_workers",
        type=int,
        default=1,
        help="Number of subprocesses to use for data loading. 0 means that the data will be loaded in the main process.",
    )
    parser.add_argument(
        "--learning_rate",
        type=float,
        default=1e-5,
        help="Learning rate.",
    )
    parser.add_argument(
        "--accumulate_grad_batches",
        type=int,
        default=1,
        help="The number of batches in gradient accumulation.",
    )
    parser.add_argument(
        "--max_epochs",
        type=int,
        default=1,
        help="Number of epochs.",
    )
    parser.add_argument(
        "--lora_target_modules",
        type=str,
        default="q,k,v,o,ffn.0,ffn.2",
        help="Layers with LoRA modules.",
    )
    parser.add_argument(
        "--init_lora_weights",
        type=str,
        default="kaiming",
        choices=["gaussian", "kaiming"],
        help="The initializing method of LoRA weight.",
    )
    parser.add_argument(
        "--training_strategy",
        type=str,
        default="auto",
        choices=["auto", "deepspeed_stage_1", "deepspeed_stage_2", "deepspeed_stage_3"],
        help="Training strategy",
    )
    parser.add_argument(
        "--lora_rank",
        type=int,
        default=4,
        help="The dimension of the LoRA update matrices.",
    )
    parser.add_argument(
        "--lora_alpha",
        type=float,
        default=4.0,
        help="The weight of the LoRA update matrices.",
    )
    parser.add_argument(
        "--use_gradient_checkpointing",
        default=False,
        action="store_true",
        help="Whether to use gradient checkpointing.",
    )
    parser.add_argument(
        "--use_gradient_checkpointing_offload",
        default=False,
        action="store_true",
        help="Whether to use gradient checkpointing offload.",
    )
    parser.add_argument(
        "--train_architecture",
        type=str,
        default="lora",
        choices=["lora", "full"],
        help="Model structure to train. LoRA training or full training.",
    )
    parser.add_argument(
        "--pretrained_lora_path",
        type=str,
        default=None,
        help="Pretrained LoRA path. Required if the training is resumed.",
    )
    parser.add_argument(
        "--use_swanlab",
        default=False,
        action="store_true",
        help="Whether to use SwanLab logger.",
    )
    parser.add_argument(
        "--swanlab_mode",
        default=None,
        help="SwanLab mode (cloud or local).",
    )
    args = parser.parse_args()
    return args


def data_process(args):
    dataset = TextVideoDataset(
        args.dataset_path,
        os.path.join(args.dataset_path, "metadata.csv"),
        max_num_frames=args.num_frames,
        frame_interval=1,
        num_frames=args.num_frames,
        height=args.height,
        width=args.width,
        is_i2v=args.image_encoder_path is not None
    )
    dataloader = torch.utils.data.DataLoader(
        dataset,
        shuffle=False,
        batch_size=1,
        num_workers=args.dataloader_num_workers
    )
    model = LightningModelForDataProcess(
        text_encoder_path=args.text_encoder_path,
        image_encoder_path=args.image_encoder_path,
        vae_path=args.vae_path,
        tiled=args.tiled,
        tile_size=(args.tile_size_height, args.tile_size_width),
        tile_stride=(args.tile_stride_height, args.tile_stride_width),
    )
    trainer = pl.Trainer(
        accelerator="gpu",
        devices="auto",
        default_root_dir=args.output_path,
    )
    trainer.test(model, dataloader)



def train(args):
    dataset = TensorDataset(
        args.dataset_path,
        os.path.join(args.dataset_path, "metadata.csv"),
        steps_per_epoch=args.steps_per_epoch,
    )
    dataloader = torch.utils.data.DataLoader(
        dataset,
        shuffle=True,
        batch_size=1,
        num_workers=args.dataloader_num_workers
    )
    model = LightningModelForTrain(
        dit_path=args.dit_path,
        pose_path=args.pose_path,
        learning_rate=args.learning_rate,
        train_architecture=args.train_architecture,
        lora_rank=args.lora_rank,
        lora_alpha=args.lora_alpha,
        lora_target_modules=args.lora_target_modules,
        init_lora_weights=args.init_lora_weights,
        use_gradient_checkpointing=args.use_gradient_checkpointing,
        use_gradient_checkpointing_offload=args.use_gradient_checkpointing_offload,
        pretrained_lora_path=args.pretrained_lora_path,
    )
    if args.use_swanlab:
        from swanlab.integration.pytorch_lightning import SwanLabLogger
        swanlab_config = {"UPPERFRAMEWORK": "DiffSynth-Studio"}
        swanlab_config.update(vars(args))
        swanlab_logger = SwanLabLogger(
            project="wan", 
            name="wan",
            config=swanlab_config,
            mode=args.swanlab_mode,
            logdir=os.path.join(args.output_path, "swanlog"),
        )
        logger = [swanlab_logger]
    else:
        logger = None
    trainer = pl.Trainer(
        max_epochs=args.max_epochs,
        accelerator="gpu",
        devices="auto",
        precision="bf16",
        strategy=args.training_strategy,
        default_root_dir=args.output_path,
        accumulate_grad_batches=args.accumulate_grad_batches,
        callbacks=[pl.pytorch.callbacks.ModelCheckpoint(save_top_k=-1)],
        logger=logger,
    )
    trainer.fit(model, dataloader)


if __name__ == '__main__':
    args = parse_args()
    if args.task == "data_process":
        data_process(args)
    elif args.task == "train":
        train(args)
