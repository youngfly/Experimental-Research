import torch
import os
import torch.nn as nn
import torch.nn.init as init
from torch.cuda.amp import custom_bwd, custom_fwd
from torch.autograd.function import Function, once_differentiable
import einops
import math
import warnings
import matplotlib.pyplot as plt
import torch.nn.functional as F

# ---------------------------------------------------------------------------
# Self-contained replacements for the *optional* `mmcv` / `mmengine` deps that
# the Deformable-Attention fusion (FusionModel2) was originally written
# against. They are re-implemented in pure PyTorch so the deformable fusion
# mode runs WITHOUT installing mmcv's CUDA extension. This is what makes the
# Deformable Cross-Attention fusion actually executable on top
# of the PosFusion (Wan) pipeline.
#   - constant_init / xavier_init : parameter initializers
#   - build_norm_layer / build_feedforward_network / build_conv_layer : the
#     config-driven builder shims (interface-compatible with mmcv)
#   - multi_scale_deformable_attn_pytorch : the reference attention kernel
# If you later install mmcv and want the faster CUDA kernel, delete this block
# and restore the `ext_module` imports instead.
# ---------------------------------------------------------------------------
def constant_init(module, val, bias=0.0):
    if hasattr(module, "weight") and module.weight is not None:
        nn.init.constant_(module.weight, val)
    if hasattr(module, "bias") and module.bias is not None:
        nn.init.constant_(module.bias, bias)


def xavier_init(module, distribution="uniform", bias=0.0, **kwargs):
    for name, param in module.named_parameters():
        if "weight" in name:
            if distribution == "uniform":
                nn.init.xavier_uniform_(param)
            else:
                nn.init.xavier_normal_(param)
        elif "bias" in name:
            nn.init.constant_(param, bias)


def build_norm_layer(cfg, dim):
    # mmcv.build_norm_layer returns (norm, name); we keep the same interface.
    return nn.LayerNorm(dim), cfg.get("type", "LN")


class _FFN(nn.Module):
    """Minimal 2-layer FFN equivalent to mmcv's `FFN` (residual add)."""
    def __init__(self, embed_dims, feedforward_channels, act_cfg=None, ffn_drop=0.0):
        super().__init__()
        self.fc1 = nn.Linear(embed_dims, feedforward_channels)
        self.fc2 = nn.Linear(feedforward_channels, embed_dims)
        self.activate = nn.ReLU(inplace=True)
        self.dropout = nn.Dropout(ffn_drop)

    def forward(self, x, residual=None):
        if residual is None:
            residual = x
        x = self.fc1(x)
        x = self.activate(x)
        x = self.dropout(x)
        x = self.fc2(x)
        x = self.dropout(x)
        return residual + x


def build_feedforward_network(cfg):
    return _FFN(cfg["embed_dims"], cfg["feedforward_channels"],
                cfg.get("act_cfg"), cfg.get("ffn_drop", 0.0))


def build_conv_layer(cfg, *args, **kwargs):
    # Only "Conv2d" is used by the fusion modules.
    return nn.Conv2d(*args, **kwargs)


def multi_scale_deformable_attn_pytorch(value, value_spatial_shapes,
                                        sampling_locations, attention_weights):
    """Pure-PyTorch reference implementation of multi-scale deformable attention.

    Shapes:
        value               (bs, num_keys, num_heads, embed_dims // num_heads)
        value_spatial_shapes(num_levels, 2) -> (H, W)
        sampling_locations  (bs, num_queries, num_heads, num_levels, num_points, 2)
        attention_weights   (bs, num_queries, num_heads, num_levels, num_points)
    Returns:
        output              (bs, num_queries, embed_dims)
    """
    bs, _, num_heads, embed_dims = value.shape
    _, num_queries, _, num_levels, num_points, _ = sampling_locations.shape
    value_list = value.split([int(H * W) for H, W in value_spatial_shapes], dim=1)
    sampling_grids = 2 * sampling_locations - 1
    sampling_value_list = []
    for level, shape in enumerate(value_spatial_shapes):
        H, W = int(shape[0]), int(shape[1])
        value_l_ = value_list[level].flatten(2).transpose(1, 2).reshape(
            bs * num_heads, embed_dims, H, W)
        sampling_grid_l_ = sampling_grids[:, :, :, level].transpose(1, 2).flatten(0, 1)
        sampling_value_l_ = F.grid_sample(
            value_l_, sampling_grid_l_, mode="bilinear",
            padding_mode="zeros", align_corners=False)
        sampling_value_list.append(sampling_value_l_)
    attention_weights = attention_weights.transpose(1, 2).reshape(
        bs * num_heads, 1, num_queries, num_levels * num_points)
    output = (torch.stack(sampling_value_list, dim=-2).flatten(-2) * attention_weights).sum(-1)
    output = output.view(bs, num_heads * embed_dims, num_queries)
    output = output.transpose(1, 2).flatten(2)
    return output

os.environ["WANDB_MODE"] = "disabled"
import torch.nn.init as init

def mkdir(path):
    isexists = os.path.exists(path)
    if not isexists:
        os.makedirs(path)
        print("file makes successfully")
    else:
        print("file is exist")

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

def vis_feature(heatmaps, path, name):
    heatmaps = heatmaps.squeeze(0)
    f, c, h, w = heatmaps.size()
    mkdir(path)
    for i in range (f):
        plt.xticks(())
        plt.yticks(())
        heatmap = torch.sum(heatmaps[i], dim=0).cpu().clone().detach().to(torch.float32).numpy()
        plt.imshow(heatmap, interpolation='bilinear', cmap='rainbow')
        plt.xticks(())
        plt.yticks(())
        pic_name = path + "/{}_{}.jpg".format(i, name)
        plt.savefig(pic_name, bbox_inches='tight', pad_inches=-0.1)
        plt.close("all")

# 下采样网络
class TemporalChannelReducer(nn.Module):
    def __init__(self, in_channels=320, out_channels=64):
        super(TemporalChannelReducer, self).__init__()
        
        self.conv3d = nn.Conv3d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=1,     # 仅降维通道，不改变 T/W/H
            stride=1,
            padding=0,
            bias=False         # 因为 BatchNorm3d 已有 bias
        )
        self.bn = nn.BatchNorm3d(out_channels)
        self.relu = nn.ReLU(inplace=True)

        self._init_weights()  # 初始化权重

    def _init_weights(self):
        # Kaiming 初始化（适用于 ReLU）
        init.kaiming_normal_(self.conv3d.weight, mode='fan_out', nonlinearity='relu')

    def forward(self, x):  # 输入: [C, T, W, H]      # -> [1, C, T, W, H]
        x = self.conv3d(x)        # -> [1, out_channels, T, W, H]
        x = self.bn(x)
        x = self.relu(x)    # -> [out_channels, T, W, H]
        return x

# 融合模块, 最基本的融合, 直接特征相加
class FusionModel(nn.Module):
    def __init__(self, embed_dims=16):  
        super(FusionModel, self).__init__()
        self.embed_dims = embed_dims

    def forward(self, query, key):
        query = query + key
        return query

class FusionBlock(nn.Module):
    def __init__(self, embed_dims=16):  #[1, 13, 16, 64, 36]
        super(FusionBlock, self).__init__()
        self.embed_dims = embed_dims
        # todo attention module
        self.attention = Deformable_AT()

        # todo norm module
        norm_cfg = dict(type='LN')
        self.norm1 = build_norm_layer(norm_cfg, self.embed_dims)[1]
        self.norm2 = build_norm_layer(norm_cfg, self.embed_dims)[1]

        # todo ffn module
        ffn_cfgs = dict(
            type='FFN',
            embed_dims=256,
            feedforward_channels=1024,
            num_fcs=2,
            ffn_drop=0.,
            act_cfg=dict(type='ReLU', inplace=True))
        # todo we just build one layer ffn
        self.ffns = build_feedforward_network(ffn_cfgs)

    def forward(self, query, key, bev_pos, ref_2d):
        # todo change the shape
        bs, embeding_c, H, W = query.shape
        # todo (2, 256, 180, 180)-> (2, 256, 180*180).
        query = query.reshape(query.shape[0], query.shape[1], -1)
        # todo (2, 256, 180*180)-> (2, 180*180, 256).
        query = query.permute(0, 2, 1)
        # todo (2, 256, 180, 180)-> (2, 256, 180*180).
        key = key.reshape(key.shape[0], key.shape[1], -1)
        # todo (2, 256, 180*180)-> (2, 180*180, 256).
        key = key.permute(0, 2, 1)

        # todo attention and add itself
        query = self.attention(query, key, key, None, query_pos=bev_pos, key_pos=bev_pos,
                             reference_points=ref_2d,
                             spatial_shapes=torch.tensor([[H, W]], device=query.device),
                             level_start_index=torch.tensor([0], device=query.device))
        identity = query
        # todo norm
        query = self.norm1(query)

        # todo ffn and add
        query = self.ffns(query, identity)

        # todo norm
        query = self.norm2(query)

        # todo change the shape
        # todo (2, 180*180, 256) ->(2, 256, 180, 180) final
        query = query.permute(0, 2, 1)
        query = query.reshape(bs, embeding_c, H, W)

        return query

class FusionModel2(nn.Module):
    def __init__(self, embed_dim=16):
        super().__init__()
        self.embed_dim =  embed_dim
        self.bn_momentum = 0.1  # referenced by init_weights
        self.positional_encoding  = SinePositionalEncoding(num_feats= embed_dim /2, temperature=10000, normalize=True, scale=None)
        

        # todo fusion former layer
        self.C2L = Fusionformerlayer()
        # self.C2C = Fusionformerlayer()
        self.L2C = Fusionformerlayer()
        # self.L2L = Fusionformerlayer()

        self.mix_fea = build_conv_layer(dict(type="Conv2d"), self.embed_dim * 2, self.embed_dim,
            kernel_size=3, padding=1, bias='auto',)

        self.init_weights()

    def init_weights(self):
        for m in self.modules():
            if isinstance(m, (nn.BatchNorm2d, nn.BatchNorm1d)):
                m.momentum = self.bn_momentum

    def get_reference_points(self, H, W, Z=8,
                             num_points_in_pillar=4, dim='3d', bs=1,
                             device='cuda', dtype=torch.float):
        """Get the reference points used in SCA and TSA.
        Args:
            H, W: spatial shape of bev.
            Z: hight of pillar.
            D: sample D points uniformly from each pillar.
            device (obj:`device`): The device where
                reference_points should be.
        Returns:
            Tensor: reference points used in decoder, has \
                shape (bs, num_keys, num_levels, 2).
        """

        # reference points in 3D space, used in spatial cross-attention (SCA)
        if dim == '3d':
            zs = torch.linspace(0.5, Z - 0.5, num_points_in_pillar, dtype=dtype,
                                device=device).view(-1, 1, 1).expand(num_points_in_pillar, H, W) / Z
            xs = torch.linspace(0.5, W - 0.5, W, dtype=dtype,
                                device=device).view(1, 1, W).expand(num_points_in_pillar, H, W) / W
            ys = torch.linspace(0.5, H - 0.5, H, dtype=dtype,
                                device=device).view(1, H, 1).expand(num_points_in_pillar, H, W) / H
            ref_3d = torch.stack((xs, ys, zs), -1)
            ref_3d = ref_3d.permute(0, 3, 1, 2).flatten(2).permute(0, 2, 1)
            ref_3d = ref_3d[None].repeat(bs, 1, 1, 1)
            return ref_3d

        # reference points on 2D bev plane, used in temporal self-attention (TSA).
        elif dim == '2d':
            ref_y, ref_x = torch.meshgrid(
                torch.linspace(
                    0.5, H - 0.5, H, dtype=dtype, device=device),
                torch.linspace(
                    0.5, W - 0.5, W, dtype=dtype, device=device)
            )
            ref_y = ref_y.reshape(-1)[None] / H
            ref_x = ref_x.reshape(-1)[None] / W
            ref_2d = torch.stack((ref_x, ref_y), -1)
            ref_2d = ref_2d.repeat(bs, 1, 1).unsqueeze(2)
            return ref_2d

    def forward(self, poses, videos):

        # todo get the bev_pos
        bs, embeding_c, H, W = poses.shape
        ref_2d = self.get_reference_points(
            H, W, dim='2d', bs=poses.size(0), device=poses.device, dtype=poses.dtype)  # todo [2, 32400, 1, 2] [13, 2304, 1, 2]
        
        dtype = poses.dtype
        bev_mask = torch.zeros((len(poses), H, W), device=poses.device).to(dtype) # todo [2, 180, 180] [13, 64, 36]
        bev_pos = self.positional_encoding(bev_mask).to(dtype) # todo [2, 256, 180, 180] [13, 32, 64, 36]
        bev_pos = bev_pos.flatten(2).permute(2, 0, 1) # todo [32400, 2, 256]  [2304, 13, 32]
        bev_pos = bev_pos.permute(1, 0, 2) # todo [2, 32400, 256] [13, 2304, 32]

        C2L = self.C2L(poses, videos , bev_pos, ref_2d)
        L2C = self.L2C(videos , poses, bev_pos, ref_2d)


        device = poses.device
        self.mix_fea = self.mix_fea.to(device)
        mix_fea = self.mix_fea((torch.cat((C2L, L2C), dim=1)))

        # vis_path = '/home/yangyiran/code/Posfusion/training/fea_vis'
        # vis_feature(heatmaps=C2L, path = vis_path, name="C2L")
        # vis_feature(heatmaps=L2C, path = vis_path, name="L2C")
        # vis_feature(heatmaps=mix_fea, path = vis_path, name="mix_fea")
        # vis_feature(heatmaps=poses, path = vis_path, name="poses")
        # vis_feature(heatmaps=videos, path = vis_path, name="videos")
        return mix_fea

class FusionModel3(nn.Module):
    def __init__(self, embed_dim=16):
        super().__init__()
        self.embed_dim =  embed_dim
        self.weight = 1

    def forward(self, poses, videos):
        poses_weight = poses.sigmoid()
        videos_fuse = videos * (1 + poses_weight * self.weight)
        # print_tensor_statistics(videos)
        # print_tensor_statistics(poses_weight)
        # print_tensor_statistics(videos_fuse)
        # exit()

        # vis_path = '/home/yangyiran/code/yyr_reserach/wan/fea_vis'
        # vis_feature(heatmaps=poses, path = vis_path, name="poses")
        # vis_feature(heatmaps=videos, path = vis_path, name="videos")
        # vis_feature(heatmaps=poses_weight, path = vis_path, name="poses_weight")
        # vis_feature(heatmaps=videos_fuse, path = vis_path, name="videos_fuse")
        # exit()

        return videos_fuse

class SinePositionalEncoding(nn.Module):
    def __init__(self, num_feats, temperature=10000, normalize=False, scale=None):
        super(SinePositionalEncoding, self).__init__()
        self.num_feats = num_feats
        self.temperature = temperature
        self.normalize = normalize
        self.scale = scale or 2 * math.pi

    def forward(self, mask):
        """
        Args:
            mask (Tensor): [batch_size, height, width] 的张量，值为 0 表示遮挡。
        
        Returns:
            Tensor: 位置编码，形状为 [batch_size, num_feats * 2, height, width]
        """
        assert mask.dim() == 3, "Input mask must have shape [batch_size, height, width]"

        batch_size, height, width = mask.shape
        mask = mask.float()
        not_mask = mask > 0  # 将 mask 转换为布尔类型，True 表示非遮挡区域

        # 处理全零的 mask，提供默认网格坐标
        if not not_mask.any():
            y_embed = torch.arange(height, dtype=torch.float32, device=mask.device).unsqueeze(1).expand(-1, width)
            x_embed = torch.arange(width, dtype=torch.float32, device=mask.device).unsqueeze(0).expand(height, -1)
            y_embed = y_embed.unsqueeze(0).repeat(batch_size, 1, 1)
            x_embed = x_embed.unsqueeze(0).repeat(batch_size, 1, 1)
        else:
            # 正常计算累积坐标
            y_embed = not_mask.cumsum(1, dtype=torch.float32)
            x_embed = not_mask.cumsum(2, dtype=torch.float32)

        if self.normalize:
            eps = 1e-6
            y_embed = y_embed / (y_embed[:, -1:, :] + eps) * self.scale
            x_embed = x_embed / (x_embed[:, :, -1:] + eps) * self.scale

        dim_t = torch.arange(self.num_feats, dtype=torch.float32, device=mask.device)
        dim_t = self.temperature ** (2 * (dim_t // 2) / self.num_feats)

        pos_x = x_embed[:, :, :, None] / dim_t
        pos_y = y_embed[:, :, :, None] / dim_t

        pos_x = torch.stack((pos_x[:, :, :, 0::2].sin(), pos_x[:, :, :, 1::2].cos()), dim=4).flatten(3)
        pos_y = torch.stack((pos_y[:, :, :, 0::2].sin(), pos_y[:, :, :, 1::2].cos()), dim=4).flatten(3)

        pos = torch.cat((pos_y, pos_x), dim=3).permute(0, 3, 1, 2)
        return pos

# deformable attention
class Deformable_AT(nn.Module):
    def __init__(self,
                 embed_dims=16,
                 num_heads=8,
                 num_levels=1,
                 num_points=4,
                 num_bev_queue=1,
                 im2col_step=64,
                 dropout=0.1,
                 batch_first=True,
                 norm_cfg=None,
                 init_cfg=None,
                 operation=None):
        super(Deformable_AT, self).__init__()
        if embed_dims % num_heads != 0:
            raise ValueError(f'embed_dims must be divisible by num_heads, '
                             f'but got {embed_dims} and {num_heads}')
        dim_per_head = embed_dims // num_heads
        self.norm_cfg = norm_cfg
        self.dropout = nn.Dropout(dropout)
        self.batch_first = batch_first
        self.fp16_enabled = False
        self.operation = operation
        # you'd better set dim_per_head to a power of 2
        # which is more efficient in the CUDA implementation
        def _is_power_of_2(n):
            if (not isinstance(n, int)) or (n < 0):
                raise ValueError(
                    'invalid input for _is_power_of_2: {} (type: {})'.format(
                        n, type(n)))
            return (n & (n - 1) == 0) and n != 0

        if not _is_power_of_2(dim_per_head):
            warnings.warn(
                "You'd better set embed_dims in "
                'MultiScaleDeformAttention to make '
                'the dimension of each attention head a power of 2 '
                'which is more efficient in our CUDA implementation.')

        self.im2col_step = im2col_step
        self.embed_dims = embed_dims
        self.num_levels = num_levels
        self.num_heads = num_heads
        self.num_points = num_points
        self.num_bev_queue = num_bev_queue
        # todo generatet the offsets
        self.sampling_offsets = nn.Linear(
            embed_dims*self.num_bev_queue, num_bev_queue*num_heads * num_levels * num_points * 2)
        # todo attention
        self.attention_weights = nn.Linear(embed_dims*self.num_bev_queue,
                                           num_bev_queue*num_heads * num_levels * num_points)
        self.value_proj = nn.Linear(embed_dims, embed_dims)
        self.output_proj = nn.Linear(embed_dims, embed_dims)
        self.init_weights()

    def init_weights(self):
        """Default initialization for Parameters of Module."""
        constant_init(self.sampling_offsets, 0.)
        thetas = torch.arange(
            self.num_heads,
            dtype=torch.float32) * (2.0 * math.pi / self.num_heads)
        grid_init = torch.stack([thetas.cos(), thetas.sin()], -1)
        grid_init = (grid_init /
                     grid_init.abs().max(-1, keepdim=True)[0]).view(
            self.num_heads, 1, 1,
            2).repeat(1, self.num_levels*self.num_bev_queue, self.num_points, 1)

        for i in range(self.num_points):
            grid_init[:, :, i, :] *= i + 1

        self.sampling_offsets.bias.data = grid_init.view(-1)
        constant_init(self.attention_weights, val=0., bias=0.)
        xavier_init(self.value_proj, distribution='uniform', bias=0.)
        xavier_init(self.output_proj, distribution='uniform', bias=0.)
        self._is_init = True

    def forward(self,
                query,
                key=None,
                value=None,
                identity=None,
                query_pos=None,
                key_padding_mask=None,
                reference_points=None,
                spatial_shapes=None,
                level_start_index=None,
                flag='decoder',
                **kwargs):

        # todo copy the it self (2, 180*180, 256).
        if identity is None:
            identity = query

        # todo add the position
        if query_pos is not None:
            query = query + query_pos

        # todo change to (bs, num_query ,embed_dims)
        bs,  num_query, embed_dims = query.shape
        _, num_value, _ = value.shape
        # todo keep the nums==h*w
        assert (spatial_shapes[:, 0] * spatial_shapes[:, 1]).sum() == num_value
        assert self.num_bev_queue == 1

        # todo concat the query and value with embedding dimension
        # query = torch.cat([value[:bs], query], -1)
        # todo project
        device = value.device
        self.value_proj = self.value_proj.to(device)
        value = self.value_proj(value)

        # todo not use
        if key_padding_mask is not None:
            value = value.masked_fill(key_padding_mask[..., None], 0.0)

        # todo reshape the value (2*1, 180*180, 8, 64)
        value = value.reshape(bs*self.num_bev_queue,
                              num_value, self.num_heads, -1)
        
        # todo sample-offset
        self.sampling_offsets = self.sampling_offsets.to(device)
        sampling_offsets = self.sampling_offsets(query)
        sampling_offsets = sampling_offsets.view(
            bs, num_query, self.num_heads,  self.num_bev_queue, self.num_levels, self.num_points, 2)
        
        # todo attention weight
        self.attention_weights = self.attention_weights.to(device)
        attention_weights = self.attention_weights(query).view(
            bs, num_query,  self.num_heads, self.num_bev_queue, self.num_levels * self.num_points)
        attention_weights = attention_weights.softmax(-1)
        attention_weights = attention_weights.view(bs, num_query,
                                                   self.num_heads,
                                                   self.num_bev_queue,
                                                   self.num_levels,
                                                   self.num_points)
        attention_weights = attention_weights.permute(0, 3, 1, 2, 4, 5)\
            .reshape(bs*self.num_bev_queue, num_query, self.num_heads, self.num_levels, self.num_points).contiguous()

        sampling_offsets = sampling_offsets.permute(0, 3, 1, 2, 4, 5, 6)\
            .reshape(bs*self.num_bev_queue, num_query, self.num_heads, self.num_levels, self.num_points, 2)
        # todo [2, 32400, 1, 2]
        if reference_points.shape[-1] == 2:
            offset_normalizer = torch.stack(
                [spatial_shapes[..., 1], spatial_shapes[..., 0]], -1)
            sampling_locations = reference_points[:, :, None, :, None, :] \
                + sampling_offsets \
                / offset_normalizer[None, None, None, :, None, :]
        elif reference_points.shape[-1] == 4:
            sampling_locations = reference_points[:, :, None, :, None, :2] \
                + sampling_offsets / self.num_points \
                * reference_points[:, :, None, :, None, 2:] \
                * 0.5
        else:
            raise ValueError(
                f'Last dim of reference_points must be'
                f' 2 or 4, but get {reference_points.shape[-1]} instead.')

        # todo calculate the attention
        # Note: originally this branch used mmcv's CUDA extension (ext_module).
        # We now always use the pure-PyTorch reference kernel so the module runs
        # without the mmcv C++ extension. The `level_start_index` arg is ignored
        # by the python kernel (single feature level here).
        output = multi_scale_deformable_attn_pytorch(
            value, spatial_shapes, sampling_locations, attention_weights)

        # todo (2, 180*180, 256)  the resdul is necessry
        self.output_proj = self.output_proj.to(device)
        output = self.output_proj(output)
        results = self.dropout(output) + identity
        return results

# fusionformer
class Fusionformerlayer(nn.Module):
    def __init__(self,
                 embed_dims =16):
        super(Fusionformerlayer, self).__init__()

        self.embed_dims = embed_dims
        # todo attention module
        self.attention = Deformable_AT()

        # todo norm module
        norm_cfg = dict(type='LN')
        self.norm1 = build_norm_layer(norm_cfg, self.embed_dims)[1]
        self.norm2 = build_norm_layer(norm_cfg, self.embed_dims)[1]

        # todo ffn module
        ffn_cfgs = dict(
            type='FFN',
            embed_dims=16,
            feedforward_channels=1024,
            num_fcs=2,
            ffn_drop=0.,
            act_cfg=dict(type='ReLU', inplace=True))
        # todo we just build one layer ffn
        self.ffns = build_feedforward_network(ffn_cfgs)

    def forward(self, query, key, bev_pos, ref_2d):
        # todo change the shape
        bs, embeding_c, H, W = query.shape
        # todo (2, 256, 180, 180)-> (2, 256, 180*180).
        query = query.reshape(query.shape[0], query.shape[1], -1)
        # todo (2, 256, 180*180)-> (2, 180*180, 256).
        query = query.permute(0, 2, 1)
        # todo (2, 256, 180, 180)-> (2, 256, 180*180).
        key = key.reshape(key.shape[0], key.shape[1], -1)
        # todo (2, 256, 180*180)-> (2, 180*180, 256).
        key = key.permute(0, 2, 1)

        device = query.device
        with torch.cuda.amp.autocast():
            # todo attention and add itself
            query = self.attention(query, key, key, None, query_pos=bev_pos, key_pos=bev_pos,
                                reference_points=ref_2d,
                                spatial_shapes=torch.tensor([[H, W]], device=query.device),
                                level_start_index=torch.tensor([0], device=query.device))
            identity = query
            # todo norm
            self.norm1 = self.norm1.to(device)
            query = self.norm1(query)

            # todo ffn and add
            self.ffns = self.ffns.to(device)
            query = self.ffns(query, identity)

            # todo norm
            self.norm2 = self.norm2.to(device)
            query = self.norm2(query)

        # todo change the shape
        # todo (2, 180*180, 256) ->(2, 256, 180, 180) final
        query = query.permute(0, 2, 1)
        query = query.reshape(bs, embeding_c, H, W)

        return query

# 定义一个残差块（Residual Block）
class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super(ResidualBlock, self).__init__()
        
        # 第一层卷积
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        
        # 第二层卷积
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1)
        self.bn2 = nn.BatchNorm2d(out_channels)
        
        # 跳跃连接部分：如果输入和输出的通道数不同或步长不为1，使用1x1卷积调整输入通道
        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride),
                nn.BatchNorm2d(out_channels)
            )

    def initialize_weights(self):
        """
        初始化网络中的权重和偏置
        使用 He 初始化方法为卷积层的权重进行初始化
        使用 Xavier 初始化方法为全连接层的权重进行初始化
        偏置初始化为0
        """
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                # 使用 He 初始化方法为卷积层初始化权重
                init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                # 为BatchNorm层的权重和偏置初始化
                init.constant_(m.weight, 1)
                init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                # 使用 Xavier 初始化方法为全连接层初始化权重
                init.xavier_normal_(m.weight)
                if m.bias is not None:
                    init.constant_(m.bias, 0)

    def forward(self, x):
        if x.ndim == 5:
            x = einops.rearrange(x, "b f c h w -> (b f) c h w")
        
        # 卷积 + 批归一化 + 激活
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        
        # 第二层卷积
        out = self.conv2(out)
        out = self.bn2(out)
        
        # 跳跃连接（加上输入）
        out += self.shortcut(x)
        out = self.relu(out)
        
        return out

# 定义ResNet网络结构
class ResNet(nn.Module):
    def __init__(self, num_output_channels=32):
        super(ResNet, self).__init__()
        
        # 初始卷积层，输入通道数为13，输出通道数为num_output_channels
        self.conv1 = nn.Conv2d(13, num_output_channels, kernel_size=7, stride=2, padding=3)
        self.bn1 = nn.BatchNorm2d(num_output_channels)
        self.relu = nn.ReLU(inplace=True)
        
        # 第一个残差块，输入输出通道相同
        self.layer1 = self._make_layer(num_output_channels, num_output_channels, 2, stride=1)  # 2个残差块
        # 第二个残差块，通道数翻倍
        self.layer2 = self._make_layer(num_output_channels, num_output_channels*2, 2, stride=2)  # 2个残差块
        # 第三个残差块，通道数再翻倍
        self.layer3 = self._make_layer(num_output_channels*2, num_output_channels*4, 2, stride=2)  # 2个残差块

        # 全局平均池化
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        
        # 全连接层，将通道数映射到目标输出（如分类任务的类别数）
        self.fc = nn.Linear(num_output_channels*4, num_output_channels)

        # 调用初始化函数
        self.initialize_weights()

    def _make_layer(self, in_channels, out_channels, num_blocks, stride):
        layers = []
        for _ in range(num_blocks):
            layers.append(ResidualBlock(in_channels, out_channels, stride))
            in_channels = out_channels  # 对于下一个残差块，输入通道变为输出通道
        return nn.Sequential(*layers)

    def forward(self, x):
        # 初始卷积层
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        
        # 通过3个残差块
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        
        # 全局平均池化
        x = self.avgpool(x)
        
        # 展平并通过全连接层
        x = torch.flatten(x, 1)  # 展平
        x = self.fc(x)
        
        return x

    def initialize_weights(self):
        """
        初始化网络中的权重和偏置
        使用 He 初始化方法为卷积层的权重进行初始化
        使用 Xavier 初始化方法为全连接层的权重进行初始化
        偏置初始化为0
        """
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                # 使用 He 初始化方法为卷积层初始化权重
                init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                # 为BatchNorm层的权重和偏置初始化
                init.constant_(m.weight, 1)
                init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                # 使用 Xavier 初始化方法为全连接层初始化权重
                init.xavier_normal_(m.weight)
                if m.bias is not None:
                    init.constant_(m.bias, 0)

# CBR resnet
class ConvBNReLU(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, dilation=1, groups=1,
                 norm_layer=nn.BatchNorm2d, activation_layer=nn.ReLU, bias='auto',
                 inplace=True, affine=True):
        super().__init__()
        padding = dilation * (kernel_size - 1) // 2
        self.use_norm = norm_layer is not None
        self.use_activation = activation_layer is not None
        if bias == 'auto':
            bias = not self.use_norm
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding,
                              dilation=dilation, groups=groups, bias=bias)
        if self.use_norm:
            self.bn = norm_layer(out_channels, affine=affine)
        if self.use_activation:
            self.activation = activation_layer(inplace=inplace)
        self.init_weights()

    def init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.xavier_uniform_(m.weight)
                if hasattr(m, 'bias') and m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, x):
        x = self.conv(x)
        if self.use_norm:
            x = self.bn(x)
        if self.use_activation:
            x = self.activation(x)
        return x
