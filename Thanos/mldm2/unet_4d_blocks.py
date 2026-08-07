# Copyright 2023 The HuggingFace Team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import torch
from torch import nn

from diffusers.models.transformers.transformer_2d import Transformer2DModel
from diffusers.models.transformers.transformer_temporal import TransformerTemporalModel
from .resnet_new import Downsample2D, ResnetBlock2D, TemporalConvLayer, Upsample2D

def get_down_block(
    down_block_type,
    num_layers,
    in_channels,
    out_channels,
    temb_channels,
    num_frames,
    add_downsample,
    resnet_eps,
    resnet_act_fn,
    attn_num_head_channels,
    # TODO: TODO: TODO: TODO: 
    audio_input_channel,
    audio_output_channel,
    audio_cross_attn_dim, 
    # TODO: TODO: TODO: TODO: 
    resnet_groups=None,
    cross_attention_dim=None,
    downsample_padding=None,
    dual_cross_attention=False,
    use_linear_projection=True,
    only_cross_attention=False,
    upcast_attention=False,
    resnet_time_scale_shift="default",
):
    if down_block_type == "DownBlock3D":
        return DownBlock3D(
            num_layers=num_layers,
            in_channels=in_channels,
            out_channels=out_channels,
            temb_channels=temb_channels,
            num_frames=num_frames,
            add_downsample=add_downsample,
            resnet_eps=resnet_eps,
            resnet_act_fn=resnet_act_fn,
            resnet_groups=resnet_groups,
            downsample_padding=downsample_padding,
            resnet_time_scale_shift=resnet_time_scale_shift,
            # TODO: TODO: TODO: TODO: 
            audio_input_channel = audio_input_channel,
            audio_output_channel = audio_output_channel,
            audio_cross_attn_dim = audio_cross_attn_dim, 
            # TODO: TODO: TODO: TODO: 
        )
    elif down_block_type == "CrossAttnDownBlock3D":
        if cross_attention_dim is None:
            raise ValueError("cross_attention_dim must be specified for CrossAttnDownBlock3D")
        return CrossAttnDownBlock3D(
            num_layers=num_layers,
            in_channels=in_channels,
            out_channels=out_channels,
            temb_channels=temb_channels,
            num_frames=num_frames,
            add_downsample=add_downsample,
            resnet_eps=resnet_eps,
            resnet_act_fn=resnet_act_fn,
            resnet_groups=resnet_groups,
            downsample_padding=downsample_padding,
            cross_attention_dim=cross_attention_dim,
            attn_num_head_channels=attn_num_head_channels,
            dual_cross_attention=dual_cross_attention,
            use_linear_projection=use_linear_projection,
            only_cross_attention=only_cross_attention,
            upcast_attention=upcast_attention,
            resnet_time_scale_shift=resnet_time_scale_shift,
            # TODO: TODO: TODO: TODO: 
            audio_input_channel = audio_input_channel,
            audio_output_channel = audio_output_channel,
            audio_cross_attn_dim = audio_cross_attn_dim, 
            # TODO: TODO: TODO: TODO: 
        )
    raise ValueError(f"{down_block_type} does not exist.")


def get_up_block(
    up_block_type,
    num_layers,
    in_channels,
    out_channels,
    prev_output_channel,
    temb_channels,
    num_frames,
    add_upsample,
    resnet_eps,
    resnet_act_fn,
    attn_num_head_channels,
    # TODO: TODO: TODO: TODO: 
    audio_input_channel,
    audio_output_channel,
    audio_prev_output_channel,
    audio_cross_attn_dim_re, 
    # TODO: TODO: TODO: TODO: 
    resolution_idx=None,
    resnet_groups=None,
    cross_attention_dim=None,
    dual_cross_attention=False,
    use_linear_projection=True,
    only_cross_attention=False,
    upcast_attention=False,
    resnet_time_scale_shift="default",
):
    if up_block_type == "UpBlock3D":
        return UpBlock3D(
            num_layers=num_layers,
            in_channels=in_channels,
            out_channels=out_channels,
            prev_output_channel=prev_output_channel,
            temb_channels=temb_channels,
            num_frames=num_frames,
            add_upsample=add_upsample,
            resnet_eps=resnet_eps,
            resnet_act_fn=resnet_act_fn,
            resnet_groups=resnet_groups,
            resnet_time_scale_shift=resnet_time_scale_shift,
            resolution_idx=resolution_idx,
            # TODO: TODO: TODO: TODO: 
            audio_input_channel=audio_input_channel,
            audio_output_channel=audio_output_channel,
            audio_prev_output_channel=audio_prev_output_channel,
            audio_cross_attn_dim_re = audio_cross_attn_dim_re, 
        )
    elif up_block_type == "CrossAttnUpBlock3D":
        if cross_attention_dim is None:
            raise ValueError("cross_attention_dim must be specified for CrossAttnUpBlock3D")
        return CrossAttnUpBlock3D(
            num_layers=num_layers,
            in_channels=in_channels,
            out_channels=out_channels,
            prev_output_channel=prev_output_channel,
            temb_channels=temb_channels,
            num_frames=num_frames,
            add_upsample=add_upsample,
            resnet_eps=resnet_eps,
            resnet_act_fn=resnet_act_fn,
            resnet_groups=resnet_groups,
            cross_attention_dim=cross_attention_dim,
            attn_num_head_channels=attn_num_head_channels,
            dual_cross_attention=dual_cross_attention,
            use_linear_projection=use_linear_projection,
            only_cross_attention=only_cross_attention,
            upcast_attention=upcast_attention,
            resnet_time_scale_shift=resnet_time_scale_shift,
            resolution_idx=resolution_idx,
            # TODO: TODO: TODO: TODO: 
            audio_input_channel=audio_input_channel,
            audio_output_channel=audio_output_channel,
            audio_prev_output_channel=audio_prev_output_channel,
            audio_cross_attn_dim_re = audio_cross_attn_dim_re, 
        )
    raise ValueError(f"{up_block_type} does not exist.")


class UNetMidBlock3DCrossAttn(nn.Module):
    def __init__(
        self,
        in_channels: int,
        temb_channels: int,
        num_frames: int,
        audio_input_channel: int,
        audio_cross_attn_dim: int, 
        dropout: float = 0.0,
        num_layers: int = 1,
        resnet_eps: float = 1e-6,
        resnet_time_scale_shift: str = "default",
        resnet_act_fn: str = "swish",
        resnet_groups: int = 32,
        resnet_pre_norm: bool = True,
        attn_num_head_channels=1,
        output_scale_factor=1.0,
        cross_attention_dim=1280,
        dual_cross_attention=False,
        use_linear_projection=True,
        upcast_attention=False,
    ):
        super().__init__()

        self.has_cross_attention = True
        self.attn_num_head_channels = attn_num_head_channels
        resnet_groups = resnet_groups if resnet_groups is not None else min(in_channels // 4, 32)

        # there is always at least one resnet
        resnets = [
            ResnetBlock2D(
                in_channels=in_channels,
                out_channels=in_channels,
                temb_channels=temb_channels,
                eps=resnet_eps,
                groups=resnet_groups,
                dropout=dropout,
                time_embedding_norm=resnet_time_scale_shift,
                non_linearity=resnet_act_fn,
                output_scale_factor=output_scale_factor,
                pre_norm=resnet_pre_norm,
            )
        ]
        temp_convs = [
            TemporalConvLayer(
                in_channels,
                in_channels,
                dropout=0.1,
            )
        ]
        audio_resnets = [
            ResnetBlock2D(
                in_channels=audio_input_channel,
                out_channels=audio_input_channel,
                temb_channels=temb_channels,
                eps=resnet_eps,
                groups=resnet_groups,
                dropout=dropout,
                time_embedding_norm=resnet_time_scale_shift,
                non_linearity=resnet_act_fn,
                output_scale_factor=output_scale_factor,
                pre_norm=resnet_pre_norm,
            )
        ]


        attentions = []
        temp_attentions = []
        audio_attentions = []
        fusion_attentions = []

        for _ in range(num_layers):
            attentions.append(
                Transformer2DModel(
                    in_channels // attn_num_head_channels,
                    attn_num_head_channels,
                    in_channels=in_channels,
                    num_layers=1,
                    cross_attention_dim=cross_attention_dim,
                    norm_num_groups=resnet_groups,
                    use_linear_projection=use_linear_projection,
                    upcast_attention=upcast_attention,
                )
            )
            temp_attentions.append(
                TransformerTemporalModel(
                    in_channels // attn_num_head_channels,
                    attn_num_head_channels,
                    in_channels=in_channels,
                    num_layers=1,
                    cross_attention_dim=cross_attention_dim,
                    norm_num_groups=resnet_groups,
                )
            )
            audio_attentions.append(
                Transformer2DModel(
                    audio_input_channel // attn_num_head_channels,
                    attn_num_head_channels,
                    in_channels=audio_input_channel,
                    num_layers=1,
                    cross_attention_dim=cross_attention_dim,
                    norm_num_groups=resnet_groups,
                    use_linear_projection=use_linear_projection,
                    upcast_attention=upcast_attention,
                )
            )
            resnets.append(
                ResnetBlock2D(
                    in_channels=in_channels,
                    out_channels=in_channels,
                    temb_channels=temb_channels,
                    eps=resnet_eps,
                    groups=resnet_groups,
                    dropout=dropout,
                    time_embedding_norm=resnet_time_scale_shift,
                    non_linearity=resnet_act_fn,
                    output_scale_factor=output_scale_factor,
                    pre_norm=resnet_pre_norm,
                )
            )
            temp_convs.append(
                TemporalConvLayer(
                    in_channels,
                    in_channels,
                    dropout=0.1,
                )
            )
            audio_resnets.append(
                ResnetBlock2D(
                    in_channels=audio_input_channel,
                    out_channels=audio_input_channel,
                    temb_channels=temb_channels,
                    eps=resnet_eps,
                    groups=resnet_groups,
                    dropout=dropout,
                    time_embedding_norm=resnet_time_scale_shift,
                    non_linearity=resnet_act_fn,
                    output_scale_factor=output_scale_factor,
                    pre_norm=resnet_pre_norm,
                )
            )

            fusion_attentions.append(
                Transformer2DModel(
                    audio_input_channel // attn_num_head_channels,
                    attn_num_head_channels,
                    in_channels=audio_input_channel,
                    num_layers=1,
                    cross_attention_dim=audio_cross_attn_dim,
                    norm_num_groups=resnet_groups,
                    use_linear_projection=use_linear_projection,
                    only_cross_attention= False,
                    upcast_attention=upcast_attention,
                )
            )
        self.resnets = nn.ModuleList(resnets)
        self.temp_convs = nn.ModuleList(temp_convs)
        self.attentions = nn.ModuleList(attentions)
        self.temp_attentions = nn.ModuleList(temp_attentions)

        self.audio_resnets = nn.ModuleList(audio_resnets) 
        self.audio_attentions = nn.ModuleList(audio_attentions) 

        self.fusion_attentions = nn.ModuleList(fusion_attentions) 

    def forward(
        self,
        hidden_states,
        audio_hidden_states, 
        temb=None,
        encoder_hidden_states=None,
        attention_mask=None,
        num_frames=1,
        cross_attention_kwargs=None,
    ):
        hidden_states = self.resnets[0](hidden_states, temb)
        hidden_states = self.temp_convs[0](hidden_states, num_frames=num_frames)

        audio_hidden_states = self.audio_resnets[0](audio_hidden_states, temb)

        for attn, temp_attn, audio_attn, resnet, temp_conv, audio_resnet, fusion_attn in zip(
            self.attentions, self.temp_attentions, self.audio_attentions, 
            self.resnets[1:], self.temp_convs[1:], self.audio_resnets[1:], self.fusion_attentions
        ):
            # video resent
            hidden_states = attn(
                hidden_states,
                encoder_hidden_states=encoder_hidden_states,
                cross_attention_kwargs=cross_attention_kwargs,
                return_dict=False,
            )[0]
            hidden_states = temp_attn(
                hidden_states, num_frames=num_frames, cross_attention_kwargs=cross_attention_kwargs, return_dict=False
            )[0]
            hidden_states = resnet(hidden_states, temb)
            hidden_states = temp_conv(hidden_states, num_frames=num_frames)

            # audio
            audio_hidden_states = audio_attn(
                audio_hidden_states,
                encoder_hidden_states=encoder_hidden_states,
                cross_attention_kwargs=cross_attention_kwargs,
                return_dict=False,
            )[0]
            audio_hidden_states = audio_resnet(audio_hidden_states, temb)

            # fusion_attn
            bs, c, w, h = hidden_states.shape
            cross_states = hidden_states.reshape(bs, c, w*h)

            audio_hidden_states = fusion_attn(
                audio_hidden_states,
                encoder_hidden_states=cross_states,
                cross_attention_kwargs=cross_attention_kwargs,
                return_dict=False,
            )[0]

        return hidden_states, audio_hidden_states


class CrossAttnDownBlock3D(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        temb_channels: int,
        num_frames: int,
        audio_input_channel: int,
        audio_output_channel = int,
        audio_cross_attn_dim = int, 
        dropout: float = 0.0,
        num_layers: int = 1,
        resnet_eps: float = 1e-6,
        resnet_time_scale_shift: str = "default",
        resnet_act_fn: str = "swish",
        resnet_groups: int = 32,
        resnet_pre_norm: bool = True,
        attn_num_head_channels=1,
        cross_attention_dim=1280,
        output_scale_factor=1.0,
        downsample_padding=1,
        add_downsample=True,
        dual_cross_attention=False,
        use_linear_projection=False,
        only_cross_attention=False,
        upcast_attention=False,
    ):
        super().__init__()
        resnets = []
        attentions = []
        temp_attentions = []
        temp_convs = []

        audio_resnets = []
        audio_attentions = []

        fusion_attentions = []

        self.has_cross_attention = True
        self.attn_num_head_channels = attn_num_head_channels

        for i in range(num_layers):
            in_channels = in_channels if i == 0 else out_channels
            audio_input_channel = audio_input_channel if i == 0 else audio_output_channel
            resnets.append(
                ResnetBlock2D(
                    in_channels=in_channels,
                    out_channels=out_channels,
                    temb_channels=temb_channels,
                    eps=resnet_eps,
                    groups=resnet_groups,
                    dropout=dropout,
                    time_embedding_norm=resnet_time_scale_shift,
                    non_linearity=resnet_act_fn,
                    output_scale_factor=output_scale_factor,
                    pre_norm=resnet_pre_norm,
                )
            )
            temp_convs.append(
                TemporalConvLayer(
                    out_channels,
                    out_channels,
                    dropout=0.1,
                )
            )
            attentions.append(
                Transformer2DModel(
                    out_channels // attn_num_head_channels,
                    attn_num_head_channels,
                    in_channels=out_channels,
                    num_layers=1,
                    cross_attention_dim=cross_attention_dim,
                    norm_num_groups=resnet_groups,
                    use_linear_projection=use_linear_projection,
                    only_cross_attention=only_cross_attention,
                    upcast_attention=upcast_attention,
                )
            )
            temp_attentions.append(
                TransformerTemporalModel(
                    out_channels //attn_num_head_channels,
                    attn_num_head_channels,
                    in_channels=out_channels,
                    num_layers=1,
                    cross_attention_dim=cross_attention_dim,
                    norm_num_groups=resnet_groups,
                )
            )
            audio_resnets.append(
                ResnetBlock2D(
                    in_channels=audio_input_channel,
                    out_channels=audio_output_channel,
                    temb_channels=temb_channels,
                    eps=resnet_eps,
                    groups=resnet_groups,
                    dropout=dropout,
                    time_embedding_norm=resnet_time_scale_shift,
                    non_linearity=resnet_act_fn,
                    output_scale_factor=output_scale_factor,
                    pre_norm=resnet_pre_norm,
                )
            )
            audio_attentions.append(
                Transformer2DModel(
                    audio_output_channel // attn_num_head_channels,
                    attn_num_head_channels,
                    in_channels=audio_output_channel,
                    num_layers=1,
                    cross_attention_dim=cross_attention_dim,
                    norm_num_groups=resnet_groups,
                    use_linear_projection=use_linear_projection,
                    only_cross_attention=only_cross_attention,
                    upcast_attention=upcast_attention,
                )
            )

            fusion_attentions.append(
                Transformer2DModel(
                    audio_output_channel // attn_num_head_channels,
                    attn_num_head_channels,
                    in_channels=audio_output_channel,
                    num_layers=1,
                    cross_attention_dim=audio_cross_attn_dim,
                    norm_num_groups=resnet_groups,
                    use_linear_projection=use_linear_projection,
                    only_cross_attention=only_cross_attention,
                    upcast_attention=upcast_attention,
                )
            )
        self.resnets = nn.ModuleList(resnets)
        self.temp_convs = nn.ModuleList(temp_convs)
        self.attentions = nn.ModuleList(attentions)
        self.temp_attentions = nn.ModuleList(temp_attentions)
        self.audio_resnets = nn.ModuleList(audio_resnets)
        self.audio_attentions = nn.ModuleList(audio_attentions)
        self.fusion_attentions = nn.ModuleList(fusion_attentions)


        if add_downsample:
            self.downsamplers = nn.ModuleList(
                [
                    Downsample2D(
                        out_channels, use_conv=True, out_channels=out_channels, padding=downsample_padding, name="op"
                    )
                ]
            )
            self.audio_downsamplers = nn.ModuleList(
                [
                    Downsample2D(
                        audio_output_channel, use_conv=True, out_channels=audio_output_channel, padding=downsample_padding, name="op"
                    )
                ]
            )
        else:
            self.downsamplers = None
            self.audio_downsamplers = None

        self.gradient_checkpointing = False

    def forward(
        self,
        hidden_states,
        audio_hidden_states,
        temb=None,
        encoder_hidden_states=None,
        attention_mask=None,
        num_frames=1,
        cross_attention_kwargs=None,
    ):
        # TODO(Patrick, William) - attention mask is not used
        output_states = ()
        output_audio_states = ()

        for resnet, temp_conv, audio_resnets, attn, temp_attn, audio_attn, fusion_attn in zip(
            self.resnets, self.temp_convs, self.audio_resnets,
            self.attentions, self.temp_attentions, self.audio_attentions,
            self.fusion_attentions
        ):
            # video_resnets
            hidden_states = resnet(hidden_states, temb)
            hidden_states = temp_conv(hidden_states, num_frames=num_frames)

            # aduio_resnets
            audio_hidden_states = audio_resnets(audio_hidden_states, temb)
            # todo ths calculate cross attention

            # video_attn
            hidden_states = attn(
                hidden_states,
                encoder_hidden_states=encoder_hidden_states,
                cross_attention_kwargs=cross_attention_kwargs,
                return_dict=False,
            )[0]
            hidden_states = temp_attn(
                hidden_states, num_frames=num_frames, cross_attention_kwargs=cross_attention_kwargs, return_dict=False
            )[0]

            
            # audio_attn
            audio_hidden_states = audio_attn(
                audio_hidden_states,
                encoder_hidden_states=encoder_hidden_states,
                cross_attention_kwargs=cross_attention_kwargs,
                return_dict=False,
            )[0]
            
            # print(hidden_states.shape)
            # print(audio_hidden_states.shape)
            # print(encoder_hidden_states.shape)

            # fusion_attn
            bs, c, w, h = hidden_states.shape
            cross_states = hidden_states.reshape(bs, c, w*h)

            audio_hidden_states = fusion_attn(
                audio_hidden_states,
                encoder_hidden_states=cross_states,
                cross_attention_kwargs=cross_attention_kwargs,
                return_dict=False,
            )[0]

            output_states += (hidden_states,)
            output_audio_states += (audio_hidden_states,)

        if self.downsamplers is not None:
            for downsampler, audio_downsampler in zip(self.downsamplers, self.audio_downsamplers):
                hidden_states = downsampler(hidden_states)
                audio_hidden_states = audio_downsampler(audio_hidden_states)

            output_states += (hidden_states,)
            output_audio_states += (audio_hidden_states,)

        return hidden_states, output_states, audio_hidden_states, output_audio_states


class DownBlock3D(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        temb_channels: int,
        num_frames: int,
        audio_input_channel: int,
        audio_output_channel = int,
        audio_cross_attn_dim = int, 
        dropout: float = 0.0,
        num_layers: int = 1,
        resnet_eps: float = 1e-6,
        resnet_time_scale_shift: str = "default",
        resnet_act_fn: str = "swish",
        resnet_groups: int = 32,
        resnet_pre_norm: bool = True,
        output_scale_factor=1.0,
        add_downsample=True,
        downsample_padding=1,
    ):
        super().__init__()
        resnets = []
        temp_convs = []
        audio_resnets = []

        for i in range(num_layers):
            in_channels = in_channels if i == 0 else out_channels
            audio_input_channel = audio_input_channel if i == 0 else audio_output_channel
            resnets.append(
                ResnetBlock2D(
                    in_channels=in_channels,
                    out_channels=out_channels,
                    temb_channels=temb_channels,
                    eps=resnet_eps,
                    groups=resnet_groups,
                    dropout=dropout,
                    time_embedding_norm=resnet_time_scale_shift,
                    non_linearity=resnet_act_fn,
                    output_scale_factor=output_scale_factor,
                    pre_norm=resnet_pre_norm,
                )
            )
            temp_convs.append(
                TemporalConvLayer(
                    out_channels,
                    out_channels,
                    dropout=0.1,
                )
            )
            audio_resnets.append(
                ResnetBlock2D(
                    in_channels=audio_input_channel,
                    out_channels=audio_output_channel,
                    temb_channels=temb_channels,
                    eps=resnet_eps,
                    groups=resnet_groups,
                    dropout=dropout,
                    time_embedding_norm=resnet_time_scale_shift,
                    non_linearity=resnet_act_fn,
                    output_scale_factor=output_scale_factor,
                    pre_norm=resnet_pre_norm,
                )
            )
        self.resnets = nn.ModuleList(resnets)
        self.temp_convs = nn.ModuleList(temp_convs)
        self.audio_resnets = nn.ModuleList(audio_resnets)


        if add_downsample:
            self.downsamplers = nn.ModuleList(
                [
                    Downsample2D(
                        out_channels, use_conv=True, out_channels=out_channels, padding=downsample_padding, name="op"
                    )
                ]
            )
            self.audio_downsamplers = nn.ModuleList(
                [
                    Downsample2D(
                        audio_output_channel, use_conv=True, out_channels=audio_output_channel, padding=downsample_padding, name="op"
                    )
                ]
            )
        else:
            self.downsamplers = None
            self.audio_downsamplers = None

        self.gradient_checkpointing = False

    def forward(self, hidden_states, audio_hidden_states, temb=None, num_frames=1):
        output_states = ()
        output_audio_states = ()

        for resnet, temp_conv, audio_resnet in zip(self.resnets, self.temp_convs, self.audio_resnets):
            hidden_states = resnet(hidden_states, temb)
            hidden_states = temp_conv(hidden_states, num_frames=num_frames)

            audio_hidden_states = audio_resnet(audio_hidden_states, temb)


            output_states += (hidden_states,)
            output_audio_states += (audio_hidden_states, )

        if self.downsamplers is not None:
            for downsampler in self.downsamplers:
                hidden_states = downsampler(hidden_states)
                audio_hidden_states = self.audio_downsamplers(audio_hidden_states)

            output_states += (hidden_states,)
            output_audio_states = (audio_hidden_states, )

        return hidden_states, output_states, audio_hidden_states, output_audio_states


class CrossAttnUpBlock3D(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        prev_output_channel: int,
        temb_channels: int,
        num_frames: int,
        audio_input_channel: int,
        audio_prev_output_channel: int,
        audio_output_channel: int,
        audio_cross_attn_dim_re : int, 
        dropout: float = 0.0,
        num_layers: int = 1,
        resnet_eps: float = 1e-6,
        resnet_time_scale_shift: str = "default",
        resnet_act_fn: str = "swish",
        resnet_groups: int = 32,
        resnet_pre_norm: bool = True,
        attn_num_head_channels=1,
        cross_attention_dim=1280,
        output_scale_factor=1.0,
        add_upsample=True,
        dual_cross_attention=False,
        use_linear_projection=False,
        only_cross_attention=False,
        upcast_attention=False,
        resolution_idx=None,
    ):
        super().__init__()
        resnets = []
        temp_convs = []
        attentions = []
        temp_attentions = []

        audio_resnets = []
        audio_attentions=[]

        fusion_attentions = []

        self.has_cross_attention = True
        self.attn_num_head_channels = attn_num_head_channels

        for i in range(num_layers):
            res_skip_channels = in_channels if (i == num_layers - 1) else out_channels
            resnet_in_channels = prev_output_channel if i == 0 else out_channels

            audio_res_skip_channels = audio_input_channel if (i == num_layers - 1) else audio_output_channel
            audio_resnet_in_channels = audio_prev_output_channel if i == 0 else audio_output_channel

            resnets.append(
                ResnetBlock2D(
                    in_channels=resnet_in_channels + res_skip_channels,
                    out_channels=out_channels,
                    temb_channels=temb_channels,
                    eps=resnet_eps,
                    groups=resnet_groups,
                    dropout=dropout,
                    time_embedding_norm=resnet_time_scale_shift,
                    non_linearity=resnet_act_fn,
                    output_scale_factor=output_scale_factor,
                    pre_norm=resnet_pre_norm,
                )
            )
            temp_convs.append(
                TemporalConvLayer(
                    out_channels,
                    out_channels,
                    dropout=0.1,
                )
            )
            attentions.append(
                Transformer2DModel(
                    out_channels // attn_num_head_channels,
                    attn_num_head_channels,
                    in_channels=out_channels,
                    num_layers=1,
                    cross_attention_dim=cross_attention_dim,
                    norm_num_groups=resnet_groups,
                    use_linear_projection=use_linear_projection,
                    only_cross_attention=only_cross_attention,
                    upcast_attention=upcast_attention,
                )
            )
            temp_attentions.append(
                TransformerTemporalModel(
                    out_channels // attn_num_head_channels,
                    attn_num_head_channels,
                    in_channels=out_channels,
                    num_layers=1,
                    cross_attention_dim=cross_attention_dim,
                    norm_num_groups=resnet_groups,
                )
            )

            audio_resnets.append(
                ResnetBlock2D(
                    in_channels=audio_resnet_in_channels + audio_res_skip_channels,
                    out_channels=audio_output_channel,
                    temb_channels=temb_channels,
                    eps=resnet_eps,
                    groups=resnet_groups,
                    dropout=dropout,
                    time_embedding_norm=resnet_time_scale_shift,
                    non_linearity=resnet_act_fn,
                    output_scale_factor=output_scale_factor,
                    pre_norm=resnet_pre_norm,
                )
            )

            audio_attentions.append(
                Transformer2DModel(
                    audio_output_channel// attn_num_head_channels,
                    attn_num_head_channels,
                    in_channels=audio_output_channel,
                    num_layers=1,
                    cross_attention_dim=cross_attention_dim,
                    norm_num_groups=resnet_groups,
                    use_linear_projection=use_linear_projection,
                    only_cross_attention=only_cross_attention,
                    upcast_attention=upcast_attention,
                )
            )

            fusion_attentions.append(
                Transformer2DModel(
                    audio_output_channel // attn_num_head_channels,
                    attn_num_head_channels,
                    in_channels=audio_output_channel,
                    num_layers=1,
                    cross_attention_dim=audio_cross_attn_dim_re,
                    norm_num_groups=resnet_groups,
                    use_linear_projection=use_linear_projection,
                    only_cross_attention=only_cross_attention,
                    upcast_attention=upcast_attention,
                )
            )

        self.resnets = nn.ModuleList(resnets)
        self.temp_convs = nn.ModuleList(temp_convs)
        self.attentions = nn.ModuleList(attentions)
        self.temp_attentions = nn.ModuleList(temp_attentions)
        self.audio_resnets = nn.ModuleList(audio_resnets)
        self.audio_attentions = nn.ModuleList(audio_attentions)

        self.fusion_attentions = nn.ModuleList(fusion_attentions)

        if add_upsample:
            self.upsamplers = nn.ModuleList([Upsample2D(out_channels, use_conv=True, out_channels=out_channels)])
            self.audio_upsamplers = nn.ModuleList([Upsample2D(audio_output_channel, use_conv=True, out_channels=audio_output_channel)])
        else:
            self.upsamplers = None
            self.audio_upsamplers = None

        self.gradient_checkpointing = False
        self.resolution_idx = resolution_idx

    def forward(
        self,
        hidden_states,
        audio_hidden_states,
        res_hidden_states_tuple,
        audio_res_hidden_states_tuple,
        temb=None,
        encoder_hidden_states=None,
        upsample_size=None,
        attention_mask=None,
        num_frames=1,
        cross_attention_kwargs=None,
    ):
        is_freeu_enabled = (
            getattr(self, "s1", None)
            and getattr(self, "s2", None)
            and getattr(self, "b1", None)
            and getattr(self, "b2", None)
        )

        # TODO(Patrick, William) - attention mask is not used
        for resnet, temp_conv, audio_resnet,attn, temp_attn, audio_attn, fusion_attn in zip(
            self.resnets, self.temp_convs, self.audio_resnets,
            self.attentions, self.temp_attentions, self.audio_attentions, self.fusion_attentions
        ):

            # pop res hidden states
            res_hidden_states = res_hidden_states_tuple[-1]
            res_hidden_states_tuple = res_hidden_states_tuple[:-1]

            # pop res hidden states audio
            audio_res_hidden_states = audio_res_hidden_states_tuple[-1]
            audio_res_hidden_states_tuple = audio_res_hidden_states_tuple[:-1]

            # FreeU: Only operate on the first two stages
            if is_freeu_enabled:
                hidden_states, res_hidden_states = apply_freeu(
                    self.resolution_idx,
                    hidden_states,
                    res_hidden_states,
                    s1=self.s1,
                    s2=self.s2,
                    b1=self.b1,
                    b2=self.b2,
                )

            hidden_states = torch.cat([hidden_states, res_hidden_states], dim=1)
            audio_hidden_states = torch.cat([audio_hidden_states, audio_res_hidden_states], dim=1)

            hidden_states = resnet(hidden_states, temb)
            hidden_states = temp_conv(hidden_states, num_frames=num_frames)
            hidden_states = attn(
                hidden_states,
                encoder_hidden_states=encoder_hidden_states,
                cross_attention_kwargs=cross_attention_kwargs,
                return_dict=False,
            )[0]
            hidden_states = temp_attn(
                hidden_states, num_frames=num_frames, cross_attention_kwargs=cross_attention_kwargs, return_dict=False
            )[0]

            audio_hidden_states = audio_resnet(audio_hidden_states, temb)
            audio_hidden_states = audio_attn(
                audio_hidden_states,
                encoder_hidden_states=encoder_hidden_states,
                cross_attention_kwargs=cross_attention_kwargs,
                return_dict=False,
            )[0]


            # fusion_attn
            bs, c, w, h = hidden_states.shape
            cross_states = hidden_states.reshape(bs, c, w*h)

            audio_hidden_states = fusion_attn(
                audio_hidden_states,
                encoder_hidden_states=cross_states,
                cross_attention_kwargs=cross_attention_kwargs,
                return_dict=False,
            )[0]

        if self.upsamplers is not None:
            for upsampler, audio_upsampler in zip(self.upsamplers, self.audio_upsamplers):
                hidden_states = upsampler(hidden_states, upsample_size)
                audio_hidden_states = audio_upsampler(audio_hidden_states, upsample_size)

        return hidden_states, audio_hidden_states


class UpBlock3D(nn.Module):
    def __init__(
        self,
        in_channels: int,
        prev_output_channel: int,
        out_channels: int,
        audio_input_channel: int,
        audio_prev_output_channel: int,
        audio_output_channel: int,
        audio_cross_attn_dim_re : int, 
        temb_channels: int,
        num_frames: int,
        dropout: float = 0.0,
        num_layers: int = 1,
        resnet_eps: float = 1e-6,
        resnet_time_scale_shift: str = "default",
        resnet_act_fn: str = "swish",
        resnet_groups: int = 32,
        resnet_pre_norm: bool = True,
        output_scale_factor=1.0,
        add_upsample=True,
        resolution_idx=None,
    ):
        super().__init__()
        resnets = []
        temp_convs = []

        audio_resnets = []

        for i in range(num_layers):
            res_skip_channels = in_channels if (i == num_layers - 1) else out_channels
            resnet_in_channels = prev_output_channel if i == 0 else out_channels

            audio_res_skip_channels = audio_input_channel if (i == num_layers - 1) else audio_output_channel
            audio_resnet_in_channels = audio_prev_output_channel if i == 0 else audio_output_channel

            resnets.append(
                ResnetBlock2D(
                    in_channels=resnet_in_channels + res_skip_channels,
                    out_channels=out_channels,
                    temb_channels=temb_channels,
                    eps=resnet_eps,
                    groups=resnet_groups,
                    dropout=dropout,
                    time_embedding_norm=resnet_time_scale_shift,
                    non_linearity=resnet_act_fn,
                    output_scale_factor=output_scale_factor,
                    pre_norm=resnet_pre_norm,
                )
            )
            temp_convs.append(
                TemporalConvLayer(
                    out_channels,
                    out_channels,
                    dropout=0.1,
                )
            )

            audio_resnets.append(
                ResnetBlock2D(
                    in_channels=audio_res_skip_channels + audio_resnet_in_channels,
                    out_channels=audio_output_channel,
                    temb_channels=temb_channels,
                    eps=resnet_eps,
                    groups=resnet_groups,
                    dropout=dropout,
                    time_embedding_norm=resnet_time_scale_shift,
                    non_linearity=resnet_act_fn,
                    output_scale_factor=output_scale_factor,
                    pre_norm=resnet_pre_norm,
                )
            )

        self.resnets = nn.ModuleList(resnets)
        self.temp_convs = nn.ModuleList(temp_convs)
        self.audio_resnets = nn.ModuleList(audio_resnets)

        if add_upsample:
            self.upsamplers = nn.ModuleList([Upsample2D(out_channels, use_conv=True, out_channels=out_channels)])
            self.audio_upsamplers = nn.ModuleList([Upsample2D(audio_output_channel, use_conv=True, out_channels=audio_output_channel)])
        else:
            self.upsamplers = None
            self.audio_upsamplers = None

        self.gradient_checkpointing = False
        self.resolution_idx = resolution_idx

    def forward(self, hidden_states, audio_hidden_states, res_hidden_states_tuple, 
                audio_res_hidden_states_tuple ,temb=None, upsample_size=None, num_frames=1):
        is_freeu_enabled = (
            getattr(self, "s1", None)
            and getattr(self, "s2", None)
            and getattr(self, "b1", None)
            and getattr(self, "b2", None)
        )
        for resnet, temp_conv, audio_resnet in zip(self.resnets, self.temp_convs, self.audio_resnets):

            # pop res hidden states video
            res_hidden_states = res_hidden_states_tuple[-1]
            res_hidden_states_tuple = res_hidden_states_tuple[:-1]

            # pop res hidden states audio
            audio_res_hidden_states = audio_res_hidden_states_tuple[-1]
            audio_res_hidden_states_tuple = audio_res_hidden_states_tuple[:-1]


            # FreeU: Only operate on the first two stages
            if is_freeu_enabled:
                hidden_states, res_hidden_states = apply_freeu(
                    self.resolution_idx,
                    hidden_states,
                    res_hidden_states,
                    s1=self.s1,
                    s2=self.s2,
                    b1=self.b1,
                    b2=self.b2,
                )

            hidden_states = torch.cat([hidden_states, res_hidden_states], dim=1)
            audio_hidden_states = torch.cat([audio_hidden_states, audio_res_hidden_states], dim=1)


            hidden_states = resnet(hidden_states, temb)
            hidden_states = temp_conv(hidden_states, num_frames=num_frames)

            audio_hidden_states = audio_resnet(audio_hidden_states, temb)

        if self.upsamplers is not None:
            for upsampler, audio_upsampler in zip (self.upsamplers, self.audio_upsamplers):
                hidden_states = upsampler(hidden_states, upsample_size)
                audio_hidden_states = audio_upsampler(audio_hidden_states, upsample_size)

        return hidden_states, audio_hidden_states
