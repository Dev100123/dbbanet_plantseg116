# Copyright (c) OpenMMLab.
# AFNO adaptation of SegNeXt MSCAN-style backbone.
import math
import warnings

import torch
import torch.nn as nn
import torch.nn.functional as F
from mmcv.cnn import build_activation_layer, build_norm_layer
from mmcv.cnn.bricks import DropPath
from mmengine.model import BaseModule
from mmengine.model.weight_init import constant_init, normal_init, trunc_normal_init

from mmseg.registry import MODELS


class Mlp(BaseModule):
    """Conv-style MLP (kept here in case you want it)."""

    def __init__(
        self,
        in_features,
        hidden_features=None,
        out_features=None,
        act_cfg=dict(type="GELU"),
        drop=0.0,
    ):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Conv2d(in_features, hidden_features, 1)
        self.dwconv = nn.Conv2d(
            hidden_features,
            hidden_features,
            3,
            1,
            1,
            bias=True,
            groups=hidden_features,
        )
        self.act = build_activation_layer(act_cfg)
        self.fc2 = nn.Conv2d(hidden_features, out_features, 1)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.dwconv(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


class StemConv(BaseModule):
    """Stem Block at the beginning of Semantic Branch."""

    def __init__(
        self,
        in_channels,
        out_channels,
        act_cfg=dict(type="GELU"),
        norm_cfg=dict(type="SyncBN", requires_grad=True),
    ):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Conv2d(in_channels, out_channels // 2, kernel_size=3, stride=2, padding=1),
            build_norm_layer(norm_cfg, out_channels // 2)[1],
            build_activation_layer(act_cfg),
            nn.Conv2d(out_channels // 2, out_channels, kernel_size=3, stride=2, padding=1),
            build_norm_layer(norm_cfg, out_channels)[1],
        )

    def forward(self, x):
        x = self.proj(x)
        _, _, H, W = x.size()
        x = x.flatten(2).transpose(1, 2)  # (B, N, C)
        return x, H, W


class OverlapPatchEmbed(BaseModule):
    """Image to Patch Embedding."""

    def __init__(
        self,
        patch_size=3,
        stride=2,
        in_channels=3,
        embed_dim=768,
        norm_cfg=dict(type="SyncBN", requires_grad=True),
    ):
        super().__init__()
        self.proj = nn.Conv2d(
            in_channels,
            embed_dim,
            kernel_size=patch_size,
            stride=stride,
            padding=patch_size // 2,
        )
        self.norm = build_norm_layer(norm_cfg, embed_dim)[1]

    def forward(self, x):
        x = self.proj(x)
        _, _, H, W = x.shape
        x = self.norm(x)
        x = x.flatten(2).transpose(1, 2)  # (B, N, C)
        return x, H, W


class DWConv2D(nn.Module):
    """Depthwise conv used inside Mlp2D, operating on token sequence."""

    def __init__(self, dim):
        super().__init__()
        self.dwconv = nn.Conv2d(dim, dim, kernel_size=3, stride=1, padding=1, groups=dim)

    def forward(self, x, H, W):
        # x: (B, N, C)
        B, N, C = x.shape
        assert N == H * W
        x = x.transpose(1, 2).contiguous().view(B, C, H, W)
        x = self.dwconv(x)
        x = x.flatten(2).transpose(1, 2).contiguous()  # (B, N, C)
        return x


class Mlp2D(nn.Module):
    """Token MLP + DWConv (common in MiT/SegFormer style)."""

    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU, drop=0.0):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features

        self.fc1 = nn.Linear(in_features, hidden_features)
        self.dwconv = DWConv2D(hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_init(m, std=0.02, bias=0.0)
        elif isinstance(m, nn.LayerNorm):
            constant_init(m, val=1.0, bias=0.0)
        elif isinstance(m, nn.Conv2d):
            fan_out = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
            fan_out //= m.groups
            normal_init(m, mean=0.0, std=math.sqrt(2.0 / fan_out), bias=0.0)

    def forward(self, x, H, W):
        x = self.fc1(x)
        x = self.dwconv(x, H, W)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


class AFNO2D(nn.Module):
    """
    AFNO over 2D spatial dims with grouped channel mixing in Fourier domain.

    Input/Output: tokens (B, N, C) with N = H*W
    """

    def __init__(
        self,
        hidden_size,
        num_blocks=8,
        sparsity_threshold=0.01,
        hard_thresholding_fraction=1.0,
        hidden_size_factor=1,
    ):
        super().__init__()
        assert hidden_size % num_blocks == 0, "hidden_size must be divisible by num_blocks"
        self.hidden_size = hidden_size
        self.num_blocks = num_blocks
        self.block_size = hidden_size // num_blocks
        self.sparsity_threshold = float(sparsity_threshold)
        self.hard_fraction = float(hard_thresholding_fraction)
        self.hidden_size_factor = int(hidden_size_factor)

        scale = 0.02
        # store real/imag weights separately: first dim=2 is (real, imag)
        self.w1 = nn.Parameter(
            scale * torch.randn(2, num_blocks, self.block_size, self.block_size * self.hidden_size_factor)
        )
        self.b1 = nn.Parameter(scale * torch.randn(2, num_blocks, self.block_size * self.hidden_size_factor))
        self.w2 = nn.Parameter(
            scale * torch.randn(2, num_blocks, self.block_size * self.hidden_size_factor, self.block_size)
        )
        self.b2 = nn.Parameter(scale * torch.randn(2, num_blocks, self.block_size))

    def forward(self, x, H, W):
        B, N, C = x.shape
        assert N == H * W, f"N ({N}) must equal H*W ({H*W})"
        bias = x

        x = x.float().view(B, H, W, C)
        x_fft = torch.fft.rfft2(x, dim=(1, 2), norm="ortho")  # (B, H, W//2+1, C) complex

        x_real = x_fft.real.view(B, H, W // 2 + 1, self.num_blocks, self.block_size)
        x_imag = x_fft.imag.view(B, H, W // 2 + 1, self.num_blocks, self.block_size)

        total_modes = W // 2 + 1
        kept_modes = max(1, int(total_modes * self.hard_fraction))

        o1_real = torch.zeros(
            B, H, W // 2 + 1, self.num_blocks, self.block_size * self.hidden_size_factor, device=x.device
        )
        o1_imag = torch.zeros_like(o1_real)

        # first complex linear + relu
        o1_real[:, :, :kept_modes] = F.relu(
            torch.einsum("...bi,bio->...bo", x_real[:, :, :kept_modes], self.w1[0])
            - torch.einsum("...bi,bio->...bo", x_imag[:, :, :kept_modes], self.w1[1])
            + self.b1[0]
        )
        o1_imag[:, :, :kept_modes] = F.relu(
            torch.einsum("...bi,bio->...bo", x_imag[:, :, :kept_modes], self.w1[0])
            + torch.einsum("...bi,bio->...bo", x_real[:, :, :kept_modes], self.w1[1])
            + self.b1[1]
        )

        # second complex linear
        o2_real = torch.zeros(B, H, W // 2 + 1, self.num_blocks, self.block_size, device=x.device)
        o2_imag = torch.zeros_like(o2_real)

        o2_real[:, :, :kept_modes] = (
            torch.einsum("...bi,bio->...bo", o1_real[:, :, :kept_modes], self.w2[0])
            - torch.einsum("...bi,bio->...bo", o1_imag[:, :, :kept_modes], self.w2[1])
            + self.b2[0]
        )
        o2_imag[:, :, :kept_modes] = (
            torch.einsum("...bi,bio->...bo", o1_imag[:, :, :kept_modes], self.w2[0])
            + torch.einsum("...bi,bio->...bo", o1_real[:, :, :kept_modes], self.w2[1])
            + self.b2[1]
        )

        x_real = F.softshrink(o2_real, lambd=self.sparsity_threshold)
        x_imag = F.softshrink(o2_imag, lambd=self.sparsity_threshold)

        x_complex = torch.complex(x_real, x_imag)  # (B, H, W//2+1, num_blocks, block)
        x_out = torch.fft.irfft2(x_complex, s=(H, W), dim=(1, 2), norm="ortho")  # (B, H, W, C) after view
        x_out = x_out.view(B, N, C).type_as(bias)

        return x_out + bias


class Block2D(nn.Module):
    """(LN -> AFNO) + (LN -> MLP) with residual and DropPath."""

    def __init__(
        self,
        dim,
        mlp_ratio=4.0,
        drop=0.0,
        drop_path=0.0,
        norm_layer=nn.LayerNorm,
        afno_num_blocks=8,
        afno_sparsity_threshold=0.01,
        afno_hard_thresholding_fraction=1.0,
        afno_hidden_size_factor=1,
    ):
        super().__init__()
        self.norm1 = norm_layer(dim)
        self.afno = AFNO2D(
            hidden_size=dim,
            num_blocks=afno_num_blocks,
            sparsity_threshold=afno_sparsity_threshold,
            hard_thresholding_fraction=afno_hard_thresholding_fraction,
            hidden_size_factor=afno_hidden_size_factor,
        )
        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()

        self.norm2 = norm_layer(dim)
        self.mlp = Mlp2D(dim, int(dim * mlp_ratio), act_layer=nn.GELU, drop=drop)

    def forward(self, x, H, W):
        x = x + self.drop_path(self.afno(self.norm1(x), H, W))
        x = x + self.drop_path(self.mlp(self.norm2(x), H, W))
        return x


@MODELS.register_module()
class RASEM(BaseModule):
    """
    AFNO-based backbone with MSCAN-like staging and outputs.

    Outputs: list of 4 feature maps, each (B, C_i, H_i, W_i)
    """

    def __init__(
        self,
        in_channels=3,
        embed_dims=[64, 128, 320, 512],
        mlp_ratios=[4, 4, 4, 4],
        drop_rate=0.0,
        drop_path_rate=0.0,
        depths=[3, 4, 6, 3],
        num_stages=4,
        # AFNO params (global)
        afno_num_blocks=8,
        afno_hard_thresholding_fraction=1.0,
        afno_sparsity_threshold=0.01,
        afno_hidden_size_factor=1,
        act_cfg=dict(type="GELU"),
        norm_cfg=dict(type="SyncBN", requires_grad=True),
        pretrained=None,
        init_cfg=None,
    ):
        super().__init__(init_cfg=init_cfg)

        assert not (init_cfg and pretrained), "init_cfg and pretrained cannot be set at the same time"
        if isinstance(pretrained, str):
            warnings.warn('DeprecationWarning: pretrained is deprecated, please use "init_cfg" instead')
            self.init_cfg = dict(type="Pretrained", checkpoint=pretrained)
        elif pretrained is not None:
            raise TypeError("pretrained must be a str or None")

        self.depths = depths
        self.num_stages = num_stages

        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, sum(depths))]
        cur = 0

        for i in range(num_stages):
            if i == 0:
                patch_embed = StemConv(
                    in_channels,
                    embed_dims[0],
                    norm_cfg=norm_cfg,
                    act_cfg=act_cfg,
                )
            else:
                patch_embed = OverlapPatchEmbed(
                    patch_size=3,
                    stride=2,
                    in_channels=embed_dims[i - 1],
                    embed_dim=embed_dims[i],
                    norm_cfg=norm_cfg,
                )

            blocks = nn.ModuleList(
                [
                    Block2D(
                        dim=embed_dims[i],
                        mlp_ratio=mlp_ratios[i],
                        drop=drop_rate,
                        drop_path=dpr[cur + j],
                        norm_layer=nn.LayerNorm,
                        afno_num_blocks=afno_num_blocks,
                        afno_hard_thresholding_fraction=afno_hard_thresholding_fraction,
                        afno_sparsity_threshold=afno_sparsity_threshold,
                        afno_hidden_size_factor=afno_hidden_size_factor,
                    )
                    for j in range(depths[i])
                ]
            )
            norm = nn.LayerNorm(embed_dims[i])
            cur += depths[i]

            setattr(self, f"patch_embed{i + 1}", patch_embed)
            setattr(self, f"block{i + 1}", blocks)
            setattr(self, f"norm{i + 1}", norm)

    def init_weights(self):
        print("init cfg", self.init_cfg)
        if self.init_cfg is None:
            for m in self.modules():
                if isinstance(m, nn.Linear):
                    trunc_normal_init(m, std=0.02, bias=0.0)
                elif isinstance(m, nn.LayerNorm):
                    constant_init(m, val=1.0, bias=0.0)
                elif isinstance(m, nn.Conv2d):
                    fan_out = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
                    fan_out //= m.groups
                    normal_init(m, mean=0.0, std=math.sqrt(2.0 / fan_out), bias=0.0)
        else:
            super().init_weights()

    def forward(self, x):
        B = x.shape[0]
        outs = []

        for i in range(self.num_stages):
            patch_embed = getattr(self, f"patch_embed{i + 1}")
            blocks = getattr(self, f"block{i + 1}")
            norm = getattr(self, f"norm{i + 1}")

            x, H, W = patch_embed(x)  # (B, N, C)
            for blk in blocks:
                x = blk(x, H, W)

            x = norm(x)
            x = x.reshape(B, H, W, -1).permute(0, 3, 1, 2).contiguous()
            outs.append(x)

        return outs