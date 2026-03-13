import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.fft
from timm.models.layers import DropPath, trunc_normal_
from mmseg.registry import MODELS


class LayerNorm(nn.Module):

    def __init__(self, normalized_shape, eps=1e-6, data_format="channels_last"):
        super().__init__()

        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.bias = nn.Parameter(torch.zeros(normalized_shape))

        self.eps = eps
        self.data_format = data_format
        self.normalized_shape = (normalized_shape,)

    def forward(self, x):

        if self.data_format == "channels_last":
            return F.layer_norm(
                x, self.normalized_shape, self.weight, self.bias, self.eps
            )

        elif self.data_format == "channels_first":

            mean = x.mean(1, keepdim=True)
            var = (x - mean).pow(2).mean(1, keepdim=True)

            x = (x - mean) / torch.sqrt(var + self.eps)

            x = self.weight[:, None, None] * x + self.bias[:, None, None]

            return x


class AFNO2D(nn.Module):

    def __init__(self, dim, num_blocks=8):

        super().__init__()

        assert dim % num_blocks == 0

        self.num_blocks = num_blocks
        self.block_size = dim // num_blocks

        scale = 0.02

        self.w1 = nn.Parameter(scale * torch.randn(num_blocks, self.block_size, self.block_size))
        self.w2 = nn.Parameter(scale * torch.randn(num_blocks, self.block_size, self.block_size))

    def forward(self, x):

        B, C, H, W = x.shape

        x = x.permute(0, 2, 3, 1)

        x_fft = torch.fft.rfft2(x, dim=(1,2), norm="ortho")

        real = x_fft.real
        imag = x_fft.imag

        real = real.reshape(B, H, W//2+1, self.num_blocks, self.block_size)
        imag = imag.reshape(B, H, W//2+1, self.num_blocks, self.block_size)

        real = torch.einsum("...bd,bdk->...bk", real, self.w1)
        imag = torch.einsum("...bd,bdk->...bk", imag, self.w2)

        x = torch.complex(real, imag)

        x = x.reshape(B, H, W//2+1, C)

        x = torch.fft.irfft2(x, s=(H,W), dim=(1,2), norm="ortho")

        x = x.permute(0,3,1,2)

        return x


class ConvNeXtBlock(nn.Module):

    def __init__(self, dim, drop_path=0., layer_scale_init_value=1e-6):

        super().__init__()

        self.dwconv = nn.Conv2d(dim, dim, kernel_size=7, padding=3, groups=dim)

        self.norm = LayerNorm(dim, eps=1e-6)

        self.pwconv1 = nn.Linear(dim, 4 * dim)

        self.act = nn.GELU()

        self.pwconv2 = nn.Linear(4 * dim, dim)

        if layer_scale_init_value > 0:
            self.gamma = nn.Parameter(layer_scale_init_value * torch.ones(dim))
        else:
            self.gamma = None

        self.drop_path = DropPath(drop_path) if drop_path > 0 else nn.Identity()

    def forward(self, x):

        input = x

        x = self.dwconv(x)

        x = x.permute(0,2,3,1)

        x = self.norm(x)

        x = self.pwconv1(x)

        x = self.act(x)

        x = self.pwconv2(x)

        if self.gamma is not None:
            x = self.gamma * x

        x = x.permute(0,3,1,2)

        x = input + self.drop_path(x)

        return x

@MODELS.register_module()
class ConvNeXtAFNO(nn.Module):

    def __init__(
        self,
        in_chans=3,
        embed_dims=[96,192,384,768],
        depths=[3,3,9,3],
        drop_path_rate=0.1
    ):

        super().__init__()
        self.depths = depths
        self.embed_dims = embed_dims

        self.downsample_layers = nn.ModuleList()

        stem = nn.Sequential(
            nn.Conv2d(in_chans, embed_dims[0], kernel_size=4, stride=4),
            LayerNorm(embed_dims[0], eps=1e-6, data_format="channels_first"),
        )

        self.downsample_layers.append(stem)

        for i in range(3):

            downsample_layer = nn.Sequential(
                LayerNorm(embed_dims[i], eps=1e-6, data_format="channels_first"),
                nn.Conv2d(embed_dims[i], embed_dims[i+1], kernel_size=2, stride=2),
            )

            self.downsample_layers.append(downsample_layer)


        self.stages = nn.ModuleList()

        dp_rates = [x.item() for x in torch.linspace(0, drop_path_rate, sum(depths))]

        cur = 0

        for i in range(4):

            blocks = []

            for j in range(depths[i]):

                blocks.append(
                    ConvNeXtBlock(
                        dim=embed_dims[i],
                        drop_path=dp_rates[cur + j],
                    )
                )

            self.stages.append(nn.Sequential(*blocks))

            cur += depths[i]


        # AFNO after stage3
        self.afno = AFNO2D(embed_dims[2])

        self.apply(self._init_weights)


    def _init_weights(self, m):

        if isinstance(m, (nn.Conv2d, nn.Linear)):
            trunc_normal_(m.weight, std=0.02)

            if m.bias is not None:
                nn.init.constant_(m.bias, 0)


    def forward(self, x):

        outputs = []

        for i in range(4):

            x = self.downsample_layers[i](x)

            x = self.stages[i](x)

            if i == 2:   # Apply AFNO after stage3
                x = x + self.afno(x)

            outputs.append(x)

        return outputs