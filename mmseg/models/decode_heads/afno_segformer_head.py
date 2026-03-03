import torch
import torch.nn as nn
import torch.nn.functional as F
from mmseg.registry import MODELS
from .decode_head import BaseDecodeHead

class MLP2D(nn.Module):
    def __init__(self, c1, c2):
        super().__init__()
        self.proj = nn.Linear(c1, c2)

    def forward(self, x):
        x = x.flatten(2).transpose(1, 2)
        return self.proj(x)

@MODELS.register_module()
class AFNOSegFormerHead(BaseDecodeHead):
    def __init__(self, embedding_dim=512, **kwargs):
        super().__init__(input_transform='multiple_select', **kwargs)
        self.embedding_dim = embedding_dim

        c1, c2, c3, c4 = self.in_channels

        self.linear_c4 = MLP2D(c4, embedding_dim)
        self.linear_c3 = MLP2D(c3, embedding_dim)
        self.linear_c2 = MLP2D(c2, embedding_dim)
        self.linear_c1 = MLP2D(c1, embedding_dim)

        self.fuse = nn.Sequential(
            nn.Conv2d(embedding_dim * 4, embedding_dim, 1, bias=False),
            nn.BatchNorm2d(embedding_dim),
            nn.ReLU(inplace=True)
        )

    def resize(self, input, size=None, scale_factor=None):
        return F.interpolate(
            input,
            size=size,
            scale_factor=scale_factor,
            mode='bilinear',
            align_corners=self.align_corners
        )

    def forward(self, inputs):
        inputs = self._transform_inputs(inputs)
        c1, c2, c3, c4 = inputs

        n, _, h, w = c4.shape

        _c4 = self.linear_c4(c4).permute(0, 2, 1).contiguous().view(n, self.embedding_dim, h, w)
        _c4 = self.resize(_c4, size=c1.shape[2:])

        _c3 = self.linear_c3(c3).permute(0, 2, 1).contiguous().view(
            n, self.embedding_dim, c3.shape[2], c3.shape[3])
        _c3 = self.resize(_c3, size=c1.shape[2:])

        _c2 = self.linear_c2(c2).permute(0, 2, 1).contiguous().view(
            n, self.embedding_dim, c2.shape[2], c2.shape[3])
        _c2 = self.resize(_c2, size=c1.shape[2:])

        _c1 = self.linear_c1(c1).permute(0, 2, 1).contiguous().view(
            n, self.embedding_dim, c1.shape[2], c1.shape[3])
        _c = self.fuse(torch.cat([_c4, _c3, _c2, _c1], dim=1))
        output = self.cls_seg(_c)
        return output
