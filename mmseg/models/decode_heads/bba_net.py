import torch
import torch.nn as nn
import torch.nn.functional as F
from mmseg.registry import MODELS
from .decode_head import BaseDecodeHead



class AttentionRefinementModule(nn.Module):
    def __init__(self, in_chan, out_chan):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_chan, out_chan, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_chan),
            nn.ReLU6(inplace=True)
        )
        self.attn = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(out_chan, out_chan, 1, bias=False),
            nn.BatchNorm2d(out_chan),
            nn.Sigmoid()
        )

    def forward(self, x):
        feat = self.conv(x)
        atten = self.attn(feat)
        return feat * atten


class FPN(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        c1, c2, c3, c4 = in_channels

        self.lateral4 = nn.Conv2d(c4, 256, 1)
        self.lateral3 = nn.Conv2d(c3, 256, 1)
        self.lateral2 = nn.Conv2d(c2, 256, 1)
        self.lateral1 = nn.Conv2d(c1, 256, 1)

        self.output = nn.Conv2d(256, 256, 3, padding=1)

    def forward(self, c1, c2, c3, c4):
        p4 = self.lateral4(c4)

        p3 = self.lateral3(c3) + F.interpolate(
            p4, size=c3.shape[2:], mode='bilinear', align_corners=False)

        p2 = self.lateral2(c2) + F.interpolate(
            p3, size=c2.shape[2:], mode='bilinear', align_corners=False)

        p1 = self.lateral1(c1) + F.interpolate(
            p2, size=c1.shape[2:], mode='bilinear', align_corners=False)

        return self.output(p1)



class FeatureFusionModule(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU6(inplace=True)
        )
        self.attn = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(out_channels, out_channels, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 1),
            nn.Sigmoid()
        )

    def forward(self, x1, x2):
        x = torch.cat([x1, x2], dim=1)
        feat = self.conv(x)
        attn = self.attn(feat)
        return feat * attn + feat

@MODELS.register_module()
class DBBADecodeHead(BaseDecodeHead):
    def __init__(self, **kwargs):
        super().__init__(input_transform='multiple_select', **kwargs)

        c1, c2, c3, c4 = self.in_channels

        self.fpn = FPN(self.in_channels)

        # self.arm16 = AttentionRefinementModule(c3, 128)
        # self.arm32 = AttentionRefinementModule(c4, 128)

        # self.text_conv16 = nn.Conv2d(128, 128, 3, padding=1)
        # self.text_conv32 = nn.Conv2d(128, 128, 3, padding=1)

        # self.edge_proj = nn.Conv2d(c4, 256, 1)

        # self.fusion = FeatureFusionModule(256 + 128, 128)

        # self.final_proj = nn.Conv2d(128 + 256, self.channels, 1)


        self.arm16 = AttentionRefinementModule(c3, 1024)
        self.arm32 = AttentionRefinementModule(c4, 1024)

        self.text_conv16 = nn.Conv2d(1024, 1024, 3, padding=1)
        self.text_conv32 = nn.Conv2d(1024, 1024, 3, padding=1)

        self.edge_proj = nn.Conv2d(c4, 256, 1)
        self.fusion = FeatureFusionModule(256 + 1024, 1024)  
        self.final_proj = nn.Conv2d(1024 + 256, self.channels, 1) 

    def resize(self, x, size):
        return F.interpolate(
            x,
            size=size,
            mode='bilinear',
            align_corners=self.align_corners
        )

    def forward(self, inputs):
        inputs = self._transform_inputs(inputs)
        c1, c2, c3, c4 = inputs

        spatial_feat = self.fpn(c1, c2, c3, c4)

        feat32 = self.arm32(c4)
        feat32_up = self.resize(feat32, c3.shape[2:])
        feat32_up = self.text_conv32(feat32_up)

        feat16 = self.arm16(c3) + feat32_up

        text_feat = self.resize(
            self.text_conv16(feat16),
            spatial_feat.shape[2:]
        )

        edge_feat = self.resize(
            self.edge_proj(c4),
            spatial_feat.shape[2:]
        )

        fusion_feat = self.fusion(spatial_feat, text_feat)
        fusion_feat = torch.cat([fusion_feat, edge_feat], dim=1)

        fusion_feat = self.final_proj(fusion_feat)

        output = self.cls_seg(fusion_feat)
        return output
