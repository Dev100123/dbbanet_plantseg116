import torch
from torch import nn
import torch.nn.functional as F
from timm.models.layers import DropPath, trunc_normal_, to_2tuple
import math
from mmseg.registry import MODELS

class OverlapPatchEmbed2D(nn.Module):
    def __init__(self, img_size=224, patch_size=7, stride=4, in_chans=3, embed_dim=768, groups=1):
        super().__init__()
        img_size = to_2tuple(img_size) if isinstance(img_size, int) else img_size
        patch_size = to_2tuple(patch_size) if isinstance(patch_size, int) else patch_size
        self.img_size = img_size
        self.patch_size = patch_size
        self.H, self.W = img_size[0] // patch_size[0], img_size[1] // patch_size[1]
        self.num_patches = self.H * self.W
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=stride,
                              padding=(patch_size[0] // 2, patch_size[1] // 2), groups=groups)
        self.norm = nn.LayerNorm(embed_dim)
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if m.bias is not None: nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)
        elif isinstance(m, nn.Conv2d):
            fan_out = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
            fan_out //= m.groups
            m.weight.data.normal_(0, math.sqrt(2.0 / fan_out))
            if m.bias is not None: m.bias.data.zero_()

    def forward(self, x):
        x = self.proj(x)
        B, C, H, W = x.shape
        x = x.flatten(2).transpose(1, 2).contiguous()
        x = self.norm(x)
        return x, H, W

class DWConv2D(nn.Module):
    def __init__(self, dim=768):
        super().__init__()
        self.dwconv = nn.Conv2d(dim, dim, kernel_size=3, stride=1, padding=1, groups=dim)
    def forward(self, x, H, W):
        B, N, C = x.shape
        x = x.transpose(1, 2).contiguous().view(B, C, H, W)
        x = self.dwconv(x)
        x = x.flatten(2).transpose(1, 2).contiguous()
        return x

class Mlp2D(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU, drop=0.):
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
            trunc_normal_(m.weight, std=.02)
            if m.bias is not None: nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)
        elif isinstance(m, nn.Conv2d):
            fan_out = m.kernel_size[0]*m.kernel_size[1]*m.out_channels // m.groups
            m.weight.data.normal_(0, math.sqrt(2.0 / fan_out))
            if m.bias is not None: m.bias.data.zero_()

    def forward(self, x, H, W):
        x = self.fc1(x)
        x = self.dwconv(x, H, W)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x
    

class AFNO2D(nn.Module):
    def __init__(self,
                 dim,
                 num_blocks=8,
                 sparsity_threshold=0.0,
                 hard_thresholding_fraction=1.0,
                 hidden_size_factor=1):
        super().__init__()
        assert dim % num_blocks == 0

        self.dim = dim
        self.num_blocks = num_blocks
        self.block_size = dim // num_blocks
        self.hidden_size_factor = hidden_size_factor
        self.sparsity_threshold = sparsity_threshold
        self.hard_fraction = hard_thresholding_fraction

        scale = 1 / math.sqrt(dim)

        self.w1 = nn.Parameter(scale * torch.randn(
            2, num_blocks, self.block_size,
            self.block_size * hidden_size_factor))
        self.b1 = nn.Parameter(scale * torch.randn(
            2, num_blocks, self.block_size * hidden_size_factor))

        self.w2 = nn.Parameter(scale * torch.randn(
            2, num_blocks,
            self.block_size * hidden_size_factor,
            self.block_size))
        self.b2 = nn.Parameter(scale * torch.randn(
            2, num_blocks, self.block_size))

    def forward(self, x, H, W):
        B, N, C = x.shape
        residual = x

        x = x.reshape(B, H, W, C).float()

        x_fft = torch.fft.rfft2(x, dim=(1, 2), norm='ortho')
        real = x_fft.real
        imag = x_fft.imag

        real = real.reshape(B, H, W // 2 + 1,
                            self.num_blocks, self.block_size)
        imag = imag.reshape(B, H, W // 2 + 1,
                            self.num_blocks, self.block_size)

        total_modes = W // 2 + 1
        kept_modes = int(total_modes * self.hard_fraction)

        o1_real = torch.zeros(
            B, H, total_modes, self.num_blocks,
            self.block_size * self.hidden_size_factor,
            device=x.device)
        o1_imag = torch.zeros_like(o1_real)

        o1_real[:, :, :kept_modes] = F.relu(
            torch.einsum("...bi,bio->...bo",
                         real[:, :, :kept_modes], self.w1[0]) -
            torch.einsum("...bi,bio->...bo",
                         imag[:, :, :kept_modes], self.w1[1]) +
            self.b1[0])

        o1_imag[:, :, :kept_modes] = F.relu(
            torch.einsum("...bi,bio->...bo",
                         imag[:, :, :kept_modes], self.w1[0]) +
            torch.einsum("...bi,bio->...bo",
                         real[:, :, :kept_modes], self.w1[1]) +
            self.b1[1])

        o2_real = torch.zeros(
            B, H, total_modes, self.num_blocks,
            self.block_size, device=x.device)
        o2_imag = torch.zeros_like(o2_real)

        o2_real[:, :, :kept_modes] = (
            torch.einsum("...bi,bio->...bo",
                         o1_real[:, :, :kept_modes], self.w2[0]) -
            torch.einsum("...bi,bio->...bo",
                         o1_imag[:, :, :kept_modes], self.w2[1]) +
            self.b2[0])

        o2_imag[:, :, :kept_modes] = (
            torch.einsum("...bi,bio->...bo",
                         o1_imag[:, :, :kept_modes], self.w2[0]) +
            torch.einsum("...bi,bio->...bo",
                         o1_real[:, :, :kept_modes], self.w2[1]) +
            self.b2[1])

        if self.sparsity_threshold > 0:
            o2_real = F.softshrink(o2_real,
                                   lambd=self.sparsity_threshold)
            o2_imag = F.softshrink(o2_imag,
                                   lambd=self.sparsity_threshold)

        x_complex = torch.complex(o2_real, o2_imag)

        x = torch.fft.irfft2(
            x_complex, s=(H, W),
            dim=(1, 2), norm='ortho')

        x = x.reshape(B, N, C).type_as(residual)

        return x + residual

# class AFNO2D(nn.Module):
#     def __init__(self, hidden_size, num_blocks=8, sparsity_threshold=0.01, hard_thresholding_fraction=1.0, hidden_size_factor=1):
#         super().__init__()
#         assert hidden_size % num_blocks == 0
#         self.hidden_size = hidden_size
#         self.num_blocks = num_blocks
#         self.block_size = hidden_size // num_blocks
#         self.sparsity_threshold = sparsity_threshold
#         self.hard_fraction = hard_thresholding_fraction
#         self.hidden_size_factor = hidden_size_factor
#         scale = 0.02
#         self.w1 = nn.Parameter(scale*torch.randn(2,num_blocks,self.block_size,self.block_size*hidden_size_factor))
#         self.b1 = nn.Parameter(scale*torch.randn(2,num_blocks,self.block_size*hidden_size_factor))
#         self.w2 = nn.Parameter(scale*torch.randn(2,num_blocks,self.block_size*hidden_size_factor,self.block_size))
#         self.b2 = nn.Parameter(scale*torch.randn(2,num_blocks,self.block_size))

#     def forward(self, x, H, W):
#         B,N,C = x.shape
#         bias = x
#         x = x.float().view(B,H,W,C)
#         x_fft = torch.fft.rfft2(x, dim=(1,2), norm='ortho')
#         x_real, x_imag = x_fft.real, x_fft.imag
#         x_real = x_real.view(B,H,W//2+1,self.num_blocks,self.block_size)
#         x_imag = x_imag.view(B,H,W//2+1,self.num_blocks,self.block_size)
#         total_modes = W//2+1
#         kept_modes = int(total_modes*self.hard_fraction)
#         o1_real = torch.zeros(B,H,W//2+1,self.num_blocks,self.block_size*self.hidden_size_factor,device=x.device)
#         o1_imag = torch.zeros_like(o1_real)
#         o1_real[:,:,:kept_modes] = F.relu(torch.einsum("...bi,bio->...bo",x_real[:,:,:kept_modes],self.w1[0])-
#                                           torch.einsum("...bi,bio->...bo",x_imag[:,:,:kept_modes],self.w1[1])+self.b1[0])
#         o1_imag[:,:,:kept_modes] = F.relu(torch.einsum("...bi,bio->...bo",x_imag[:,:,:kept_modes],self.w1[0])+
#                                           torch.einsum("...bi,bio->...bo",x_real[:,:,:kept_modes],self.w1[1])+self.b1[1])
#         o2_real = torch.zeros(B,H,W//2+1,self.num_blocks,self.block_size,device=x.device)
#         o2_imag = torch.zeros_like(o2_real)
#         o2_real[:,:,:kept_modes] = torch.einsum("...bi,bio->...bo",o1_real[:,:,:kept_modes],self.w2[0]) - \
#                                    torch.einsum("...bi,bio->...bo",o1_imag[:,:,:kept_modes],self.w2[1]) + self.b2[0]
#         o2_imag[:,:,:kept_modes] = torch.einsum("...bi,bio->...bo",o1_imag[:,:,:kept_modes],self.w2[0]) + \
#                                    torch.einsum("...bi,bio->...bo",o1_real[:,:,:kept_modes],self.w2[1]) + self.b2[1]
#         x_real = o2_real
#         x_imag = o2_imag

#         x_real = F.softshrink(x_real, lambd=self.sparsity_threshold)
#         x_imag = F.softshrink(x_imag, lambd=self.sparsity_threshold)

#         x_complex = torch.complex(x_real, x_imag)
#         x_out = torch.fft.irfft2(x_complex, s=(H,W), dim=(1,2), norm='ortho')
#         x_out = x_out.view(B,N,C).type_as(bias)
#         return x_out + bias

class AFNOBlock2D(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.afno = AFNO2D(dim)
    def forward(self,x,H,W):
        # return self.afno(x,H,W)
        return self.afno(x,H,W)

class Block2D(nn.Module):
    def __init__(self, dim, mlp_ratio=4., drop_path=0., norm_layer=nn.LayerNorm):
        super().__init__()
        self.norm1 = norm_layer(dim)
        self.afno_block = AFNOBlock2D(dim)
        self.drop_path = DropPath(drop_path) if drop_path>0. else nn.Identity()
        self.norm2 = norm_layer(dim)
        self.mlp = Mlp2D(dim,int(dim*mlp_ratio))
    def forward(self,x,H,W):
        x = x + self.drop_path(self.afno_block(self.norm1(x),H,W))
        x = x + self.drop_path(self.mlp(self.norm2(x),H,W))
        return x

@MODELS.register_module()
class AFNOMixVisionTransformer(nn.Module):
    def __init__(self,img_size=224,in_chans=3,embed_dims=[64,128,256,512],depths=[3,4,6,3], mlp_ratios=[4, 4, 4, 4],drop_path_rate=0.):
        super().__init__()
        self.depths = depths
        self.patch_embed1 = OverlapPatchEmbed2D(img_size=img_size,patch_size=7,stride=4,in_chans=in_chans,embed_dim=embed_dims[0])
        self.patch_embed2 = OverlapPatchEmbed2D(img_size=img_size//4,patch_size=3,stride=2,in_chans=embed_dims[0],embed_dim=embed_dims[1])
        self.patch_embed3 = OverlapPatchEmbed2D(img_size=img_size//8,patch_size=3,stride=2,in_chans=embed_dims[1],embed_dim=embed_dims[2])
        self.patch_embed4 = OverlapPatchEmbed2D(img_size=img_size//16,patch_size=3,stride=2,in_chans=embed_dims[2],embed_dim=embed_dims[3])

        # stochastic depth decay rule (same as original Transformer)
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, sum(depths))]
        cur = 0

        # Stage 1
        self.block1 = nn.ModuleList([
            Block2D(
                dim=embed_dims[0],
                mlp_ratio=mlp_ratios[0],
                drop_path=dpr[cur + i]
            )
            for i in range(depths[0])
        ])
        self.norm1 = nn.LayerNorm(embed_dims[0])
        cur += depths[0]

        # Stage 2
        self.block2 = nn.ModuleList([
            Block2D(
                dim=embed_dims[1],
                mlp_ratio=mlp_ratios[1],
                drop_path=dpr[cur + i]
            )
            for i in range(depths[1])
        ])
        self.norm2 = nn.LayerNorm(embed_dims[1])
        cur += depths[1]

        # Stage 3
        self.block3 = nn.ModuleList([
            Block2D(
                dim=embed_dims[2],
                mlp_ratio=mlp_ratios[2],
                drop_path=dpr[cur + i]
            )
            for i in range(depths[2])
        ])
        self.norm3 = nn.LayerNorm(embed_dims[2])
        cur += depths[2]

        # Stage 4
        self.block4 = nn.ModuleList([
            Block2D(
                dim=embed_dims[3],
                mlp_ratio=mlp_ratios[3],
                drop_path=dpr[cur + i]
            )
            for i in range(depths[3])
        ])
        self.norm4 = nn.LayerNorm(embed_dims[3])

        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)
        elif isinstance(m, nn.Conv2d):
            fan_out = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
            fan_out //= m.groups
            m.weight.data.normal_(0, math.sqrt(2.0 / fan_out))
            if m.bias is not None:
                m.bias.data.zero_()

    # def init_weights(self, pretrained=None):
    #     if isinstance(pretrained, str):
    #         logger = get_root_logger()
    #         load_checkpoint(self, pretrained, map_location='cpu', strict=False, logger=logger)

    def reset_drop_path(self, drop_path_rate):
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, sum(self.depths))]
        cur = 0
        for i in range(self.depths[0]):
            self.block1[i].drop_path.drop_prob = dpr[cur + i]

        cur += self.depths[0]
        for i in range(self.depths[1]):
            self.block2[i].drop_path.drop_prob = dpr[cur + i]

        cur += self.depths[1]
        for i in range(self.depths[2]):
            self.block3[i].drop_path.drop_prob = dpr[cur + i]

        cur += self.depths[2]
        for i in range(self.depths[3]):
            self.block4[i].drop_path.drop_prob = dpr[cur + i]

    def freeze_patch_emb(self):
        self.patch_embed1.requires_grad = False

    @torch.jit.ignore
    def no_weight_decay(self):
        return {'pos_embed1', 'pos_embed2', 'pos_embed3', 'pos_embed4', 'cls_token'}  # has pos_embed may be better

    def get_classifier(self):
        return self.head

    def reset_classifier(self, num_classes, global_pool=''):
        self.num_classes = num_classes
        self.head = nn.Linear(self.embed_dim, num_classes) if num_classes > 0 else nn.Identity()


    def forward_features(self,x):
        B = x.shape[0]
        outs = []

        # Stage 1
        x,H,W = self.patch_embed1(x)
        for blk in self.block1: x = blk(x,H,W)
        x1 = self.norm1(x).view(B,H,W,-1).permute(0,3,1,2).contiguous()
        outs.append(x1)

        # Stage 2
        x,H,W = self.patch_embed2(x1)
        for blk in self.block2: x = blk(x,H,W)
        x2 = self.norm2(x).view(B,H,W,-1).permute(0,3,1,2).contiguous()
        outs.append(x2)

        # Stage 3
        x,H,W = self.patch_embed3(x2)
        for blk in self.block3: x = blk(x,H,W)
        x3 = self.norm3(x).view(B,H,W,-1).permute(0,3,1,2).contiguous()
        outs.append(x3)

        # Stage 4
        x,H,W = self.patch_embed4(x3)
        for blk in self.block4: x = blk(x,H,W)
        x4 = self.norm4(x).view(B,H,W,-1).permute(0,3,1,2).contiguous()
        outs.append(x4)

        return outs
    def forward(self,x):
        return self.forward_features(x)


