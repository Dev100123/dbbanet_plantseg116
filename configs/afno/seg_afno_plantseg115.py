# _base_ = [
#     '/lustre/home/rchandraghosh/plantseg-latext/configs/_base_/default_runtime.py', '/lustre/home/rchandraghosh/plantseg-latext/configs/_base_/schedules/schedule_160k.py',
#     '/lustre/home/rchandraghosh/plantseg-latext/configs/_base_/datasets/plantseg115.py'
# ]

_base_ = '/lustre/home/rchandraghosh/plantseg-latext/configs/segnext/segnext_mscan-t_1xb16-adamw-40k_plantseg115-512x512.py'
# import torch
# torch.set_num_threads(1)
# torch.set_num_interop_threads(1)

# crop_size = (512, 512)

# data_preprocessor = dict(
#     type='SegDataPreProcessor',
#     mean=[123.675, 116.28, 103.53],
#     std=[58.395, 57.12, 57.375],
#     bgr_to_rgb=True,
#     pad_val=0,
#     seg_pad_val=255,
#     size=(512, 512),
#     test_cfg=dict(size_divisor=32))

# model = dict(
#     type='EncoderDecoder',
#     data_preprocessor=data_preprocessor,
#     backbone=dict(
#         type='AFNOMixVisionTransformer',
#         img_size=512,
#         embed_dims=[64, 128, 320, 512],
#         depths=[3, 4, 6, 3],
#         mlp_ratios=[4, 4, 4, 4],
#         in_chans=3,
#         norm_layer=dict(type='SyncBN', requires_grad=True),
#         drop_path_rate=0.1,
#     ),


# model settings
checkpoint_file = 'https://download.openmmlab.com/mmsegmentation/v0.5/pretrain/segnext/mscan_l_20230227-cef260d4.pth'  # noqa
ham_norm_cfg = dict(type='GN', num_groups=32, requires_grad=True)
model = dict(
    type='EncoderDecoder',
    backbone=dict(
        embed_dims=[64, 128, 320, 512],
        depths=[3, 5, 27, 3],
        init_cfg=dict(type='Pretrained', checkpoint=checkpoint_file),
        drop_path_rate=0.3,
        norm_cfg=dict(type='BN', requires_grad=True)),
    decode_head=dict(
        _delete_=True,
        type='AFNOSegFormerHead',
        in_channels=[64, 128, 320, 512],
        in_index=[0, 1, 2, 3],
        channels=1024,
        embedding_dim=1024,
        num_classes=116,
        align_corners=False,
        loss_decode=dict(
            type='CrossEntropyLoss', use_sigmoid=False, loss_weight=1.0)),
    # train_cfg=dict(),
    test_cfg=dict(mode='whole'))

train_cfg = dict(
    _delete_=True,
    type='IterBasedTrainLoop',
    max_iters=160000,
    val_interval=10000
)






















