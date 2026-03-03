_base_ = [
    '/lustre/home/rchandraghosh/plantseg-latext/configs/_base_/default_runtime.py', '/lustre/home/rchandraghosh/plantseg-latext/configs/_base_/schedules/schedule_40k.py',
    '/lustre/home/rchandraghosh/plantseg-latext/configs/_base_/datasets/plantseg115.py'
]

import torch
torch.set_num_threads(1)
torch.set_num_interop_threads(1)


crop_size = (512, 512)

data_preprocessor = dict(
    type='SegDataPreProcessor',
    mean=[123.675, 116.28, 103.53],
    std=[58.395, 57.12, 57.375],
    bgr_to_rgb=True,
    pad_val=0,
    seg_pad_val=255,
    size=(512, 512),
)

model = dict(
    type='EncoderDecoder',
    data_preprocessor=data_preprocessor,
    backbone=dict(
        type='AFNOMixVisionTransformer',
        img_size=512,
        embed_dims=[64, 128, 320, 512],
        depths=[3, 4, 6, 3],
        mlp_ratios=[4, 4, 4, 4],
        in_chans=3,
        drop_path_rate=0.1,
    ),
    decode_head=dict(
        type='DBBADecodeHead',
        in_channels=[64, 128, 320, 512],
        in_index=[0, 1, 2, 3],
        channels=1024,
        num_classes=116,
        align_corners=False,
        loss_decode=dict(
            type='CrossEntropyLoss',
            use_sigmoid=False,
            loss_weight=1.0),
    ),
    # train_cfg=dict(),
    test_cfg=dict(mode='whole')
)

# dataset settings
train_dataloader = dict(batch_size=8)

train_cfg = dict(
    _delete_=True,
    type='IterBasedTrainLoop',
    max_iters=320000,
    val_interval=10000
)

# optimizer
optim_wrapper = dict(
    _delete_=True,
    type='OptimWrapper',
    optimizer=dict(
        type='AdamW', lr=0.00006, betas=(0.9, 0.999), weight_decay=0.01),
    paramwise_cfg=dict(
        custom_keys={
            'pos_block': dict(decay_mult=0.),
            'norm': dict(decay_mult=0.),
            'head': dict(lr_mult=10.)
        }))

param_scheduler = [
    dict(
        type='LinearLR', start_factor=1e-6, by_epoch=False, begin=0, end=1500),
    dict(
        type='PolyLR',
        power=1.0,
        begin=1500,
        end=320000,
        eta_min=0.0,
        by_epoch=False,
    )
]


















