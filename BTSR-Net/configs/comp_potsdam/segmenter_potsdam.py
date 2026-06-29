# configs/comp_potsdam/segmenter_vitb16_mask_potsdam.py
default_scope = 'mmseg'

crop_size = (512, 512)
num_classes = 6

# Segmenter/ViT 常用 LN
backbone_norm_cfg = dict(type='LN', eps=1e-6, requires_grad=True)

# 预训练权重（建议先下载到本地再用本地路径）
checkpoint = (
    'https://download.openmmlab.com/mmsegmentation/v0.5/pretrain/segmenter/'
    'vit_base_p16_384_20220308-96dfe169.pth'
)

model = dict(
    type='EncoderDecoder',
    data_preprocessor=dict(
        type='SegDataPreProcessor',
        bgr_to_rgb=True,
        # 你工程其他模型用的是 ImageNet mean/std；
        # Segmenter 原 config 用 127.5/127.5（[-1,1]归一化风格）。
        # 为保证“对比公平+工程一致”，这里统一用你工程的 ImageNet norm。
        mean=[123.675, 116.28, 103.53],
        std=[58.395, 57.12, 57.375],
        pad_val=0,
        seg_pad_val=255,
        size_divisor=32,
    ),
    backbone=dict(
        type='VisionTransformer',
        img_size=crop_size,
        patch_size=16,
        in_channels=3,
        embed_dims=768,
        num_layers=12,
        num_heads=12,
        drop_path_rate=0.1,
        attn_drop_rate=0.0,
        drop_rate=0.0,
        final_norm=True,
        norm_cfg=backbone_norm_cfg,
        with_cls_token=True,
        interpolate_mode='bicubic',
        init_cfg=dict(type='Pretrained', checkpoint=checkpoint),
    ),
    decode_head=dict(
        type='SegmenterMaskTransformerHead',
        in_channels=768,
        channels=768,
        num_classes=num_classes,
        num_layers=2,
        num_heads=12,
        embed_dims=768,
        dropout_ratio=0.0,
        loss_decode=dict(type='CrossEntropyLoss', use_sigmoid=False, loss_weight=1.0),
    ),
    train_cfg=dict(),
    test_cfg=dict(
        mode='slide',
        crop_size=crop_size,
        stride=(341, 341),  # 与你其它 potsdam 实验统一
    ),
)

# ---------------- pipelines ----------------
train_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='LoadAnnotations'),
    dict(type='Resize', scale=(512, 512), keep_ratio=False),
    dict(type='RandomCrop', crop_size=crop_size, cat_max_ratio=0.75),
    dict(type='RandomFlip', prob=0.5, direction='horizontal'),
    dict(type='RandomFlip', prob=0.5, direction='vertical'),
    dict(type='PhotoMetricDistortion'),
    dict(type='PackSegInputs'),
]

val_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='LoadAnnotations'),
    dict(type='Resize', scale=(512, 512), keep_ratio=False),
    dict(
        type='PackSegInputs',
        meta_keys=('img_path', 'seg_map_path', 'ori_shape', 'img_shape', 'pad_shape', 'scale_factor'),
    ),
]

# ---------------- dataloaders ----------------
train_dataloader = dict(
    batch_size=1,   # ViT-B/16 + 512，16GB建议从1开始
    num_workers=4,
    persistent_workers=True,
    sampler=dict(type='InfiniteSampler', shuffle=True),
    dataset=dict(
        type='PotsdamDataset',
        data_root='data/Potsdam',
        data_prefix=dict(img_path='images/train', seg_map_path='masks/train'),
        ann_file='splits/train.txt',
        pipeline=train_pipeline,
        reduce_zero_label=False,
    ),
)

val_dataloader = dict(
    batch_size=1,
    num_workers=2,
    persistent_workers=False,
    sampler=dict(type='DefaultSampler', shuffle=False),
    dataset=dict(
        type='PotsdamDataset',
        data_root='data/Potsdam',
        data_prefix=dict(img_path='images/val', seg_map_path='masks/val'),
        ann_file='splits/val.txt',
        pipeline=val_pipeline,
        reduce_zero_label=False,
    ),
)
test_dataloader = val_dataloader

# ---------------- metrics ----------------
val_evaluator = dict(type='IoUMetric', iou_metrics=['mIoU', 'mFscore'])
test_evaluator = val_evaluator

# ---------------- optim & sched ----------------
# 你原始 segmenter config 写的是 optimizer(lr=0.001, wd=0.0)，通常配的是 AdamW/SGD 之一。
# 为了与你 Transformer 组（segformer/swin/convnext）一致且稳定，这里用 AdamW。
optim_wrapper = dict(
    type='OptimWrapper',
    optimizer=dict(type='AdamW', lr=1e-4, betas=(0.9, 0.999), weight_decay=0.0),
    # 等效 batch 提升：用梯度累积（与“公平训练”更一致）
    accumulative_counts=2,   # 等效 batch=2（可按显存再调）
)

param_scheduler = [
    dict(type='LinearLR', start_factor=1e-6, by_epoch=False, begin=0, end=1500),
    dict(type='PolyLR', eta_min=0.0, power=1.0, by_epoch=False, begin=1500, end=80000),
]

# ---------------- loops ----------------
train_cfg = dict(type='IterBasedTrainLoop', max_iters=80000, val_interval=2000)
val_cfg = dict(type='ValLoop')
test_cfg = dict(type='TestLoop')

# ---------------- hooks ----------------
default_hooks = dict(
    timer=dict(type='IterTimerHook'),
    logger=dict(type='LoggerHook', interval=2000),
    param_scheduler=dict(type='ParamSchedulerHook'),
    checkpoint=dict(type='CheckpointHook', by_epoch=False, interval=2000, save_best='mIoU'),
)
custom_hooks = [dict(type='PrettyTrainInfoHook', interval=50)]

dist_cfg = dict(backend='nccl')

work_dir = 'work_dirs/comp_potsdam/segmenter'
