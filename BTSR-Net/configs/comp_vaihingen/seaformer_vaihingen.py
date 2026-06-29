default_scope = 'mmseg'

crop_size = (512, 512)
num_classes = 6
ignore_index = 255
norm_cfg = dict(type='SyncBN', requires_grad=True)

# ---------------- model ----------------
model = dict(
    type='SeaFormerSegmentorAllInOne',

    ignore_index=ignore_index,

    data_preprocessor=dict(
        type='SegDataPreProcessor',
        bgr_to_rgb=True,
        mean=[123.675, 116.28, 103.53],
        std=[58.395, 57.12, 57.375],
        pad_val=0,
        seg_pad_val=ignore_index,
        size_divisor=32,
    ),

    backbone=dict(
        type='SeaFormer',
        cfgs=[
            [[3, 1, 16, 1], [3, 4, 16, 2], [3, 3, 16, 1]],
            [[5, 3, 32, 2], [5, 3, 32, 1]],
            [[3, 3, 64, 2], [3, 3, 64, 1]],
            [[5, 3, 128, 2]],
            [[3, 6, 160, 2]],
        ],
        channels=[16, 16, 32, 64, 128, 160],
        emb_dims=[128, 160],
        key_dims=[16, 24],
        depths=[2, 2],
        num_heads=4,
        drop_path_rate=0.1,
        norm_cfg=norm_cfg,

        # ❗ 无预训练，保持 None
        init_cfg=None,
    ),

    decode_head=dict(
        type='SimpleSegformerHead',
        in_channels=[32, 128, 160],
        in_index=[0, 1, 2],
        channels=96,
        num_classes=num_classes,
        norm_cfg=norm_cfg,
        align_corners=False,
        dropout_ratio=0.1,
    ),

    decode_loss=dict(
        type='CrossEntropyLoss',
        use_sigmoid=False,
        loss_weight=1.0,
    ),

    train_cfg=dict(),
    test_cfg=dict(
        mode='slide',
        crop_size=crop_size,
        stride=(341, 341),
    ),
)

# ---------------- pipelines ----------------
train_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='LoadAnnotations'),
    dict(type='Resize', scale=crop_size, keep_ratio=False),

    # ⭐ 关键修复 1：放宽裁剪，避免小类被裁没
    dict(type='RandomCrop', crop_size=crop_size, cat_max_ratio=0.95),

    dict(type='RandomFlip', prob=0.5, direction='horizontal'),
    dict(type='RandomFlip', prob=0.5, direction='vertical'),
    dict(type='PhotoMetricDistortion'),
    dict(type='PackSegInputs'),
]

val_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='LoadAnnotations'),
    dict(type='Resize', scale=crop_size, keep_ratio=False),
    dict(
        type='PackSegInputs',
        meta_keys=('img_path', 'seg_map_path', 'ori_shape',
                   'img_shape', 'pad_shape', 'scale_factor'),
    ),
]

# ---------------- dataloaders ----------------
train_dataloader = dict(
    batch_size=4,
    num_workers=4,
    persistent_workers=True,
    sampler=dict(type='InfiniteSampler', shuffle=True),
    dataset=dict(
        type='VaihingenDataset',
        data_root='data/Vaihingen',
        data_prefix=dict(img_path='images/train', seg_map_path='masks/train'),
        ann_file='splits/train.txt',
        pipeline=train_pipeline,
        reduce_zero_label=False,
    ),
)

val_dataloader = dict(
    batch_size=2,
    num_workers=2,
    persistent_workers=False,
    sampler=dict(type='DefaultSampler', shuffle=False),
    dataset=dict(
        type='VaihingenDataset',
        data_root='data/Vaihingen',
        data_prefix=dict(img_path='images/val', seg_map_path='masks/val'),
        ann_file='splits/val.txt',
        pipeline=val_pipeline,
        reduce_zero_label=False,
    ),
)

test_dataloader = val_dataloader

# ---------------- metrics ----------------
val_evaluator = dict(
    type='IoUMetric',
    iou_metrics=['mIoU', 'mFscore'],
    nan_to_num=0,   # ⭐ 关键修复 2：彻底杜绝 nan
)
test_evaluator = val_evaluator

# ---------------- optim & sched ----------------
optim_wrapper = dict(
    type='OptimWrapper',
    optimizer=dict(
        type='AdamW',

        # ⭐ 关键修复 3：学习率显著提高（无预训练必须）
        lr=3e-4,

        betas=(0.9, 0.999),
        weight_decay=0.01
    ),
    paramwise_cfg=dict(custom_keys={'norm': dict(decay_mult=0.0)}),
)

param_scheduler = [
    dict(type='LinearLR', start_factor=1e-6, by_epoch=False, begin=0, end=1500),
    dict(type='PolyLR', eta_min=0.0, power=1.0,
         by_epoch=False, begin=1500, end=80000),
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
    checkpoint=dict(
        type='CheckpointHook',
        by_epoch=False,
        interval=2000,
        save_best='mIoU'
    ),
)

custom_hooks = [dict(type='PrettyTrainInfoHook', interval=50)]

dist_cfg = dict(backend='nccl')
work_dir = 'work_dirs/comp_vaihingen/seaformer'
