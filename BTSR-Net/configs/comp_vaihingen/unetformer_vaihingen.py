default_scope = 'mmseg'

# ================= basic =================
crop_size = (512, 512)
num_classes = 6
ignore_index = 255

# ================= custom imports =================
custom_imports = dict(
    imports=[
        'custom_models.unetformer_segmentor',
    ],
    allow_failed_imports=False
)

# ================= model =================
model = dict(
    type='UNetFormerSegmentor',

    data_preprocessor=dict(
        type='SegDataPreProcessor',
        bgr_to_rgb=True,
        mean=[123.675, 116.28, 103.53],
        std=[58.395, 57.12, 57.375],
        pad_val=0,
        seg_pad_val=ignore_index,
        size_divisor=32,
    ),

    # -------- UNetFormer params --------
    num_classes=num_classes,
    decode_channels=64,
    dropout=0.1,
    backbone_name='swsl_resnet18',
    pretrained=True,
    window_size=8,

    # -------- loss --------
    loss_decode=dict(
        type='CrossEntropyLoss',
        use_sigmoid=False,
        loss_weight=1.0
    ),
    loss_aux=dict(
        type='CrossEntropyLoss',
        use_sigmoid=False,
        loss_weight=0.4
    ),
    use_aux=True,

    train_cfg=dict(),
    test_cfg=dict(
        mode='slide',
        crop_size=crop_size,
        stride=(341, 341),
    ),
)

# ================= pipelines =================
train_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='LoadAnnotations'),
    dict(type='Resize', scale=crop_size, keep_ratio=False),

    # ⭐ 修复：放宽 cat_max_ratio，减少小类(如 car/clutter)被裁没的概率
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
        meta_keys=(
            'img_path', 'seg_map_path',
            'ori_shape', 'img_shape',
            'pad_shape', 'scale_factor'
        ),
    ),
]

# ================= dataloaders =================
train_dataloader = dict(
    batch_size=4,
    num_workers=4,
    persistent_workers=True,
    sampler=dict(type='InfiniteSampler', shuffle=True),
    dataset=dict(
        type='VaihingenDataset',
        data_root='data/Vaihingen',
        data_prefix=dict(
            img_path='images/train',
            seg_map_path='masks/train'
        ),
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
        data_prefix=dict(
            img_path='images/val',
            seg_map_path='masks/val'
        ),
        ann_file='splits/val.txt',
        pipeline=val_pipeline,
        reduce_zero_label=False,
    ),
)

test_dataloader = val_dataloader

# ================= metrics =================
# ⭐ 修复：彻底杜绝 nan（precision / fscore 分母为 0 时会变成 nan）
val_evaluator = dict(
    type='IoUMetric',
    iou_metrics=['mIoU', 'mFscore'],
    nan_to_num=0
)
test_evaluator = val_evaluator

# ================= optim & sched =================
optim_wrapper = dict(
    type='OptimWrapper',
    optimizer=dict(
        type='AdamW',
        lr=6e-5,                 # 保持不变（你是 pretrained）
        betas=(0.9, 0.999),
        weight_decay=0.01
    ),
)

param_scheduler = [
    dict(
        type='LinearLR',
        start_factor=1e-6,
        by_epoch=False,
        begin=0,
        end=1500
    ),
    dict(
        type='PolyLR',
        eta_min=0.0,
        power=1.0,
        by_epoch=False,
        begin=1500,
        end=80000
    ),
]

# ================= loops =================
train_cfg = dict(
    type='IterBasedTrainLoop',
    max_iters=80000,
    val_interval=2000
)
val_cfg = dict(type='ValLoop')
test_cfg = dict(type='TestLoop')

# ================= hooks =================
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

custom_hooks = [
    dict(type='PrettyTrainInfoHook', interval=50)
]

dist_cfg = dict(backend='nccl')

work_dir = 'work_dirs/comp_vaihingen/unetformer'
