# configs/comp_potsdam/seaformer_tiny_potsdam.py
default_scope = 'mmseg'

crop_size = (512, 512)
num_classes = 6
ignore_index = 255
norm_cfg = dict(type='SyncBN', requires_grad=True)

# ---------------- model ----------------
model = dict(
    type='SeaFormerSegmentorAllInOne',

    # 1) 这里加 ignore_index（给 segmentor 用）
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

    # 2) backbone 的 type 必须写你真正注册到 MODELS 里的类名
    #    你贴的原库里是 SeaFormer（@BACKBONES.register_module()）
    #    如果你 allinone 里也是用 @MODELS.register_module() 注册了 SeaFormer，
    #    那就写 SeaFormer；不要写 SeaFormerBackbone（除非你自己就叫这个名字）
    backbone=dict(
        type='SeaFormer',
        cfgs=[
            [[3, 1, 16, 1], [3, 4, 16, 2], [3, 3, 16, 1]],   # cfg1
            [[5, 3, 32, 2], [5, 3, 32, 1]],                   # cfg2
            [[3, 3, 64, 2], [3, 3, 64, 1]],                   # cfg3
            [[5, 3, 128, 2]],                                 # cfg4
            [[3, 6, 160, 2]],                                 # cfg5
        ],
        channels=[16, 16, 32, 64, 128, 160],
        emb_dims=[128, 160],
        key_dims=[16, 24],
        depths=[2, 2],
        num_heads=4,
        drop_path_rate=0.1,
        norm_cfg=norm_cfg,
        init_cfg=None,   # 跑通后再上预训练
    ),

    # 3) decode_head 的 type 也必须是你真正注册到 MODELS 里的类名
    #    你 allinone 里如果写的是 SimpleSegformerHead 并 @MODELS.register_module() 了，就保持不变
    decode_head=dict(
        type='SimpleSegformerHead',
        in_channels=[32, 128, 160],
        in_index=[0, 1, 2],   # 建议补上（你的 head 如果没用到也不影响）
        channels=96,
        num_classes=num_classes,
        norm_cfg=norm_cfg,
        align_corners=False,  # 建议补上
        dropout_ratio=0.1,
    ),

    # 4) 这里删掉 ignore_index（不要传）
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
    dict(type='RandomCrop', crop_size=crop_size, cat_max_ratio=0.75),
    dict(type='RandomFlip', prob=0.5, direction='horizontal'),
    dict(type='RandomFlip', prob=0.5, direction='vertical'),
    dict(type='PhotoMetricDistortion'),

    # 如果你之前“RemapBoundaryToIgnore”已经跑通了，就打开这两行
    # dict(type='RemapBoundaryToIgnore', boundary_id=6, ignore_index=ignore_index),

    dict(type='PackSegInputs'),
]

val_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='LoadAnnotations'),
    dict(type='Resize', scale=crop_size, keep_ratio=False),

    # 同上：如果你之前 RemapBoundaryToIgnore 已经注册并跑通，就打开
    # dict(type='RemapBoundaryToIgnore', boundary_id=6, ignore_index=ignore_index),

    dict(
        type='PackSegInputs',
        meta_keys=('img_path', 'seg_map_path', 'ori_shape', 'img_shape', 'pad_shape', 'scale_factor'),
    ),
]

# ---------------- dataloaders ----------------
train_dataloader = dict(
    batch_size=4,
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
    batch_size=2,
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
# SeaFormer 这种混合 Conv+Attention，AdamW 更省心；如果你想对齐论文也能改 SGD
optim_wrapper = dict(
    type='OptimWrapper',
    optimizer=dict(type='AdamW', lr=6e-5, betas=(0.9, 0.999), weight_decay=0.01),
    paramwise_cfg=dict(custom_keys={'norm': dict(decay_mult=0.0)}),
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
work_dir = 'work_dirs/comp_potsdam/seaformer'
