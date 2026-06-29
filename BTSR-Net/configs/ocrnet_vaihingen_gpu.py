crop_size = (
    512,
    512,
)
custom_hooks = [
    dict(interval=50, type='PrettyTrainInfoHook'),
]
custom_imports = dict(
    allow_failed_imports=False,
    imports=[
        'custom_models.my_encoder_decoder',
        'custom_models.boundary_head',
        'custom_models.topology_head',
        'custom_models.structure_refine_head',
    ])
default_hooks = dict(
    checkpoint=dict(
        by_epoch=False, interval=2000, save_best='mIoU',
        type='CheckpointHook'),
    logger=dict(interval=2000, type='LoggerHook'),
    param_scheduler=dict(type='ParamSchedulerHook'),
    timer=dict(type='IterTimerHook'))
default_scope = 'mmseg'
dist_cfg = dict(backend='nccl')
model = dict(
    auxiliary_head=dict(
        align_corners=False,
        channels=720,
        concat_input=False,
        dropout_ratio=0.0,
        in_channels=[
            48,
            96,
            192,
            384,
        ],
        in_index=[
            0,
            1,
            2,
            3,
        ],
        input_transform='resize_concat',
        kernel_size=1,
        loss_decode=dict(
            loss_weight=0.4, type='CrossEntropyLoss', use_sigmoid=False),
        norm_cfg=dict(requires_grad=True, type='SyncBN'),
        num_classes=6,
        num_convs=1,
        type='FCNHead'),
    backbone=dict(
        extra=dict(
            stage1=dict(
                block='BOTTLENECK',
                num_blocks=(4, ),
                num_branches=1,
                num_channels=(64, ),
                num_modules=1),
            stage2=dict(
                block='BASIC',
                num_blocks=(
                    4,
                    4,
                ),
                num_branches=2,
                num_channels=(
                    48,
                    96,
                ),
                num_modules=1),
            stage3=dict(
                block='BASIC',
                num_blocks=(
                    4,
                    4,
                    4,
                ),
                num_branches=3,
                num_channels=(
                    48,
                    96,
                    192,
                ),
                num_modules=4),
            stage4=dict(
                block='BASIC',
                num_blocks=(
                    4,
                    4,
                    4,
                    4,
                ),
                num_branches=4,
                num_channels=(
                    48,
                    96,
                    192,
                    384,
                ),
                num_modules=3)),
        in_channels=3,
        init_cfg=dict(
            checkpoint='open-mmlab://msra/hrnetv2_w48', type='Pretrained'),
        type='HRNet'),
    boundary_head=dict(
        act_cfg=dict(type='ReLU'),
        align_corners=False,
        channels=256,
        in_channels=[
            48,
            96,
            192,
            384,
        ],
        in_index=[
            0,
            1,
            2,
            3,
        ],
        input_transform='resize_concat',
        loss_boundary_weight=1.0,
        loss_distance_weight=0.4,
        norm_cfg=dict(requires_grad=True, type='SyncBN'),
        num_dist_classes=3,
        type='BoundaryDistanceHead'),
    boundary_width=2,
    bt_consistency_weight=0.02,
    data_preprocessor=dict(
        bgr_to_rgb=True,
        mean=[
            123.675,
            116.28,
            103.53,
        ],
        pad_val=0,
        seg_pad_val=255,
        size_divisor=32,
        std=[
            58.395,
            57.12,
            57.375,
        ],
        type='SegDataPreProcessor'),
    decode_head=dict(
        align_corners=False,
        channels=512,
        dropout_ratio=0.0,
        in_channels=[
            48,
            96,
            192,
            384,
        ],
        in_index=[
            0,
            1,
            2,
            3,
        ],
        input_transform='resize_concat',
        loss_decode=dict(
            loss_weight=1.0, type='CrossEntropyLoss', use_sigmoid=False),
        norm_cfg=dict(requires_grad=True, type='SyncBN'),
        num_classes=6,
        ocr_channels=256,
        type='OCRHead'),
    ignore_index=255,
    refine_head=dict(
        align_corners=False,
        mid_channels=64,
        num_classes=6,
        seg_in_channels=6,
        struct_in_channels=5,
        type='StructureRefineHead'),
    refine_infer_lambda=0.2,
    refine_loss_weight=0.4,
    test_cfg=dict(crop_size=(
        512,
        512,
    ), mode='slide', stride=(
        341,
        341,
    )),
    topology_fuse_channels=[
        48,
        96,
        192,
        384,
    ],
    topology_fuse_index=-1,
    topology_head=dict(
        align_corners=False,
        channels=256,
        guide_channels=384,
        in_channels=[
            48,
            96,
            192,
            384,
        ],
        in_index=[
            0,
            1,
            2,
            3,
        ],
        input_transform='resize_concat',
        trans_drop=0.0,
        trans_heads=4,
        trans_layers=1,
        trans_mlp_ratio=4.0,
        trans_reduction=2,
        type='TopologyHead'),
    topology_lambda=0.5,
    topology_loss_weight=0.2,
    train_cfg=dict(),
    type='MyEncoderDecoder')
norm_cfg = dict(requires_grad=True, type='SyncBN')
num_classes = 6
optim_wrapper = dict(
    accumulative_counts=4,
    optimizer=dict(lr=0.01, momentum=0.9, type='SGD', weight_decay=0.0005),
    type='OptimWrapper')
param_scheduler = [
    dict(
        begin=0,
        by_epoch=False,
        end=40000,
        eta_min=0.0001,
        power=0.9,
        type='PolyLR'),
]
test_cfg = dict(type='TestLoop')
test_dataloader = dict(
    batch_size=2,
    dataset=dict(
        ann_file='splits/val.txt',
        data_prefix=dict(img_path='images/val', seg_map_path='masks/val'),
        data_root='data/Vaihingen',
        pipeline=[
            dict(type='LoadImageFromFile'),
            dict(type='LoadAnnotations'),
            dict(keep_ratio=False, scale=(
                512,
                512,
            ), type='Resize'),
            dict(
                meta_keys=(
                    'img_path',
                    'seg_map_path',
                    'ori_shape',
                    'img_shape',
                    'pad_shape',
                    'scale_factor',
                ),
                type='PackSegInputs'),
        ],
        reduce_zero_label=False,
        type='VaihingenDataset'),
    num_workers=2,
    persistent_workers=False,
    sampler=dict(shuffle=False, type='DefaultSampler'))
test_evaluator = dict(
    iou_metrics=[
        'mIoU',
        'mFscore',
    ], type='IoUMetric')
test_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(keep_ratio=False, scale=(
        512,
        512,
    ), type='Resize'),
    dict(
        meta_keys=(
            'img_path',
            'seg_map_path',
            'ori_shape',
            'img_shape',
            'pad_shape',
            'scale_factor',
        ),
        type='PackSegInputs'),
]
train_cfg = dict(max_iters=80000, type='IterBasedTrainLoop', val_interval=2000)
train_dataloader = dict(
    batch_size=4,
    dataset=dict(
        ann_file='splits/train.txt',
        data_prefix=dict(img_path='images/train', seg_map_path='masks/train'),
        data_root='data/Vaihingen',
        pipeline=[
            dict(type='LoadImageFromFile'),
            dict(type='LoadAnnotations'),
            dict(keep_ratio=False, scale=(
                512,
                512,
            ), type='Resize'),
            dict(
                cat_max_ratio=0.75, crop_size=(
                    512,
                    512,
                ), type='RandomCrop'),
            dict(direction='horizontal', prob=0.5, type='RandomFlip'),
            dict(direction='vertical', prob=0.5, type='RandomFlip'),
            dict(type='PhotoMetricDistortion'),
            dict(type='PackSegInputs'),
        ],
        reduce_zero_label=False,
        type='VaihingenDataset'),
    num_workers=4,
    persistent_workers=True,
    sampler=dict(shuffle=True, type='InfiniteSampler'))
train_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='LoadAnnotations'),
    dict(keep_ratio=False, scale=(
        512,
        512,
    ), type='Resize'),
    dict(cat_max_ratio=0.75, crop_size=(
        512,
        512,
    ), type='RandomCrop'),
    dict(direction='horizontal', prob=0.5, type='RandomFlip'),
    dict(direction='vertical', prob=0.5, type='RandomFlip'),
    dict(type='PhotoMetricDistortion'),
    dict(type='PackSegInputs'),
]
val_cfg = dict(type='ValLoop')
val_dataloader = dict(
    batch_size=2,
    dataset=dict(
        ann_file='splits/val.txt',
        data_prefix=dict(img_path='images/val', seg_map_path='masks/val'),
        data_root='data/Vaihingen',
        pipeline=[
            dict(type='LoadImageFromFile'),
            dict(type='LoadAnnotations'),
            dict(keep_ratio=False, scale=(
                512,
                512,
            ), type='Resize'),
            dict(
                meta_keys=(
                    'img_path',
                    'seg_map_path',
                    'ori_shape',
                    'img_shape',
                    'pad_shape',
                    'scale_factor',
                ),
                type='PackSegInputs'),
        ],
        reduce_zero_label=False,
        type='VaihingenDataset'),
    num_workers=2,
    persistent_workers=False,
    sampler=dict(shuffle=False, type='DefaultSampler'))
val_evaluator = dict(
    iou_metrics=[
        'mIoU',
        'mFscore',
    ], type='IoUMetric')
work_dir = 'work_dirs/ocrnet_vaihingen_gpu123'
