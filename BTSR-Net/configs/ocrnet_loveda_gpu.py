# --- 必须有：告诉 mmengine 去 mmseg 的注册表里找模型/数据集这些东西 ---
default_scope = 'mmseg'

# 基本超参
crop_size = (512, 512)
num_classes = 7

# BN 配置
norm_cfg = dict(type='SyncBN', requires_grad=True)

# =====================
# 1. 模型（HRNet + OCRHead 主头 + FCNHead 辅助头）
# 这是你现在能成功跑起来的结构，别改成那个 MyEncoderDecoder 了
# =====================
model = dict(
    type='MyEncoderDecoder',
    data_preprocessor=dict(
        type='SegDataPreProcessor',
        bgr_to_rgb=True,
        mean=[123.675, 116.28, 103.53],
        std=[58.395, 57.12, 57.375],
        pad_val=0,
        seg_pad_val=255,
        # 解决之前那个 size / size_divisor 冲突的
        size_divisor=32,
    ),
    backbone=dict(
        type='HRNet',
        in_channels=3,
        init_cfg=dict(
            type='Pretrained',
            checkpoint='open-mmlab://msra/hrnetv2_w48'
        ),
        extra=dict(
            stage1=dict(
                num_modules=1,
                num_branches=1,
                block='BOTTLENECK',
                num_blocks=(4,),
                num_channels=(64,)
            ),
            stage2=dict(
                num_modules=1,
                num_branches=2,
                block='BASIC',
                num_blocks=(4, 4),
                num_channels=(48, 96)
            ),
            stage3=dict(
                num_modules=4,
                num_branches=3,
                block='BASIC',
                num_blocks=(4, 4, 4),
                num_channels=(48, 96, 192)
            ),
            stage4=dict(
                num_modules=3,
                num_branches=4,
                block='BASIC',
                num_blocks=(4, 4, 4, 4),
                num_channels=(48, 96, 192, 384)
            ),
        )
    ),

    # 主头：OCRHead，用来算主损失
    decode_head=dict(
        type='OCRHead',
        in_channels=[48, 96, 192, 384],
        in_index=[0, 1, 2, 3],
        input_transform='resize_concat',
        channels=512,
        ocr_channels=256,
        dropout_ratio=0.0,
        num_classes=num_classes,
        norm_cfg=norm_cfg,
        align_corners=False,
        loss_decode=dict(
            type='CrossEntropyLoss',
            use_sigmoid=False,
            loss_weight=1.0
        ),
    ),

    # 辅助头：FCNHead，权重0.4，帮助主头训练
    auxiliary_head=dict(
        type='FCNHead',
        in_channels=[48, 96, 192, 384],
        in_index=[0, 1, 2, 3],
        input_transform='resize_concat',
        channels=48 + 96 + 192 + 384,  # 720
        num_convs=1,
        kernel_size=1,
        concat_input=False,
        dropout_ratio=0.0,
        num_classes=num_classes,
        norm_cfg=norm_cfg,
        align_corners=False,
        loss_decode=dict(
            type='CrossEntropyLoss',
            use_sigmoid=False,
            loss_weight=0.4
        ),
    ),

    train_cfg=dict(),
    test_cfg=dict(
        mode='slide',
        crop_size=crop_size,
        stride=(341, 341),
    ),
)

# =====================
# 2. 数据预处理 pipeline
# =====================

train_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(
        type='LoadAnnotations',
        reduce_zero_label=False,
        label_map={7: 6},
    ),
    dict(type='Resize', scale=(1024, 1024), keep_ratio=True),
    dict(
        type='RandomCrop',
        crop_size=crop_size,
        cat_max_ratio=0.75
    ),
    dict(type='RandomFlip', prob=0.5, direction='horizontal'),
    dict(type='RandomFlip', prob=0.5, direction='vertical'),
    dict(type='PhotoMetricDistortion'),
    dict(type='PackSegInputs'),
]

test_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(
        type='LoadAnnotations',
        reduce_zero_label=False,
        label_map={7: 6},   # ★ 验证/测试同样做映射
    ),
    dict(type='Resize', scale=(1024, 1024), keep_ratio=True),
    dict(
        type='PackSegInputs',
        meta_keys=(
            'img_path', 'seg_map_path', 'ori_shape', 'img_shape',
            'pad_shape', 'scale_factor'
        )
    ),
]

# =====================
# 3. DataLoader
#   注意：这里是新版 BaseSegDataset 的风格：
#   data_prefix 里分别给图像目录、标签目录
#   ann_file 指向 列表txt（相对 data_root 的相对路径）
#   txt 里每一行就是文件名，比如 "1086.png"
# =====================

train_dataloader = dict(
    batch_size=4,        # <<< 你想改batch size就改这里
    num_workers=4,
    persistent_workers=True,
    sampler=dict(type='InfiniteSampler', shuffle=True),
    dataset=dict(
        type='LoveDALocalDataset',
        data_root='data/LoveDA',
        data_prefix=dict(
            img_path='train/images',
            seg_map_path='train/masks'
        ),
        ann_file='train/splits/train.txt',
        pipeline=train_pipeline,
    ),
)

val_dataloader = dict(
    batch_size=4,
    num_workers=1,
    persistent_workers=False,
    sampler=dict(type='DefaultSampler', shuffle=False),
    dataset=dict(
        type='LoveDALocalDataset',
        data_root='data/LoveDA',
        data_prefix=dict(
            img_path='val/images',
            seg_map_path='val/masks',
        ),
        ann_file='val/splits/val.txt',
        pipeline=[
            dict(type='LoadImageFromFile'),
            dict(type='LoadAnnotations'),  # ★ 加上这个！让 evaluator 有 GT
            dict(type='Resize', scale=(1024, 1024), keep_ratio=True),
            dict(
                type='PackSegInputs',
                meta_keys=(
                    'img_path', 'seg_map_path', 'ori_shape',
                    'img_shape', 'pad_shape', 'scale_factor'
                ),
            ),
        ],
    ),
)

test_dataloader = dict(
    batch_size=1,
    num_workers=1,
    persistent_workers=False,
    sampler=dict(type='DefaultSampler', shuffle=False),
    dataset=dict(
        type='LoveDALocalDataset',
        data_root='data/LoveDA',
        data_prefix=dict(
            img_path='val/images',
            seg_map_path='val/masks',
        ),
        ann_file='val/splits/val.txt',
        pipeline=[
            dict(type='LoadImageFromFile'),
            dict(type='LoadAnnotations'),  # 也加
            dict(type='Resize', scale=(1024, 1024), keep_ratio=True),
            dict(
                type='PackSegInputs',
                meta_keys=(
                    'img_path', 'seg_map_path', 'ori_shape',
                    'img_shape', 'pad_shape', 'scale_factor'
                ),
            ),
        ],
    ),
)


# =====================
# 4. 评价指标（验证 / 测试）
# =====================

val_evaluator = dict(
    type='IoUMetric',
    iou_metrics=['mIoU'],
)

test_evaluator = dict(
    type='IoUMetric',
    iou_metrics=['mIoU'],
)

# =====================
# 5. 优化器、学习率策略
# =====================

optim_wrapper = dict(
    type='OptimWrapper',
    optimizer=dict(
        type='SGD',
        lr=0.01,            # <<< 学习率在这里改
        momentum=0.9,
        weight_decay=0.0005,
    ),
)

param_scheduler = [
    dict(
        type='PolyLR',
        eta_min=1e-4,
        power=0.9,
        begin=0,
        end=40000,
        by_epoch=False,
    )
]

# =====================
# 6. 训练 / 验证循环
# =====================

train_cfg = dict(
    type='IterBasedTrainLoop',
    max_iters=80000,      # <<< 总共训练多少 iter 就改这里
    val_interval=2000,    # <<< 多少 iter 做一次验证+算mIoU就改这里
)

val_cfg = dict(type='ValLoop')
test_cfg = dict(type='TestLoop')

# =====================
# 7. Hook
# 默认的 LoggerHook 我们把 interval 设很大（4000），
# 日常的好看进度交给我们自己写的 PrettyTrainInfoHook。
# =====================

default_hooks = dict(
    timer=dict(type='IterTimerHook'),
    logger=dict(
        type='LoggerHook',
        interval=4000  # 默认日志: 每4000 iter一打（基本等于每次验证）
    ),
    param_scheduler=dict(type='ParamSchedulerHook'),
    checkpoint=dict(
        type='CheckpointHook',
        by_epoch=False,
        interval=4000,
        save_best='mIoU',
    ),
)

# 我们自定义的漂亮日志hook，下面会写代码。
custom_hooks = [
    dict(
        type='PrettyTrainInfoHook',
        interval=50,   # <<< 每50 iter 打一条 [进度/总步数 百分比 loss lr eta]
    )
]

# =====================
# 8. 其他
# =====================

# 单卡也可以留着这个，不影响
dist_cfg = dict(backend='nccl')

# 权重/日志输出目录
work_dir = 'work_dirs/ocrnet_loveda_gpu'
