# ================================================================
# custom_models/boundary_head.py
# 包含两个 Head：
# 1) SimpleBoundaryHead      —— 旧版简单边界头 (二值BCE)
# 2) BoundaryDistanceHead    —— 新版边界+距离多任务头 (for 创新点1)
# ================================================================

from typing import List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from mmcv.cnn import ConvModule
from mmseg.registry import MODELS


# ------------------------------------------------------------
# 1. 旧版简单边界头（保留，有需要可以继续用）
# ------------------------------------------------------------
@MODELS.register_module()
class SimpleBoundaryHead(nn.Module):
    """最简单的边界头：输入特征 -> 1通道logits，用 BCE 监督。

    cfg 示例::

        boundary_head=dict(
            type='SimpleBoundaryHead',
            in_channels=6,       # 一般等于 num_classes
            loss_weight=1.0
        )
    """

    def __init__(self,
                 in_channels: int,
                 loss_weight: float = 1.0):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, 1, kernel_size=1)
        self.loss_weight = float(loss_weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B,C,H,W] -> logits: [B,1,H,W]
        return self.conv(x)

    def loss(self,
             logits: torch.Tensor,   # [B,1,H,W]
             target: torch.Tensor    # [B,1,H,W] 0/1
             ) -> torch.Tensor:
        """二值 BCE 损失，target 是 0/1 的边界图。"""
        bce = F.binary_cross_entropy_with_logits(
            logits, target, reduction='mean'
        )
        return bce * self.loss_weight


# ------------------------------------------------------------
# 2. 新的边界 + 距离 Head（多任务）
#    —— 只是“网络结构”：多尺度特征 -> 边界 + 距离 logits
#    —— 损失与 target 生成放在 MyEncoderDecoder 里统一处理
# ------------------------------------------------------------
@MODELS.register_module()
class BoundaryDistanceHead(nn.Module):
    """
    边界 + 距离 多任务 Head：

    输入：
      - 来自 backbone 的多尺度特征 feats (HRNet 的 4 个 stage)
    内部：
      - 对齐到同一分辨率 (resize_concat)
      - 若干卷积融合
    输出：
      - boundary_logits: [B,1,H,W]      (二值边界logits)
      - dist_logits:     [B,K,H,W]      (K类距离等级, 默认3: 远/中/近)

    cfg 示例::

        boundary_head=dict(
            type='BoundaryDistanceHead',
            in_channels=[48,96,192,384],
            in_index=[0,1,2,3],
            input_transform='resize_concat',
            channels=256,
            num_dist_classes=3,
            align_corners=False,
            norm_cfg=dict(type='SyncBN', requires_grad=True),
            act_cfg=dict(type='ReLU'),
            loss_boundary_weight=1.0,
            loss_distance_weight=0.4,
        )

    注意：这里不直接算 loss，只负责 forward。
         loss_boundary_weight / loss_distance_weight 只是记录在模块里，
         MyEncoderDecoder 里会通过 getattr 读出来。
    """

    def __init__(
        self,
        in_channels,               # e.g. [48, 96, 192, 384]
        in_index,                  # e.g. [0,1,2,3]
        input_transform: str = 'resize_concat',
        channels: int = 256,
        num_dist_classes: int = 3,
        align_corners: bool = False,
        norm_cfg: Optional[dict] = None,
        act_cfg: Optional[dict] = dict(type='ReLU'),
        loss_boundary_weight: float = 1.0,
        loss_distance_weight: float = 0.4,
    ):
        super().__init__()
        assert input_transform in (None, 'resize_concat')
        self.in_channels = in_channels
        self.in_index = in_index
        self.input_transform = input_transform
        self.align_corners = align_corners
        self.num_dist_classes = num_dist_classes

        # 这两个权重在 MyEncoderDecoder 中使用
        self.loss_boundary_weight = float(loss_boundary_weight)
        self.loss_distance_weight = float(loss_distance_weight)

        if isinstance(in_channels, (list, tuple)):
            assert len(in_channels) == len(in_index)
            fuse_channels = sum(in_channels)
        else:
            fuse_channels = in_channels

        # 多尺度融合 + 两层卷积
        self.fuse_conv = ConvModule(
            fuse_channels,
            channels,
            kernel_size=3,
            padding=1,
            norm_cfg=norm_cfg,
            act_cfg=act_cfg,
        )
        self.conv_out = ConvModule(
            channels,
            channels,
            kernel_size=3,
            padding=1,
            norm_cfg=norm_cfg,
            act_cfg=act_cfg,
        )

        # 边界预测：1通道
        self.boundary_pred = nn.Conv2d(channels, 1, kernel_size=1)
        # 距离预测：K通道
        self.dist_pred = nn.Conv2d(channels, num_dist_classes, kernel_size=1)

    # 把多尺度特征对齐后 concat
    def _transform_inputs(self, feats: List[torch.Tensor]) -> torch.Tensor:
        if isinstance(feats, (list, tuple)):
            feat_list = [feats[i] for i in self.in_index]
        else:
            feat_list = [feats]

        x0 = feat_list[0]
        target_size = x0.shape[2:]
        outs = [x0]
        for f in feat_list[1:]:
            if f.shape[2:] != target_size:
                f = F.interpolate(
                    f,
                    size=target_size,
                    mode='bilinear',
                    align_corners=self.align_corners,
                )
            outs.append(f)

        if len(outs) > 1:
            x = torch.cat(outs, dim=1)
        else:
            x = outs[0]
        return x

    def forward(self, feats: List[torch.Tensor]):
        """
        Args:
            feats: List[Tensor], 来自 backbone 的多尺度特征
        Returns:
            boundary_logits: [B,1,H,W]
            dist_logits:     [B,K,H,W]
        """
        x = self._transform_inputs(feats)
        x = self.fuse_conv(x)
        x = self.conv_out(x)
        boundary_logits = self.boundary_pred(x)
        dist_logits = self.dist_pred(x)
        return boundary_logits, dist_logits
