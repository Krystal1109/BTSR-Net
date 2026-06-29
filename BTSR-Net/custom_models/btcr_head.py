# custom_models/btcr_head.py
from typing import Optional

import torch
from torch import nn
import torch.nn.functional as F

from mmseg.registry import MODELS


@MODELS.register_module()
class BTCRHead(nn.Module):
    """Boundary-Topology Collaborative Refinement Head (创新点三).

    作用：显式融合
      - 语义主分支 seg_logits
      - 边界分支 boundary_logits
      - 距离分支 dist_logits
      - 拓扑分支 topo_logits
    学习一个结构特征 F_struct，对 seg_logits 做一次“结构感知的细化”。

    输入:
        seg_logits:      [B, C, h, w]  主语义 logits（来自 decode_head）
        boundary_logits: [B, 1, Hb, Wb] 或 None
        dist_logits:     [B, K, Hd, Wd] 或 None（K=3 对应 far/mid/near）
        topo_logits:     [B, 1, Ht, Wt] 或 None
        gt_sem:          [B, H, W] 或 None（训练时用于 loss）

    输出:
        refine_logits:   [B, C, h, w]  结构协同细化后的语义 logits
        loss_dict:       dict（训练时包含 btcr.loss / btcr.acc，推理时为空）
    """

    def __init__(
        self,
        num_classes: int,
        in_channels: int,         # = num_classes，一般就是 decode_head.num_classes
        struct_in_channels: int,  # 结构输入通道数（如 1+3+1=5）
        struct_channels: int = 64,
        refine_channels: int = 64,
        loss_weight: float = 0.4,
        ignore_index: int = 255,
        align_corners: bool = False,
    ):
        super().__init__()
        self.num_classes = int(num_classes)
        self.in_channels = int(in_channels)
        self.struct_in_channels = int(struct_in_channels)
        self.struct_channels = int(struct_channels)
        self.refine_channels = int(refine_channels)
        self.loss_weight = float(loss_weight)
        self.ignore_index = int(ignore_index)
        self.align_corners = align_corners

        # 1) 结构提示编码器：
        #    [boundary_prob, dist_prob, topo_prob] -> F_struct
        self.struct_encoder = nn.Sequential(
            nn.Conv2d(struct_in_channels, struct_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(struct_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(struct_channels, struct_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(struct_channels),
            nn.ReLU(inplace=True),
        )

        # 2) 结构特征 -> 语义残差
        self.delta_conv = nn.Sequential(
            nn.Conv2d(struct_channels, refine_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(refine_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(refine_channels, in_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(in_channels),
        )

        # 3) 结构感知 gate：决定每个通道、每个像素“改动多少”
        self.gate_conv = nn.Sequential(
            nn.Conv2d(struct_channels, in_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(in_channels),
            nn.Sigmoid(),   # 0~1
        )

    # ------------------------------------------------------------------
    # 内部小工具: 计算 CE + acc
    # ------------------------------------------------------------------
    def _ce_and_acc(self, logits: torch.Tensor, target: torch.Tensor):
        """按 ignore_index 计算 CE 和像素精度."""
        B, C, h, w = logits.shape
        H, W = target.shape[-2:]

        logits_up = F.interpolate(
            logits,
            size=(H, W),
            mode='bilinear',
            align_corners=self.align_corners,
        )

        tgt = target.clone()
        invalid = (tgt < 0) | ((tgt >= self.num_classes) & (tgt != self.ignore_index))
        if invalid.any():
            tgt[invalid] = self.ignore_index

        ce = F.cross_entropy(
            logits_up,
            tgt,
            ignore_index=self.ignore_index,
        )

        with torch.no_grad():
            pred = logits_up.argmax(dim=1)
            valid_mask = (tgt != self.ignore_index)
            if valid_mask.any():
                acc = (pred[valid_mask] == tgt[valid_mask]).float().mean() * 100.0
            else:
                acc = torch.tensor(0.0, device=logits.device)

        return ce, acc

    # ------------------------------------------------------------------
    # 前向：训练 + 推理共用
    # ------------------------------------------------------------------
    def forward(
        self,
        seg_logits: torch.Tensor,
        boundary_logits: Optional[torch.Tensor] = None,
        dist_logits: Optional[torch.Tensor] = None,
        topo_logits: Optional[torch.Tensor] = None,
        gt_sem: Optional[torch.Tensor] = None,
    ):
        """
        Returns:
            refine_logits, loss_dict
            - 训练: loss_dict 包含 {'btcr.loss':..., 'btcr.acc':...}
            - 推理: loss_dict 为空 {}
        """
        B, C, h, w = seg_logits.shape
        struct_feats = []

        # 1) 统一结构提示图到 seg_logits 尺度，并转成概率
        if boundary_logits is not None:
            b_up = F.interpolate(
                boundary_logits,
                size=(h, w),
                mode='bilinear',
                align_corners=self.align_corners,
            )
            b_prob = torch.sigmoid(b_up)          # [B,1,h,w]
            struct_feats.append(b_prob)

        if dist_logits is not None:
            d_up = F.interpolate(
                dist_logits,
                size=(h, w),
                mode='bilinear',
                align_corners=self.align_corners,
            )
            d_prob = torch.softmax(d_up, dim=1)   # [B,K,h,w]
            struct_feats.append(d_prob)

        if topo_logits is not None:
            t_up = F.interpolate(
                topo_logits,
                size=(h, w),
                mode='bilinear',
                align_corners=self.align_corners,
            )
            t_prob = torch.sigmoid(t_up)          # [B,1,h,w]
            struct_feats.append(t_prob)

        if len(struct_feats) == 0:
            # 理论上不会发生（你的配置里三个都有），防御一下
            refine_logits = seg_logits
            loss_dict = {}
            if gt_sem is not None:
                loss, acc = self._ce_and_acc(refine_logits, gt_sem)
                loss_dict = {
                    'btcr.loss': loss * self.loss_weight,
                    'btcr.acc': acc,
                }
            return refine_logits, loss_dict

        struct_in = torch.cat(struct_feats, dim=1)  # [B, struct_in_channels, h, w]

        # 2) 编码结构提示 -> F_struct
        struct_feat = self.struct_encoder(struct_in)  # [B, struct_channels, h, w]

        # 3) 基于结构提示生成残差 & gate
        delta = self.delta_conv(struct_feat)          # [B,C,h,w]
        gate = self.gate_conv(struct_feat)            # [B,C,h,w], 0~1

        # 4) 结构协同细化：seg_logits + gate * delta
        refine_logits = seg_logits + gate * delta

        # 5) 训练时计算 BTCR loss
        loss_dict = {}
        if gt_sem is not None:
            ce, acc = self._ce_and_acc(refine_logits, gt_sem)
            loss_btcr = ce * self.loss_weight
            loss_dict = {
                'btcr.loss': loss_btcr,
                'btcr.acc': acc,
            }

        return refine_logits, loss_dict

