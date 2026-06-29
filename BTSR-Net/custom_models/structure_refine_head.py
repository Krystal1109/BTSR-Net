# custom_models/structure_refine_head.py
import torch
import torch.nn as nn
import torch.nn.functional as F

from mmseg.registry import MODELS


@MODELS.register_module()
class StructureRefineHead(nn.Module):
    """双流友好的结构细化 head（Innovation-3）

    输入：
        - seg_logits:      [B, C, H, W]  语义流的类别 logits（一般是 OCRHead 输出）
        - boundary_logits: [B, 1, H, W]  边界 logits
        - dist_logits:     [B, 3, H, W]  距离等级 logits（far/mid/near）
        - topo_logits:     [B, 1, H, W]  拓扑 skeleton logits

    输出：
        - refine_logits:   [B, C, H, W]  结构流预测的“候选语义 logits”

    说明：
        * 这里只负责把 seg + 结构提示 融合成一个 refined logits，
          不做 loss，loss 由 MyEncoderDecoder 在窄带上算 CE。
        * 训练时我们会用 seg_logits.detach() 等，保证结构流的梯度
          不回传到主干 -> 双流解耦。
    """

    def __init__(
        self,
        num_classes: int,
        seg_in_channels: int,     # 一般 = num_classes（seg_logits 通道数）
        struct_in_channels: int = 5,  # 1(boundary) + 3(dist) + 1(topo) = 5
        mid_channels: int = 64,
        align_corners: bool = False,
    ):
        super().__init__()
        self.num_classes = int(num_classes)
        self.seg_in_channels = int(seg_in_channels)
        self.struct_in_channels = int(struct_in_channels)
        self.mid_channels = int(mid_channels)
        self.align_corners = align_corners

        in_ch = self.seg_in_channels + self.struct_in_channels

        # 一个很轻量的小 CNN：Conv -> BN -> ReLU -> Conv 输出 C 通道 logits
        self.fuse_conv = nn.Sequential(
            nn.Conv2d(in_ch, mid_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(mid_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels, self.num_classes, kernel_size=3, padding=1, bias=True),
        )

    def forward(
        self,
        seg_logits: torch.Tensor,        # [B,C,h,w]
        boundary_logits: torch.Tensor,   # [B,1,h,w]
        dist_logits: torch.Tensor,       # [B,3,h,w]
        topo_logits: torch.Tensor,       # [B,1,h,w]
    ) -> torch.Tensor:
        B, C, h, w = seg_logits.shape

        # ---- 1) 结构提示 -> 概率图 ----
        bnd_prob = torch.sigmoid(boundary_logits)          # [B,1,h,w]
        dist_prob = F.softmax(dist_logits, dim=1)          # [B,3,h,w]
        topo_prob = torch.sigmoid(topo_logits)             # [B,1,h,w]

        struct_feat = torch.cat(
            [bnd_prob, dist_prob, topo_prob], dim=1
        )  # [B, 1+3+1=5, h, w]

        # ---- 2) 语义 logits 直接参与融合 ----
        x = torch.cat([seg_logits, struct_feat], dim=1)    # [B, C+5, h, w]

        refine_logits = self.fuse_conv(x)                  # [B, C, h, w]

        return refine_logits
