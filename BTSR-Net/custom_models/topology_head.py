# custom_models/topology_head.py
from typing import List
import torch
from torch import nn
import torch.nn.functional as F

from mmseg.registry import MODELS


def resize(feat, size, mode='bilinear', align_corners=False):
    """小工具：把特征 resize 到同一大小。"""
    return F.interpolate(feat, size=size, mode=mode, align_corners=align_corners)


class TransformerBlock(nn.Module):
    """轻量 Transformer Encoder Block（用在拓扑头里）."""

    def __init__(self,
                 dim: int,
                 num_heads: int = 4,
                 mlp_ratio: float = 4.0,
                 attn_dropout: float = 0.0,
                 proj_dropout: float = 0.0):
        super().__init__()
        assert dim % num_heads == 0, \
            f'dim={dim} 必须能被 num_heads={num_heads} 整除'

        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(
            embed_dim=dim,
            num_heads=num_heads,
            dropout=attn_dropout,
            batch_first=False  # 使用 [N,B,C] 形式，更兼容旧版本 torch
        )
        self.norm2 = nn.LayerNorm(dim)

        hidden_dim = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, dim),
        )
        self.dropout = nn.Dropout(proj_dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: [B, N, C]
        """
        # ---- 多头自注意力 ----
        residual = x
        x_norm = self.norm1(x)          # [B,N,C]
        x_attn_in = x_norm.permute(1, 0, 2)  # [N,B,C]
        attn_out, _ = self.attn(
            x_attn_in, x_attn_in, x_attn_in
        )                               # [N,B,C]
        attn_out = attn_out.permute(1, 0, 2)  # [B,N,C]
        x = residual + self.dropout(attn_out)

        # ---- FFN ----
        residual = x
        x_norm = self.norm2(x)
        ff = self.mlp(x_norm)
        x = residual + self.dropout(ff)
        return x


@MODELS.register_module()
class TopologyHead(nn.Module):
    """拓扑骨架 Transformer 头（创新点二：Conv + Transformer 混合）

    输入:  多尺度特征 feats (list[Tensor])
    输出:
      - topo_logits: [B, 1, H, W]   # 拓扑 / 核心区域概率 (logits)
      - topo_feat:   [B, C_g, H, W] # 拓扑特征，用于回融到主干特征

    这里的 H, W 以 in_index[0] 对应特征为基准。
    """

    def __init__(self,
                 in_channels: List[int],
                 in_index: List[int] = [0, 1, 2, 3],
                 input_transform: str = 'resize_concat',
                 channels: int = 256,
                 guide_channels: int = 128,
                 align_corners: bool = False,
                 # ⭐ Transformer 相关超参：
                 trans_reduction: int = 2,   # 先下采样多少倍再做 self-attn，控制开销
                 trans_layers: int = 1,      # Transformer block 层数
                 trans_heads: int = 4,       # 多头数
                 trans_mlp_ratio: float = 4.0,
                 trans_drop: float = 0.0):
        super().__init__()
        self.in_channels = in_channels
        self.in_index = in_index
        self.input_transform = input_transform
        self.channels = channels
        self.guide_channels = guide_channels
        self.align_corners = align_corners

        self.trans_reduction = max(1, int(trans_reduction))
        self.trans_layers = max(1, int(trans_layers))

        # 计算 concat 后通道数
        if input_transform == 'resize_concat':
            in_ch = sum([in_channels[i] for i in in_index])
        elif input_transform == 'multiple_select':
            in_ch = sum([in_channels[i] for i in in_index])
        else:
            assert len(in_index) == 1
            in_ch = in_channels[in_index[0]]

        # 统一到 channels 通道（卷积编码局部几何 / 边界）
        self.conv1 = nn.Sequential(
            nn.Conv2d(in_ch, channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
        )

        # ---- Transformer 结构建模（长程拓扑）----
        if self.trans_reduction > 1:
            self.downsample = nn.Conv2d(
                channels, channels, kernel_size=3, stride=2, padding=1, bias=False
            )
            self.ds_bn = nn.BatchNorm2d(channels)
        else:
            self.downsample = None

        blocks = []
        for _ in range(self.trans_layers):
            blocks.append(
                TransformerBlock(
                    dim=channels,
                    num_heads=trans_heads,
                    mlp_ratio=trans_mlp_ratio,
                    attn_dropout=trans_drop,
                    proj_dropout=trans_drop,
                )
            )
        self.trans_blocks = nn.ModuleList(blocks)

        # ---- 解码回 H×W，并与卷积特征融合 ----
        # 这里用简单的上采样 + 残差
        # topo_context 和原 x 相加，得到拓扑增强后的特征
        # 再送去 conv_guide / conv_skel
        # 用于回融主干的拓扑特征
        self.conv_guide = nn.Sequential(
            nn.Conv2d(channels, guide_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(guide_channels),
            nn.ReLU(inplace=True),
        )

        # 输出 skeleton / 核心区域 logit（单通道）
        self.conv_skel = nn.Conv2d(channels, 1, kernel_size=1)

    def _transform_inputs(self, feats: List[torch.Tensor]) -> torch.Tensor:
        """模仿 decode_head 的 multi-scale 处理: resize + concat."""
        if self.input_transform == 'resize_concat':
            # 目标分辨率: 以 in_index[0] 对应的特征为基准
            ref_feat = feats[self.in_index[0]]
            H, W = ref_feat.shape[2:]
            outs = []
            for i in self.in_index:
                x = feats[i]
                if x.shape[2:] != (H, W):
                    x = resize(
                        x, (H, W),
                        mode='bilinear',
                        align_corners=self.align_corners
                    )
                outs.append(x)
            x = torch.cat(outs, dim=1)
            return x
        else:
            outs = [feats[i] for i in self.in_index]
            return torch.cat(outs, dim=1)

    def _transformer_encode(self, x: torch.Tensor) -> torch.Tensor:
        """卷积特征 → （可选下采样）→ Transformer → 上采样回原大小.

        x: [B,C,H,W]
        return: [B,C,H,W] 拓扑上下文特征
        """
        B, C, H, W = x.shape

        if self.trans_reduction > 1:
            x_ds = self.downsample(x)          # [B,C,H/2,W/2]
            x_ds = self.ds_bn(x_ds)
            x_ds = F.relu(x_ds, inplace=True)
        else:
            x_ds = x

        B, C, Hs, Ws = x_ds.shape
        N = Hs * Ws

        # 展平为 token 序列: [B,N,C]
        tokens = x_ds.view(B, C, N).permute(0, 2, 1)  # [B,N,C]

        # 多层 Transformer Block
        for blk in self.trans_blocks:
            tokens = blk(tokens)  # [B,N,C]

        # 还原回 feature map 形式
        x_ctx = tokens.permute(0, 2, 1).view(B, C, Hs, Ws)  # [B,C,Hs,Ws]

        if self.trans_reduction > 1:
            x_ctx = F.interpolate(
                x_ctx,
                size=(H, W),
                mode='bilinear',
                align_corners=self.align_corners
            )

        return x_ctx

    def forward(self, feats: List[torch.Tensor]):
        """
        Args:
            feats: list of Tensors, 来自 HRNet 的多尺度特征

        Returns:
            topo_logits: [B,1,H,W]
            topo_feat:   [B,guide_channels,H,W]
        """
        # 1) 多尺度卷积整合（局部几何 / 边界）
        x = self._transform_inputs(feats)  # [B, sum(C_i), H, W]
        x = self.conv1(x)                  # [B, channels, H, W]

        # 2) Transformer 长程拓扑建模
        topo_ctx = self._transformer_encode(x)   # [B, channels, H, W]

        # 3) 残差式融合：原始卷积特征 + 拓扑上下文
        x_topo = x + topo_ctx

        # 4) 输出拓扑特征 和 skeleton logits
        topo_feat = self.conv_guide(x_topo)      # [B, guide_channels, H, W]
        topo_logits = self.conv_skel(x_topo)     # [B,1,H,W]

        return topo_logits, topo_feat
