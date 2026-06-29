# custom_models/bevanet_allinone.py
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from mmengine.registry import MODELS
from mmengine.structures import PixelData
from mmseg.models.segmentors.base import BaseSegmentor


# -------------------------
# Utils: build norm
# -------------------------
def build_norm(norm_cfg, num_features: int):
    # 你前面 SeaFormer 里用过类似的 build_norm，这里保持一致写法
    t = (norm_cfg or {}).get("type", "BN")
    if t in ["BN", "BN2d", "SyncBN"]:
        return nn.BatchNorm2d(num_features)
    if t in ["LN", "LayerNorm"]:
        return nn.GroupNorm(1, num_features)
    return nn.BatchNorm2d(num_features)


# -------------------------
# BEVANet blocks (from model_utils.py)
# -------------------------
bn_mom = 0.1
algc = False


class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, inplanes, planes, stride=1, downsample=None, no_relu=False):
        super().__init__()
        self.conv1 = nn.Conv2d(inplanes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes, momentum=bn_mom)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes, momentum=bn_mom)
        self.downsample = downsample
        self.stride = stride
        self.no_relu = no_relu

    def forward(self, x):
        residual = x

        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))

        if self.downsample is not None:
            residual = self.downsample(x)

        out = out + residual
        if self.no_relu:
            return out
        return self.relu(out)


class Bottleneck(nn.Module):
    expansion = 2

    def __init__(self, inplanes, planes, stride=1, downsample=None, no_relu=True):
        super().__init__()
        self.conv1 = nn.Conv2d(inplanes, planes, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes, momentum=bn_mom)

        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes, momentum=bn_mom)

        self.conv3 = nn.Conv2d(planes, planes * self.expansion, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm2d(planes * self.expansion, momentum=bn_mom)

        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample
        self.stride = stride
        self.no_relu = no_relu

    def forward(self, x):
        residual = x

        out = self.relu(self.bn1(self.conv1(x)))
        out = self.relu(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))

        if self.downsample is not None:
            residual = self.downsample(x)

        out = out + residual
        if self.no_relu:
            return out
        return self.relu(out)


class segmenthead(nn.Module):
    def __init__(self, inplanes, interplanes, outplanes, scale_factor=None):
        super().__init__()
        self.bn1 = nn.BatchNorm2d(inplanes, momentum=bn_mom)
        self.conv1 = nn.Conv2d(inplanes, interplanes, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(interplanes, momentum=bn_mom)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(interplanes, outplanes, kernel_size=1, padding=0, bias=True)
        self.scale_factor = scale_factor

    def forward(self, x):
        x = self.conv1(self.relu(self.bn1(x)))
        out = self.conv2(self.relu(self.bn2(x)))

        if self.scale_factor is not None:
            height = x.shape[-2] * self.scale_factor
            width = x.shape[-1] * self.scale_factor
            out = F.interpolate(out, size=[height, width], mode="bilinear", align_corners=algc)

        return out


# -------------------------
# conv.py (只保留 BEVANet 默认用到的 DWConv / PWConv)
# -------------------------
class DWConv(nn.Module):
    def __init__(self, dim=768, kernel_size=3, stride=1, padding=1, dilation=1, bias=True):
        super().__init__()
        self.dwconv = nn.Conv2d(dim, dim, kernel_size, stride, padding, dilation, bias=bias, groups=dim)

    def forward(self, x):
        return self.dwconv(x)


class PWConv(nn.Module):
    def __init__(self, in_channels=768, out_channels=None, bias=True):
        super().__init__()
        out_channels = out_channels or in_channels
        self.pwconv = nn.Conv2d(in_channels, out_channels, 1, bias=bias)

    def forward(self, x):
        return self.pwconv(x)


# -------------------------
# FS.py: CKS + PagFM (BEVANet 用到)
# -------------------------
class CKS(nn.Module):
    def __init__(self, dim, dwconv=DWConv, pwconv=PWConv):
        super().__init__()
        hidden_channel = max(dim // 16, 32)
        self.avg_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc_reduce = nn.Sequential(
            pwconv(dim, hidden_channel),
            dwconv(hidden_channel),
            nn.BatchNorm2d(hidden_channel),
            nn.ReLU(inplace=True),
        )
        self.fc_expand_small = nn.Sequential(
            pwconv(hidden_channel, dim),
            dwconv(dim),
            nn.BatchNorm2d(dim),
            nn.ReLU(inplace=True),
        )
        self.fc_expand_big_h = nn.Sequential(
            pwconv(hidden_channel, dim),
            dwconv(dim),
            nn.BatchNorm2d(dim),
            nn.ReLU(inplace=True),
        )
        self.fc_expand_big_v = nn.Sequential(
            pwconv(hidden_channel, dim),
            dwconv(dim),
            nn.BatchNorm2d(dim),
            nn.ReLU(inplace=True),
        )
        self.conv_squeeze = nn.Conv2d(2, 3, 7, padding=3)

    def norm_weight_channel(self, sig_small, sig_big_h, sig_big_v):
        sig_small = torch.sigmoid(sig_small)
        sig_big_h = torch.sigmoid(sig_big_h)
        sig_big_v = torch.sigmoid(sig_big_v)
        return sig_small, sig_big_h, sig_big_v

    def norm_weight_spatial(self, sig):
        sig = torch.sigmoid(sig)
        sig_small, sig_big_h, sig_big_v = torch.chunk(sig, chunks=3, dim=1)
        return sig_small, sig_big_h, sig_big_v

    def forward(self, attn_small, attn_big_h, attn_big_v):
        attn = attn_small + attn_big_h + attn_big_v

        feats_S = self.avg_pool(attn)
        feats_Z = self.fc_reduce(feats_S)

        sig_small_channel = self.fc_expand_small(feats_Z)
        sig_big_h_channel = self.fc_expand_big_h(feats_Z)
        sig_big_v_channel = self.fc_expand_big_v(feats_Z)
        sig_small_channel, sig_big_h_channel, sig_big_v_channel = self.norm_weight_channel(
            sig_small_channel, sig_big_h_channel, sig_big_v_channel
        )

        avg_attn = torch.mean(attn, dim=1, keepdim=True)
        max_attn, _ = torch.max(attn, dim=1, keepdim=True)
        agg = torch.cat([avg_attn, max_attn], dim=1)

        sig = self.conv_squeeze(agg)
        sig_small, sig_big_h, sig_big_v = self.norm_weight_spatial(sig)

        attn = (
            attn_small * sig_small_channel * sig_small
            + attn_big_h * sig_big_h_channel * sig_big_h
            + attn_big_v * sig_big_v_channel * sig_big_v
        )
        return attn


class PagFM(nn.Module):
    def __init__(self, in_channels, mid_channels, after_relu=False, with_channel=False, BatchNorm=nn.BatchNorm2d):
        super().__init__()
        self.with_channel = with_channel
        self.after_relu = after_relu
        self.f_x = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, kernel_size=1, bias=False),
            BatchNorm(mid_channels),
        )
        self.f_y = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, kernel_size=1, bias=False),
            BatchNorm(mid_channels),
        )
        if with_channel:
            self.up = nn.Sequential(
                nn.Conv2d(mid_channels, in_channels, kernel_size=1, bias=False),
                BatchNorm(in_channels),
            )
        if after_relu:
            self.relu = nn.ReLU(inplace=True)

    def forward(self, x, y):
        input_size = x.size()
        if self.after_relu:
            y = self.relu(y)
            x = self.relu(x)

        y_q = self.f_y(y)
        y_q = F.interpolate(y_q, size=[input_size[2], input_size[3]], mode="bilinear", align_corners=False)
        x_k = self.f_x(x)

        if self.with_channel:
            sim_map = torch.sigmoid(self.up(x_k * y_q))
        else:
            sim_map = torch.sigmoid(torch.sum(x_k * y_q, dim=1).unsqueeze(1))

        y = F.interpolate(y, size=[input_size[2], input_size[3]], mode="bilinear", align_corners=False)
        x = (1 - sim_map) * x + sim_map * y
        return x


# -------------------------
# LSKA.py: SDLSKA (BEVANet 默认用这个)
# -------------------------
class SDLSKA(nn.Module):
    def __init__(self, dim, kernel_size, dwconv=DWConv, pwconv=PWConv):
        super().__init__()
        if kernel_size in [7, 11]:
            self.DW_conv = dwconv(dim, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1))
        else:
            self.DW_conv = dwconv(dim, kernel_size=(5, 5), stride=(1, 1), padding=(2, 2))

        if kernel_size == 7:
            self.DW_D_conv_h = dwconv(dim, kernel_size=(1, 3), stride=(1, 1), padding=(0, 2), dilation=2)
            self.DW_D_conv_v = dwconv(dim, kernel_size=(3, 1), stride=(1, 1), padding=(2, 0), dilation=2)
        elif kernel_size == 11:
            self.DW_D_conv_h = dwconv(dim, kernel_size=(1, 5), stride=(1, 1), padding=(0, 4), dilation=2)
            self.DW_D_conv_v = dwconv(dim, kernel_size=(5, 1), stride=(1, 1), padding=(4, 0), dilation=2)
        elif kernel_size == 23:
            self.DW_D_conv_h = dwconv(dim, kernel_size=(1, 7), stride=(1, 1), padding=(0, 9), dilation=3)
            self.DW_D_conv_v = dwconv(dim, kernel_size=(7, 1), stride=(1, 1), padding=(9, 0), dilation=3)
        elif kernel_size == 35:
            self.DW_D_conv_h = dwconv(dim, kernel_size=(1, 11), stride=(1, 1), padding=(0, 15), dilation=3)
            self.DW_D_conv_v = dwconv(dim, kernel_size=(11, 1), stride=(1, 1), padding=(15, 0), dilation=3)
        else:
            # 兜底
            self.DW_D_conv_h = dwconv(dim, kernel_size=(1, 7), stride=(1, 1), padding=(0, 9), dilation=3)
            self.DW_D_conv_v = dwconv(dim, kernel_size=(7, 1), stride=(1, 1), padding=(9, 0), dilation=3)

        self.pwconv = pwconv(dim)
        self.FS_kernel = CKS(dim, dwconv=DWConv, pwconv=PWConv)

    def forward(self, x):
        u = x
        attn_small = self.DW_conv(x)
        attn_big_h = self.DW_D_conv_h(attn_small)
        attn_big_v = self.DW_D_conv_v(attn_small)
        attn = self.FS_kernel(attn_small, attn_big_h, attn_big_v)
        attn = self.pwconv(attn)
        return u * attn


# -------------------------
# EVAN.py (依赖 SDLSKA/DWConv/PWConv)
# -------------------------
class MLP(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None,
                 dwconv=DWConv, pwconv=PWConv, act_layer=nn.GELU, drop=0.0):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = pwconv(in_features, hidden_features)
        self.dwconv = dwconv(hidden_features)
        self.act = act_layer()
        self.fc2 = pwconv(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.drop(self.act(self.dwconv(self.fc1(x))))
        x = self.drop(self.fc2(x))
        return x


class SpatialAttention(nn.Module):
    def __init__(self, lka, d_model, kernel_size, dwconv=DWConv, pwconv=PWConv):
        super().__init__()
        self.proj_1 = pwconv(d_model, d_model)
        self.activation = nn.GELU()
        self.spatial_gating_unit = lka(d_model, kernel_size, dwconv=dwconv, pwconv=pwconv)
        self.proj_2 = pwconv(d_model, d_model)

    def forward(self, x):
        shortcut = x
        x = self.activation(self.proj_1(x))
        x = self.spatial_gating_unit(x)
        x = self.proj_2(x)
        return x + shortcut


class DropPath(nn.Module):
    def __init__(self, drop_prob=None):
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, x):
        dp = self.drop_prob or 0.0
        if dp == 0.0 or (not self.training):
            return x
        keep_prob = 1 - dp
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        random_tensor = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
        random_tensor.floor_()
        return x.div(keep_prob) * random_tensor


class EVAN(nn.Module):
    def __init__(self, lka=SDLSKA, dwconv=DWConv, pwconv=PWConv,
                 dim=512, kernel_size=35, mlp_expand=4.0, drop=0.0, drop_path=0.0, act_layer=nn.GELU):
        super().__init__()
        self.norm1 = nn.BatchNorm2d(dim)
        self.attn = SpatialAttention(lka, dim, kernel_size, dwconv=dwconv, pwconv=pwconv)
        self.drop_path = DropPath(drop_path) if drop_path and drop_path > 0 else nn.Identity()
        self.norm2 = nn.BatchNorm2d(dim)
        mlp_hidden_dim = int(dim * mlp_expand)
        self.mlp = MLP(in_features=dim, hidden_features=mlp_hidden_dim, act_layer=act_layer, drop=drop)
        layer_scale_init_value = 1e-2
        self.layer_scale_1 = nn.Parameter(layer_scale_init_value * torch.ones((dim)), requires_grad=True)
        self.layer_scale_2 = nn.Parameter(layer_scale_init_value * torch.ones((dim)), requires_grad=True)

    def forward(self, x):
        x = x + self.drop_path(self.layer_scale_1.unsqueeze(-1).unsqueeze(-1) * self.attn(self.norm1(x)))
        x = x + self.drop_path(self.layer_scale_2.unsqueeze(-1).unsqueeze(-1) * self.mlp(self.norm2(x)))
        return x


# -------------------------
# FB.py: BGAF (BEVANet 用到)
# -------------------------
class BGAF(nn.Module):
    def __init__(self, in_channels, out_channels, BatchNorm=nn.BatchNorm2d):
        super().__init__()
        self.conv_p = nn.Sequential(
            BatchNorm(in_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
        )
        self.conv_i = nn.Sequential(
            BatchNorm(in_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
        )
        self.out = nn.Sequential(
            BatchNorm(in_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
        )

    def forward(self, p, i, d):
        p = self.conv_p(p)
        i = self.conv_i(i)
        edge_att = torch.sigmoid(d)
        sum_feature = p + i
        feature = edge_att * p + (1 - edge_att) * i + sum_feature
        return self.out(feature)


# -------------------------
# PPM.py: DLKPPM (BEVANet 默认用)
# -------------------------
class DLKPPM(nn.Module):
    def __init__(self, inplanes, branch_planes, outplanes, BatchNorm=nn.BatchNorm2d):
        super().__init__()
        self.scale1 = nn.Sequential(
            nn.AvgPool2d(kernel_size=5, stride=2, padding=2),
            BatchNorm(inplanes, momentum=bn_mom),
            nn.ReLU(inplace=True),
            PWConv(inplanes, branch_planes, bias=False),
        )
        self.scale2 = nn.Sequential(
            nn.AvgPool2d(kernel_size=9, stride=4, padding=4),
            BatchNorm(inplanes, momentum=bn_mom),
            nn.ReLU(inplace=True),
            PWConv(inplanes, branch_planes, bias=False),
        )
        self.scale4 = nn.Sequential(
            nn.AdaptiveAvgPool2d((2, 2)),
            BatchNorm(inplanes, momentum=bn_mom),
            nn.ReLU(inplace=True),
            PWConv(inplanes, branch_planes, bias=False),
        )
        self.scale5 = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            BatchNorm(inplanes, momentum=bn_mom),
            nn.ReLU(inplace=True),
            PWConv(inplanes, branch_planes, bias=False),
        )
        self.scale0 = nn.Sequential(
            BatchNorm(inplanes, momentum=bn_mom),
            nn.ReLU(inplace=True),
            PWConv(inplanes, branch_planes, bias=False),
        )

        self.bn = nn.BatchNorm2d(branch_planes, momentum=bn_mom)
        self.lska = SpatialAttention(SDLSKA, branch_planes, 35, dwconv=DWConv, pwconv=PWConv)
        self.layer_scale_lska = nn.Parameter(1e-2 * torch.ones((branch_planes)), requires_grad=True)

        self.process1 = nn.Sequential(
            BatchNorm(branch_planes, momentum=bn_mom),
            nn.ReLU(inplace=True),
            nn.Conv2d(branch_planes, branch_planes, kernel_size=3, dilation=2, padding=2, bias=False),
        )
        self.process2 = nn.Sequential(
            BatchNorm(branch_planes, momentum=bn_mom),
            nn.ReLU(inplace=True),
            nn.Conv2d(branch_planes, branch_planes, kernel_size=3, dilation=2, padding=2, bias=False),
        )
        self.process_lska = nn.Sequential(
            BatchNorm(branch_planes, momentum=bn_mom),
            nn.ReLU(inplace=True),
            nn.Conv2d(branch_planes, branch_planes, kernel_size=3, padding=1, bias=False),
        )
        self.process4 = nn.Sequential(
            BatchNorm(branch_planes, momentum=bn_mom),
            nn.ReLU(inplace=True),
            nn.Conv2d(branch_planes, branch_planes, kernel_size=3, padding=1, bias=False),
        )
        self.process5 = nn.Sequential(
            BatchNorm(branch_planes, momentum=bn_mom),
            nn.ReLU(inplace=True),
            nn.Conv2d(branch_planes, branch_planes, kernel_size=3, padding=1, bias=False),
        )

        self.compression = nn.Sequential(
            BatchNorm(branch_planes * 6, momentum=bn_mom),
            nn.ReLU(inplace=True),
            PWConv(branch_planes * 6, outplanes, bias=False),
        )
        self.shortcut = nn.Sequential(
            BatchNorm(inplanes, momentum=bn_mom),
            nn.ReLU(inplace=True),
            PWConv(inplanes, outplanes, bias=False),
        )

    def forward(self, x):
        width = x.shape[-1]
        height = x.shape[-2]
        x_list = []

        scale0 = self.scale0(x)
        scale_lska = scale0 + self.layer_scale_lska.unsqueeze(-1).unsqueeze(-1) * self.lska(self.bn(scale0))

        x_list.append(scale0)
        x_list.append(self.process1(F.interpolate(self.scale1(x), size=[height, width], mode="bilinear", align_corners=algc) + x_list[0]))
        x_list.append(self.process2(F.interpolate(self.scale2(x), size=[height, width], mode="bilinear", align_corners=algc) + x_list[1]))
        x_list.append(self.process_lska(scale_lska + x_list[2]))
        x_list.append(self.process4(F.interpolate(self.scale4(x), size=[height, width], mode="bilinear", align_corners=algc) + x_list[3]))
        x_list.append(self.process5(F.interpolate(self.scale5(x), size=[height, width], mode="bilinear", align_corners=algc) + x_list[4]))

        out = self.compression(torch.cat(x_list, 1)) + self.shortcut(x)
        return out


# -------------------------
# Losses: remove configs.config dependency
# -------------------------
class SimpleCrossEntropyLoss(nn.Module):
    def __init__(self, ignore_index=255, weight=None):
        super().__init__()
        self.ignore_index = int(ignore_index)
        self.criterion = nn.CrossEntropyLoss(weight=weight, ignore_index=self.ignore_index)

    def forward(self, logits, target):
        return self.criterion(logits, target)


class SimpleOhemCrossEntropyLoss(nn.Module):
    def __init__(self, ignore_index=255, thres=0.7, min_kept=100000, weight=None):
        super().__init__()
        self.ignore_index = int(ignore_index)
        self.thresh = float(thres)
        self.min_kept = int(max(1, min_kept))
        self.criterion = nn.CrossEntropyLoss(weight=weight, ignore_index=self.ignore_index, reduction="none")

    def forward(self, score, target):
        # score: [B,C,H,W], target: [B,H,W]
        pixel_losses = self.criterion(score, target).contiguous().view(-1)
        if torch.all(target == self.ignore_index):
            return pixel_losses.mean()

        pred = F.softmax(score, dim=1)
        mask = target.contiguous().view(-1) != self.ignore_index

        tmp_target = target.clone()
        tmp_target[tmp_target == self.ignore_index] = 0
        pred = pred.gather(1, tmp_target.unsqueeze(1))
        pred, ind = pred.contiguous().view(-1)[mask].contiguous().sort()
        min_value = pred[min(self.min_kept, pred.numel() - 1)]
        threshold = max(min_value, self.thresh)

        pixel_losses = pixel_losses[mask][ind]
        pixel_losses = pixel_losses[pred < threshold]
        return pixel_losses.mean()


def weighted_bce(boundary_pred, target):
    log_p = boundary_pred.permute(0, 2, 3, 1).contiguous().view(1, -1)
    target_t = target.view(1, -1)
    pos_index = (target_t >= 0.5)
    neg_index = (target_t < 0.5)

    weight = torch.zeros_like(log_p)
    pos_num = pos_index.sum()
    neg_num = neg_index.sum()
    sum_num = pos_num + neg_num
    weight[pos_index] = neg_num * 1.0 / sum_num
    weight[neg_index] = pos_num * 1.0 / sum_num

    return F.binary_cross_entropy_with_logits(log_p, target_t, weight, reduction="mean")


def annotator_robust_loss(boundary_pred, target, lmbda=1.2, thres=0.4):
    log_p = boundary_pred.permute(0, 2, 3, 1).contiguous().view(1, -1)
    target_t = target.view(1, -1)

    pos_index = (target_t >= thres)
    neg_index = (target_t == 0.0)

    weight = torch.zeros_like(log_p)
    pos_num = pos_index.sum()
    neg_num = neg_index.sum()
    sum_num = pos_num + neg_num
    weight[pos_index] = neg_num * 1.0 / sum_num
    weight[neg_index] = pos_num * lmbda / sum_num

    return F.binary_cross_entropy_with_logits(log_p, target_t, weight, reduction="mean")


class BoundaryLoss(nn.Module):
    def __init__(self, coeff_bce=20.0, loss_type="weight_bce"):
        super().__init__()
        self.coeff_bce = float(coeff_bce)
        self.loss_type = str(loss_type)

    def forward(self, boundary_pred, boundary_gt):
        loss_func = annotator_robust_loss if self.loss_type == "annotator_robust" else weighted_bce
        return self.coeff_bce * loss_func(boundary_pred, boundary_gt)


def seg_to_boundary(gt: torch.Tensor, ignore_index: int):
    """
    gt: [B,H,W] long
    return: [B,H,W] float in {0,1}
    一个简单稳定的边界近似：与上下左右不同即为边界
    ignore_index 区域不参与，输出边界=0
    """
    B, H, W = gt.shape
    ig = (gt == ignore_index)

    # pad with itself to keep shape
    up = torch.zeros_like(gt); up[:, 1:, :] = gt[:, :-1, :]
    down = torch.zeros_like(gt); down[:, :-1, :] = gt[:, 1:, :]
    left = torch.zeros_like(gt); left[:, :, 1:] = gt[:, :, :-1]
    right = torch.zeros_like(gt); right[:, :, :-1] = gt[:, :, 1:]

    boundary = (gt != up) | (gt != down) | (gt != left) | (gt != right)
    boundary = boundary & (~ig) & (~(up == ignore_index)) & (~(down == ignore_index)) & (~(left == ignore_index)) & (~(right == ignore_index))
    return boundary.float()


# -------------------------
# BEVANet backbone + seg model (from BEVANet.py, 仅保留 segmentation 路径)
# -------------------------
class BEVANet_backbone(nn.Module):
    def __init__(
        self,
        lka=SDLSKA,
        dwconv=DWConv,
        pwconv=PWConv,
        semantic_kernel_size=(35, 35, 35),
        detail_kernel_size=(23, 23),
        mlp_expand=(4, 4, 4),
        n_blocks=(2, 2, 4, 4, 2),
        planes=64,
    ):
        super().__init__()
        self.semantic_kernel_size = list(semantic_kernel_size)
        self.detail_kernel_size = list(detail_kernel_size)

        self.conv1 = nn.Sequential(
            nn.Conv2d(3, planes, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(planes, momentum=bn_mom),
            nn.ReLU(inplace=True),
            nn.Conv2d(planes, planes, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(planes, momentum=bn_mom),
            nn.ReLU(inplace=True),
        )

        self.relu = nn.ReLU(inplace=True)
        self.layer1 = self._make_layer(BasicBlock, planes, planes, n_blocks[0])
        self.layer2 = self._make_layer(BasicBlock, planes, planes * 2, n_blocks[1], stride=2)

        # Semantic stage3
        if self.semantic_kernel_size[0] == 0 and n_blocks[2] > 1:
            self.layer3_semantic = self._make_layer(BasicBlock, planes * 2, planes * 4, n_blocks[2], stride=2)
        else:
            self.layer3_down_semantic = self._make_layer(BasicBlock, planes * 2, planes * 4, 1, stride=2)
            self.layer3_semantic = EVAN(lka=lka, dwconv=dwconv, pwconv=pwconv, dim=planes * 4,
                                        kernel_size=self.semantic_kernel_size[0], mlp_expand=mlp_expand[0])
            self.norm3_semantic = nn.LayerNorm(planes * 4)

        # Semantic stage4
        if self.semantic_kernel_size[1] == 0 and n_blocks[3] > 1:
            self.layer4_semantic = self._make_layer(BasicBlock, planes * 4, planes * 8, n_blocks[3], stride=2)
        else:
            self.layer4_down_semantic = self._make_layer(BasicBlock, planes * 4, planes * 8, 1, stride=2)
            self.layer4_semantic_1 = EVAN(lka=lka, dwconv=dwconv, pwconv=pwconv, dim=planes * 8,
                                          kernel_size=self.semantic_kernel_size[1], mlp_expand=mlp_expand[1])
            self.norm4_semantic_1 = nn.LayerNorm(planes * 8)
            self.layer4_semantic_2 = EVAN(lka=lka, dwconv=dwconv, pwconv=pwconv, dim=planes * 8,
                                          kernel_size=self.semantic_kernel_size[1], mlp_expand=mlp_expand[1])
            self.norm4_semantic_2 = nn.LayerNorm(planes * 8)

        # Detail stage3
        if self.detail_kernel_size[0] == 0:
            self.layer3_detail = self._make_layer(BasicBlock, planes * 2, planes * 2, n_blocks[0])
        else:
            self.layer3_detail_conv = self._make_layer(BasicBlock, planes * 2, planes * 2, 1)
            self.layer3_detail = EVAN(lka=lka, dwconv=dwconv, pwconv=pwconv, dim=planes * 2,
                                      kernel_size=self.detail_kernel_size[0], mlp_expand=mlp_expand[0])
            self.norm3_detail = nn.LayerNorm(planes * 2)

        self.compression3 = nn.Sequential(
            nn.Conv2d(planes * 4, planes * 2, kernel_size=1, bias=False),
            nn.BatchNorm2d(planes * 2, momentum=bn_mom),
        )
        self.fuse_sd_3 = PagFM(planes * 2, planes)

        # Detail stage4
        if self.detail_kernel_size[1] == 0:
            self.layer4_detail = self._make_layer(BasicBlock, planes * 2, planes * 2, n_blocks[1])
        else:
            self.layer4_detail_conv = self._make_layer(BasicBlock, planes * 2, planes * 2, 1)
            self.layer4_detail = EVAN(lka=lka, dwconv=dwconv, pwconv=pwconv, dim=planes * 2,
                                      kernel_size=self.detail_kernel_size[1], mlp_expand=mlp_expand[1])
            self.norm4_detail = nn.LayerNorm(planes * 2)

        self.compression4 = nn.Sequential(
            nn.Conv2d(planes * 8, planes * 2, kernel_size=1, bias=False),
            nn.BatchNorm2d(planes * 2, momentum=bn_mom),
        )
        self.fuse_sd_4 = PagFM(planes * 2, planes)

        self.layer5_detail_semantic = self._make_layer(Bottleneck, planes * 2, planes * 2, 1)

    def _make_layer(self, block, inplanes, planes, n_blocks, stride=1):
        downsample = None
        if stride != 1 or inplanes != planes * block.expansion:
            downsample = nn.Sequential(
                nn.Conv2d(inplanes, planes * block.expansion, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(planes * block.expansion, momentum=bn_mom),
            )
        layers = [block(inplanes, planes, stride, downsample)]
        inplanes = planes * block.expansion
        for i in range(1, n_blocks):
            layers.append(block(inplanes, planes, stride=1, no_relu=(i == (n_blocks - 1))))
        return nn.Sequential(*layers)

    def forward(self, x):
        B, _, H, W = x.size()
        x = self.relu(self.layer1(self.conv1(x)))  # 1/4
        x = self.relu(self.layer2(x))              # 1/8

        # semantic stage3
        if self.semantic_kernel_size[0] == 0:
            xs = self.relu(self.layer3_semantic(x))  # 1/16
        else:
            xs = self.layer3_semantic(self.layer3_down_semantic(x))
            xs = self.norm3_semantic(xs.flatten(2).transpose(1, 2))
            xs = xs.permute(0, 2, 1).reshape(B, -1, int(H / 16), int(W / 16)).contiguous()

        # detail stage3
        if self.detail_kernel_size[0] != 0:
            xd = self.layer3_detail_conv(x)
            xd = self.layer3_detail(xd)
            xd = self.norm3_detail(xd.flatten(2).transpose(1, 2))
            xd = xd.permute(0, 2, 1).reshape(B, -1, int(H / 8), int(W / 8)).contiguous()
        else:
            xd = self.layer3_detail(x)  # 1/8

        xd = self.fuse_sd_3(xd, self.compression3(xs))
        xds_inter = xd

        # semantic stage4
        if self.semantic_kernel_size[1] == 0:
            xs = self.relu(self.layer4_semantic(xs))
        else:
            xs = self.layer4_semantic_1(self.layer4_down_semantic(xs))
            _, C, feat_H, feat_W = xs.size()
            xs = self.norm4_semantic_1(xs.flatten(2).transpose(1, 2))
            xs = xs.permute(0, 2, 1).reshape(B, C, feat_H, feat_W).contiguous()
            xs = self.layer4_semantic_2(xs)
            xs = self.norm4_semantic_2(xs.flatten(2).transpose(1, 2))
            xs = xs.permute(0, 2, 1).reshape(B, C, feat_H, feat_W).contiguous()

        if self.detail_kernel_size[0] == 0:
            xd = self.relu(xd)

        # detail stage4
        if self.detail_kernel_size[1] != 0:
            xd = self.layer4_detail_conv(xd)
            xd = self.layer4_detail(xd)
            xd = self.norm4_detail(xd.flatten(2).transpose(1, 2))
            xd = xd.permute(0, 2, 1).reshape(B, -1, int(H / 8), int(W / 8)).contiguous()
        else:
            xd = self.layer4_detail(xd)

        xd = self.fuse_sd_4(xd, self.compression4(xs))
        if self.detail_kernel_size[1] == 0:
            xd = self.relu(xd)

        xds = self.layer5_detail_semantic(xd)
        return xs, xds, xd, xds_inter


class BEVANet_SEG(nn.Module):
    def __init__(
        self,
        lka=SDLSKA,
        dwconv=DWConv,
        pwconv=PWConv,
        ppm=DLKPPM,
        fb=BGAF,
        semantic_kernel_size=(35, 35, 35),
        detail_kernel_size=(23, 23),
        mlp_expand=(4, 4, 4),
        n_blocks=(2, 2, 4, 4, 2),
        num_classes=6,
        planes=64,
        ppm_planes=96,
        head_planes=128,
        seg_augment=True,
    ):
        super().__init__()
        self.semantic_kernel_size = list(semantic_kernel_size)
        self.seg_augment = bool(seg_augment)

        self.backbone = BEVANet_backbone(
            lka=lka, dwconv=dwconv, pwconv=pwconv,
            semantic_kernel_size=semantic_kernel_size,
            detail_kernel_size=detail_kernel_size,
            mlp_expand=mlp_expand,
            n_blocks=n_blocks,
            planes=planes,
        )

        if self.semantic_kernel_size[2] == 0 and n_blocks[4] > 1:
            self.layer5_semantic_seg = self.backbone._make_layer(Bottleneck, planes * 8, planes * 8, n_blocks[4], stride=2)
        else:
            self.layer5_down_semantic_seg = self.backbone._make_layer(BasicBlock, planes * 8, planes * 16, 1, stride=2)
            self.layer5_semantic_1_seg = EVAN(lka=lka, dwconv=dwconv, pwconv=pwconv, dim=planes * 16,
                                              kernel_size=self.semantic_kernel_size[2], mlp_expand=mlp_expand[2])
            self.norm5_semantic_1_seg = nn.LayerNorm(planes * 16)
            self.layer5_semantic_2_seg = EVAN(lka=lka, dwconv=dwconv, pwconv=pwconv, dim=planes * 16,
                                              kernel_size=self.semantic_kernel_size[2], mlp_expand=mlp_expand[2])
            self.norm5_semantic_2_seg = nn.LayerNorm(planes * 16)

        self.layer5_detail_boundary = self.backbone._make_layer(Bottleneck, planes * 2, planes * 2, 1)
        self.spp = ppm(planes * 16, ppm_planes, planes * 4)
        self.dfm = fb(planes * 4, planes * 4)

        if self.seg_augment:
            self.seghead_ds = segmenthead(planes * 2, head_planes, num_classes)
            self.seghead_db = segmenthead(planes * 2, planes, 1)

        self.head = segmenthead(planes * 4, head_planes, num_classes)

    def forward(self, x):
        xs, xds, xd, xds_inter = self.backbone(x)
        if self.semantic_kernel_size[2] == 0:
            xs = self.layer5_semantic_seg(xs)
        else:
            xs = self.layer5_semantic_1_seg(self.layer5_down_semantic_seg(xs))
            B, _, H, W = xs.size()
            xs = self.norm5_semantic_1_seg(xs.flatten(2).transpose(1, 2))
            xs = xs.permute(0, 2, 1).reshape(B, -1, H, W).contiguous()
            xs = self.layer5_semantic_2_seg(xs)
            xs = self.norm5_semantic_2_seg(xs.flatten(2).transpose(1, 2))
            xs = xs.permute(0, 2, 1).reshape(B, -1, H, W).contiguous()

        xdb = self.layer5_detail_boundary(xd)
        _, _, H2, W2 = xds.size()

        xs = F.interpolate(self.spp(xs), size=[H2, W2], mode="bilinear", align_corners=algc)
        main_logits = self.head(self.dfm(xds, xs, xdb))

        if self.seg_augment:
            aux_logits = self.seghead_ds(xds_inter)
            boundary_logits = self.seghead_db(xd)
            return aux_logits, main_logits, boundary_logits
        return main_logits


# -------------------------
# mmseg Segmentor wrapper
# -------------------------
@MODELS.register_module()
class BEVANetSegmentorAllInOne(BaseSegmentor):
    """
    输出:
      - main_logits: [B,C,H,W]
      - aux_logits:  [B,C,h,w]  (seg_augment=True)
      - boundary:    [B,1,h,w]  (seg_augment=True)
    loss:
      - CE/OHEM for main + aux (balance_weights)
      - BoundaryLoss for boundary
    """
    def __init__(
        self,
        num_classes=6,
        ignore_index=255,
        # network hyperparams (和原 repo 对齐，默认就是论文/仓库常用值)
        planes=64,
        ppm_planes=96,
        head_planes=128,
        semantic_kernel_size=(35, 35, 35),
        detail_kernel_size=(23, 23),
        mlp_expand=(4, 4, 4),
        n_blocks=(2, 2, 4, 4, 2),
        seg_augment=True,
        # losses
        use_ohem=True,
        ohem_thres=0.7,
        ohem_min_kept=100000,
        balance_weights=(0.4, 1.0),     # [aux, main] 对齐你仓库的 BALANCE_WEIGHTS 思路
        sb_weights=1.0,                # 如果只有单输出时用
        boundary_coeff_bce=20.0,
        boundary_loss_type="weight_bce",
        boundary_weight=1.0,
        # mmseg stuff
        data_preprocessor=None,
        train_cfg=None,
        test_cfg=None,
        init_cfg=None,
    ):
        super().__init__(data_preprocessor=data_preprocessor, init_cfg=init_cfg)
        self.train_cfg = train_cfg
        self.test_cfg = test_cfg

        self.num_classes = int(num_classes)
        self.ignore_index = int(ignore_index)
        self.seg_augment = bool(seg_augment)

        self.net = BEVANet_SEG(
            num_classes=self.num_classes,
            planes=int(planes),
            ppm_planes=int(ppm_planes),
            head_planes=int(head_planes),
            semantic_kernel_size=semantic_kernel_size,
            detail_kernel_size=detail_kernel_size,
            mlp_expand=mlp_expand,
            n_blocks=n_blocks,
            seg_augment=self.seg_augment,
        )

        # seg loss
        self.use_ohem = bool(use_ohem)
        if self.use_ohem:
            self.seg_loss_fn = SimpleOhemCrossEntropyLoss(
                ignore_index=self.ignore_index,
                thres=ohem_thres,
                min_kept=ohem_min_kept,
            )
        else:
            self.seg_loss_fn = SimpleCrossEntropyLoss(ignore_index=self.ignore_index)

        self.balance_weights = list(balance_weights)
        self.sb_weights = float(sb_weights)

        # boundary loss
        self.boundary_loss_fn = BoundaryLoss(coeff_bce=boundary_coeff_bce, loss_type=boundary_loss_type)
        self.boundary_weight = float(boundary_weight)

    def extract_feat(self, inputs):
        return self.net(inputs)

    def encode_decode(self, inputs, batch_img_metas=None):
        out = self.net(inputs)
        if isinstance(out, (list, tuple)) and len(out) == 3:
            _, main_logits, _ = out
        else:
            main_logits = out
        main_logits = F.interpolate(main_logits, size=inputs.shape[2:], mode="bilinear", align_corners=False)
        return main_logits

    def _forward(self, inputs, data_samples=None):
        return self.encode_decode(inputs, None)

    def loss(self, inputs, data_samples):
        out = self.net(inputs)

        gt = torch.stack([ds.gt_sem_seg.data for ds in data_samples], dim=0).squeeze(1).long()  # [B,H,W]

        losses = {}

        if self.seg_augment and isinstance(out, (list, tuple)) and len(out) == 3:
            aux_logits, main_logits, boundary_logits = out

            # upsample logits
            main_logits = F.interpolate(main_logits, size=gt.shape[-2:], mode="bilinear", align_corners=False)
            aux_logits = F.interpolate(aux_logits, size=gt.shape[-2:], mode="bilinear", align_corners=False)

            # seg losses
            bw = self.balance_weights
            if len(bw) == 2:
                loss_aux = bw[0] * self.seg_loss_fn(aux_logits, gt)
                loss_main = bw[1] * self.seg_loss_fn(main_logits, gt)
                losses["loss_aux"] = loss_aux
                losses["loss_seg"] = loss_main
            else:
                # 兜底：按 sb_weights 只算主输出
                losses["loss_seg"] = self.sb_weights * self.seg_loss_fn(main_logits, gt)

            # boundary GT from seg GT
            boundary_gt = seg_to_boundary(gt, self.ignore_index)  # [B,H,W]
            # boundary pred upsample -> [B,1,H,W]
            boundary_logits = F.interpolate(boundary_logits, size=gt.shape[-2:], mode="bilinear", align_corners=False)
            boundary_gt = boundary_gt.unsqueeze(1)  # [B,1,H,W]
            losses["loss_boundary"] = self.boundary_weight * self.boundary_loss_fn(boundary_logits, boundary_gt)

            losses["loss"] = losses["loss_seg"] + losses.get("loss_aux", 0.0) + losses["loss_boundary"]
            return losses

        # seg_augment=False 或者只输出 main
        main_logits = out if not isinstance(out, (list, tuple)) else out[0]
        main_logits = F.interpolate(main_logits, size=gt.shape[-2:], mode="bilinear", align_corners=False)
        losses["loss_seg"] = self.sb_weights * self.seg_loss_fn(main_logits, gt)
        losses["loss"] = losses["loss_seg"]
        return losses

    @torch.no_grad()
    def predict(self, inputs, data_samples=None):
        logits = self.encode_decode(inputs, None)
        seg_pred = logits.argmax(dim=1)  # [B,H,W]
        if data_samples is None:
            return seg_pred
        for i in range(len(data_samples)):
            data_samples[i].pred_sem_seg = PixelData(data=seg_pred[i].unsqueeze(0))
        return data_samples
