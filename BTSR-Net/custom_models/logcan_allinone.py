# custom_models/logcan_allinone.py
import torch
import torch.nn as nn
import torch.nn.functional as F

from mmengine.registry import MODELS
from mmengine.structures import PixelData
from mmseg.models.segmentors.base import BaseSegmentor
from mmengine.runner import load_checkpoint


# ============================================================
# 1) ResNet50 OS32 (minimal, no auto-download pretrained)
# ============================================================

def conv3x3(in_planes, outplanes, stride=1):
    return nn.Conv2d(in_planes, outplanes, kernel_size=3, stride=stride, padding=1, bias=False)

class Bottleneck(nn.Module):
    expansion = 4
    def __init__(self, in_planes, planes, stride=1, dilation=1, downsample=None):
        super().__init__()
        self.conv1 = nn.Conv2d(in_planes, planes, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, 3, stride=stride, padding=dilation, dilation=dilation, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.conv3 = nn.Conv2d(planes, planes * self.expansion, 1, bias=False)
        self.bn3 = nn.BatchNorm2d(planes * self.expansion)

        self.relu = nn.ReLU(inplace=False)
        self.relu_inplace = nn.ReLU(inplace=True)
        self.downsample = downsample
        self.dilation = dilation
        self.stride = stride

    def forward(self, x):
        residual = x

        out = self.relu(self.bn1(self.conv1(x)))
        out = self.relu(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))

        if self.downsample is not None:
            residual = self.downsample(x)

        out = out + residual
        out = self.relu_inplace(out)
        return out

class Resnet(nn.Module):
    def __init__(self, block, layers, out_stride=32, use_stem=False, stem_channels=64, in_channels=3):
        super().__init__()
        self.inplanes = 64
        outstride_to_strides_and_dilations = {
            8:  ((1, 2, 1, 1), (1, 1, 2, 4)),
            16: ((1, 2, 2, 1), (1, 1, 1, 2)),
            32: ((1, 2, 2, 2), (1, 1, 1, 1)),
        }
        stride_list, dilation_list = outstride_to_strides_and_dilations[out_stride]

        self.use_stem = use_stem
        if use_stem:
            self.stem = nn.Sequential(
                conv3x3(in_channels, stem_channels // 2, stride=2),
                nn.BatchNorm2d(stem_channels // 2),
                nn.ReLU(inplace=False),
                conv3x3(stem_channels // 2, stem_channels // 2),
                nn.BatchNorm2d(stem_channels // 2),
                nn.ReLU(inplace=False),
                conv3x3(stem_channels // 2, stem_channels),
                nn.BatchNorm2d(stem_channels),
                nn.ReLU(inplace=False),
            )
        else:
            self.conv1 = nn.Conv2d(in_channels, stem_channels, kernel_size=7, stride=2, padding=3, bias=False)
            self.bn1 = nn.BatchNorm2d(stem_channels)
            self.relu = nn.ReLU(inplace=False)

        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        self.layer1 = self._make_layer(block, 64,  blocks=layers[0], stride=stride_list[0], dilation=dilation_list[0])
        self.layer2 = self._make_layer(block, 128, blocks=layers[1], stride=stride_list[1], dilation=dilation_list[1])
        self.layer3 = self._make_layer(block, 256, blocks=layers[2], stride=stride_list[2], dilation=dilation_list[2])
        self.layer4 = self._make_layer(block, 512, blocks=layers[3], stride=stride_list[3], dilation=dilation_list[3])

    def _make_layer(self, block, planes, blocks, stride=1, dilation=1, contract_dilation=True):
        downsample = None
        dilations = [dilation] * blocks
        if contract_dilation and dilation > 1:
            dilations[0] = dilation // 2

        if stride != 1 or self.inplanes != planes * block.expansion:
            downsample = nn.Sequential(
                nn.Conv2d(self.inplanes, planes * block.expansion, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(planes * block.expansion),
            )

        layers = [block(self.inplanes, planes, stride, dilation=dilations[0], downsample=downsample)]
        self.inplanes = planes * block.expansion
        for i in range(1, blocks):
            layers.append(block(self.inplanes, planes, dilation=dilations[i]))
        return nn.Sequential(*layers)

    def forward(self, x):
        if self.use_stem:
            x = self.stem(x)
        else:
            x = self.relu(self.bn1(self.conv1(x)))

        x = self.maxpool(x)
        x1 = self.layer1(x)   # 1/4   256
        x2 = self.layer2(x1)  # 1/8   512
        x3 = self.layer3(x2)  # 1/16  1024
        x4 = self.layer4(x3)  # 1/32  2048
        return (x1, x2, x3, x4)

def build_resnet50_os32(pretrained=True):
    _ = pretrained  # placeholder: 不自动下载权重
    return Resnet(Bottleneck, [3, 4, 6, 3], out_stride=32, use_stem=False)


# ============================================================
# 2) LoGCAN Head
# ============================================================

def conv_3x3(in_channel, out_channel):
    return nn.Sequential(
        nn.Conv2d(in_channel, out_channel, kernel_size=3, stride=1, padding=1, bias=False),
        nn.BatchNorm2d(out_channel),
        nn.ReLU(inplace=True),
    )

def patch_split(x, patch_size):
    # x: (B,C,H,W) -> (B*num_h*num_w, C, patch_h, patch_w)
    B, C, H, W = x.size()
    num_h, num_w = patch_size
    patch_h, patch_w = H // num_h, W // num_w
    out = x.view(B, C, num_h, patch_h, num_w, patch_w)
    out = out.permute(0, 2, 4, 1, 3, 5).contiguous().view(-1, C, patch_h, patch_w)
    return out

def patch_recover(x, patch_size):
    # x: (B*num_h*num_w, C, patch_h, patch_w) -> (B,C,H,W)
    N, C, patch_h, patch_w = x.size()
    num_h, num_w = patch_size
    H, W = num_h * patch_h, num_w * patch_w
    B = N // (num_h * num_w)

    out = x.view(B, num_h, num_w, C, patch_h, patch_w)
    out = out.permute(0, 3, 1, 4, 2, 5).contiguous().view(B, C, H, W)
    return out

class SelfAttentionBlock(nn.Module):
    """
    query_feats: (N, C, patch_h, patch_w)
    key_feats  : (N, C, K, 1)
    value_feats: (N, C, K, 1)
    """
    def __init__(self, key_in_channels, query_in_channels, transform_channels, out_channels,
                 key_query_num_convs, value_out_num_convs):
        super().__init__()
        self.key_project = self._proj(key_in_channels, transform_channels, key_query_num_convs)
        self.query_project = self._proj(query_in_channels, transform_channels, key_query_num_convs)
        self.value_project = self._proj(key_in_channels, transform_channels, value_out_num_convs)
        self.out_project = self._proj(transform_channels, out_channels, value_out_num_convs)
        self.transform_channels = transform_channels

    def _proj(self, in_ch, out_ch, num_convs):
        layers = [
            nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        ]
        for _ in range(num_convs - 1):
            layers += [
                nn.Conv2d(out_ch, out_ch, kernel_size=1, stride=1, padding=0, bias=False),
                nn.BatchNorm2d(out_ch),
                nn.ReLU(inplace=True),
            ]
        return nn.Sequential(*layers)

    def forward(self, query_feats, key_feats, value_feats):
        # query: (N, HW, C)
        query = self.query_project(query_feats).flatten(2).transpose(1, 2).contiguous()
        # key: (N, C, K)
        key = self.key_project(key_feats).flatten(2).contiguous()
        # value: (N, K, C)
        value = self.value_project(value_feats).flatten(2).transpose(1, 2).contiguous()

        sim_map = torch.matmul(query, key)  # (N, HW, K)
        sim_map = (self.transform_channels ** -0.5) * sim_map
        sim_map = F.softmax(sim_map, dim=-1)

        context = torch.matmul(sim_map, value)  # (N, HW, C)
        context = context.transpose(1, 2).contiguous().view(query_feats.size(0), -1, *query_feats.shape[2:])
        context = self.out_project(context)
        return context

class SpatialGatherModule(nn.Module):
    def __init__(self, scale=1):
        super().__init__()
        self.scale = scale

    def forward(self, features, probs):
        # probs: (B, K, H, W)
        batch_size, num_classes, h, w = probs.size()
        probs = probs.view(batch_size, num_classes, -1)
        probs = F.softmax(self.scale * probs, dim=2)

        # features: (B, C, H, W) -> (B, HW, C)
        features = features.view(batch_size, features.size(1), -1).transpose(1, 2).contiguous()
        ocr_context = torch.matmul(probs, features)  # (B, K, C)
        ocr_context = ocr_context.transpose(1, 2).contiguous().unsqueeze(-1)  # (B, C, K, 1)
        return ocr_context

class MRAM(nn.Module):
    """
    feat: (B, C, H, W)
    global_center: (B, C, K, 1)
    """
    def __init__(self, in_channels, inner_channels, num_class, patch_size=(4, 4)):
        super().__init__()
        self.patch_size = patch_size
        self.feat_decoder = nn.Conv2d(in_channels, num_class, kernel_size=1)

        self.correlate_net = SelfAttentionBlock(
            key_in_channels=in_channels,
            query_in_channels=in_channels,
            transform_channels=inner_channels,
            out_channels=in_channels,
            key_query_num_convs=2,
            value_out_num_convs=1,
        )

        self.get_center = SpatialGatherModule()
        self.cat_conv = nn.Sequential(
            conv_3x3(in_channels * 2, in_channels),
            nn.Dropout2d(0.1),
            conv_3x3(in_channels, in_channels),
            nn.Dropout2d(0.1),
        )

    def forward(self, feat, global_center):
        pred = self.feat_decoder(feat)              # (B,K,H,W)
        patch_feat = patch_split(feat, self.patch_size)
        patch_pred = patch_split(pred, self.patch_size)

        local_center = self.get_center(patch_feat, patch_pred)  # (B*nh*nw, C, K, 1)
        num_h, num_w = self.patch_size
        global_center_rep = global_center.repeat(num_h * num_w, 1, 1, 1)

        new_feat = self.correlate_net(patch_feat, local_center, global_center_rep)
        new_feat = patch_recover(new_feat, self.patch_size)
        out = self.cat_conv(torch.cat([feat, new_feat], dim=1))
        return out

def upsample_add(x_small, x_big):
    x_small = F.interpolate(x_small, scale_factor=2, mode="bilinear", align_corners=False)
    return torch.cat([x_small, x_big], dim=1)

class LoGCAN_Head(nn.Module):
    def __init__(self, in_channel=(256, 512, 1024, 2048), transform_channel=128, num_class=6):
        super().__init__()
        self.bottleneck1 = conv_3x3(in_channel[0], transform_channel)
        self.bottleneck2 = conv_3x3(in_channel[1], transform_channel)
        self.bottleneck3 = conv_3x3(in_channel[2], transform_channel)
        self.bottleneck4 = conv_3x3(in_channel[3], transform_channel)

        self.decoder_stage1 = nn.Conv2d(transform_channel, num_class, kernel_size=1)
        self.global_gather = SpatialGatherModule()

        self.center1 = MRAM(transform_channel, transform_channel // 2, num_class)
        self.center2 = MRAM(transform_channel, transform_channel // 2, num_class)
        self.center3 = MRAM(transform_channel, transform_channel // 2, num_class)
        self.center4 = MRAM(transform_channel, transform_channel // 2, num_class)

        self.catconv1 = conv_3x3(transform_channel * 2, transform_channel)
        self.catconv2 = conv_3x3(transform_channel * 2, transform_channel)
        self.catconv3 = conv_3x3(transform_channel * 2, transform_channel)
        self.catconv  = conv_3x3(transform_channel, transform_channel)

    def forward(self, x_list):
        feat1 = self.bottleneck1(x_list[0])
        feat2 = self.bottleneck2(x_list[1])
        feat3 = self.bottleneck3(x_list[2])
        feat4 = self.bottleneck4(x_list[3])

        pred1 = self.decoder_stage1(feat4)  # aux logits @ 1/32
        global_center = self.global_gather(feat4, pred1)

        new_feat4 = self.center4(feat4, global_center)

        feat3 = self.catconv1(upsample_add(new_feat4, feat3))
        new_feat3 = self.center3(feat3, global_center)

        feat2 = self.catconv2(upsample_add(new_feat3, feat2))
        new_feat2 = self.center2(feat2, global_center)

        feat1 = self.catconv3(upsample_add(new_feat2, feat1))
        new_feat1 = self.center1(feat1, global_center)

        new_feat4 = F.interpolate(new_feat4, scale_factor=8, mode="bilinear", align_corners=False)
        new_feat3 = F.interpolate(new_feat3, scale_factor=4, mode="bilinear", align_corners=False)
        new_feat2 = F.interpolate(new_feat2, scale_factor=2, mode="bilinear", align_corners=False)

        out = self.catconv(new_feat1 + new_feat2 + new_feat3 + new_feat4)  # feature @ 1/4
        return [out, pred1]  # [feature(1/4), aux_logits(1/32)]


# ============================================================
# 3) Classifier + Upsample
# ============================================================

class Base_Classifier(nn.Module):
    def __init__(self, transform_channel=128, num_class=6):
        super().__init__()
        self.classifier = nn.Conv2d(transform_channel, num_class, kernel_size=1, stride=1)

    def forward(self, out):
        pred = self.classifier(out[0])  # logits @ 1/4
        return [pred] + out[1:]

class Interpolate(nn.Module):
    def __init__(self, scale=(4, 32), mode='bilinear'):
        super().__init__()
        self.scale_list = list(scale)
        self.mode = mode

    def forward(self, x_list):
        for i in range(len(self.scale_list)):
            x_list[i] = F.interpolate(
                x_list[i],
                scale_factor=self.scale_list[i],
                mode=self.mode,
                align_corners=False if self.mode == 'bilinear' else None
            )
        return x_list


# ============================================================
# 4) All-in-one LoGCANNet + mmseg Segmentor
# ============================================================

@MODELS.register_module()
class LoGCANNetAllInOne(nn.Module):
    """Return (pred, pred1) both upsampled to input size."""
    def __init__(self, num_classes=6, transform_channel=128, pretrained_backbone=False):
        super().__init__()
        self.backbone = build_resnet50_os32(pretrained=pretrained_backbone)
        self.seghead = LoGCAN_Head(
            in_channel=(256, 512, 1024, 2048),
            transform_channel=transform_channel,
            num_class=num_classes
        )
        self.classifier = Base_Classifier(transform_channel=transform_channel, num_class=num_classes)
        self.upsample = Interpolate(scale=(4, 32), mode='bilinear')

    def forward(self, x):
        feats = self.backbone(x)
        x_list = self.seghead(feats)        # [feat_1_4, aux_1_32]
        x_list = self.classifier(x_list)    # [pred_1_4, aux_1_32]
        x_list = self.upsample(x_list)      # [pred, aux] -> both H,W
        pred = x_list[0]
        pred1 = x_list[1]
        return pred, pred1


@MODELS.register_module()
class LoGCANSegmentorAllInOne(BaseSegmentor):
    """
    mmseg wrapper.
    重点：
      - 不在 loss 的 __init__ 传 ignore_index（你环境不支持）
      - 在 loss forward 时传 ignore_index；如果也不支持，fallback 到 F.cross_entropy
    """
    def __init__(self,
                 num_classes=6,
                 transform_channel=128,
                 pretrained_backbone=False,
                 backbone_ckpt=None,
                 aux_weight=0.8,
                 ignore_index=255,
                 decode_loss=dict(type='CrossEntropyLoss', use_sigmoid=False, loss_weight=1.0),
                 aux_loss=dict(type='CrossEntropyLoss', use_sigmoid=False, loss_weight=1.0),
                 data_preprocessor=None,
                 train_cfg=None,
                 test_cfg=None,
                 init_cfg=None):
        super().__init__(data_preprocessor=data_preprocessor, init_cfg=init_cfg)
        self.train_cfg = train_cfg
        self.test_cfg = test_cfg

        self.ignore_index = int(ignore_index)
        self.num_classes = int(num_classes)

        self.net = LoGCANNetAllInOne(
            num_classes=num_classes,
            transform_channel=transform_channel,
            pretrained_backbone=pretrained_backbone
        )
        if pretrained_backbone and backbone_ckpt is not None:
            # strict=False：允许 key 不完全匹配，尽最大可能加载
            load_checkpoint(self.net.backbone, backbone_ckpt, map_location='cpu', strict=False)
            print(f"[INFO] Loaded backbone pretrained from: {backbone_ckpt}", flush=True)

        # 这里 build 的 loss 不带 ignore_index
        self.loss_decode = MODELS.build(decode_loss)
        self.loss_aux = MODELS.build(aux_loss) if aux_loss is not None else None
        self.aux_weight = float(aux_weight)

    def extract_feat(self, inputs):
        # 这里返回 logits 也行（只是为了满足 BaseSegmentor 的抽象接口）
        return self.net(inputs)

    def encode_decode(self, inputs, batch_img_metas=None):
        pred, _ = self.net(inputs)
        return pred

    def _forward(self, inputs, data_samples=None):
        return self.net(inputs)

    def _ce_loss_robust(self, loss_module, logits, gt):
        """
        兼容不同 mmseg 版本：
          1) 优先尝试 loss_module(logits, gt, ignore_index=...)
          2) 不行就 fallback F.cross_entropy(ignore_index=...)
        """
        try:
            return loss_module(logits, gt, ignore_index=self.ignore_index)
        except TypeError:
            # 兜底：直接用 torch 的 CE
            return F.cross_entropy(logits, gt, ignore_index=self.ignore_index)

    def loss(self, inputs, data_samples):
        pred, pred1 = self.net(inputs)

        # data_samples: list[SegDataSample], gt_sem_seg.data: (1,H,W)
        gt = torch.stack([ds.gt_sem_seg.data for ds in data_samples], dim=0).squeeze(1).long()

        losses = {}
        losses['loss_seg'] = self._ce_loss_robust(self.loss_decode, pred, gt)

        if self.loss_aux is not None:
            aux = self._ce_loss_robust(self.loss_aux, pred1, gt)
            losses['loss_aux'] = aux * self.aux_weight

        losses['loss'] = losses['loss_seg'] + losses.get('loss_aux', 0.0)
        return losses

    @torch.no_grad()
    def predict(self, inputs, data_samples=None):
        logits = self.encode_decode(inputs, None)       # (B,C,H,W)
        seg_pred = logits.argmax(dim=1)                 # (B,H,W)

        if data_samples is None:
            return seg_pred

        for i in range(len(data_samples)):
            data_samples[i].pred_sem_seg = PixelData(data=seg_pred[i].unsqueeze(0))
        return data_samples
