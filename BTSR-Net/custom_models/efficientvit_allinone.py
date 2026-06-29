# custom_models/efficientvit_allinone.py
import torch
import torch.nn as nn
import torch.nn.functional as F

from mmengine.registry import MODELS
from mmengine.structures import PixelData
from mmseg.models.segmentors.base import BaseSegmentor

# =========================================================
# 只 import 你真正用得到的 EfficientViT 代码
# =========================================================
from efficientvit.models.efficientvit.backbone import (
    efficientvit_backbone_b0,
    efficientvit_backbone_b1,
    efficientvit_backbone_b2,
    efficientvit_backbone_b3,
    efficientvit_backbone_l1,
    efficientvit_backbone_l2,
)
from efficientvit.models.efficientvit.seg import SegHead, EfficientViTSeg


# =========================================================
# 1. 构建 EfficientViT-Seg（真正干活的网络）
# =========================================================
def build_efficientvit_seg(variant: str, num_classes: int) -> EfficientViTSeg:
    variant = variant.lower()

    if variant == "b0":
        backbone = efficientvit_backbone_b0()
        in_channels = [128, 64, 32]
        head_width = 32
        head_depth = 1
        expand_ratio = 4
        middle_op = "mbconv"
        final_expand = 4
        norm_eps = 1e-5

    elif variant == "b1":
        backbone = efficientvit_backbone_b1()
        in_channels = [256, 128, 64]
        head_width = 64
        head_depth = 3
        expand_ratio = 4
        middle_op = "mbconv"
        final_expand = None
        norm_eps = 1e-5

    elif variant == "b2":
        backbone = efficientvit_backbone_b2()
        in_channels = [384, 192, 96]
        head_width = 96
        head_depth = 3
        expand_ratio = 4
        middle_op = "mbconv"
        final_expand = None
        norm_eps = 1e-5

    elif variant == "b3":
        backbone = efficientvit_backbone_b3()
        in_channels = [512, 256, 128]
        head_width = 128
        head_depth = 3
        expand_ratio = 4
        middle_op = "mbconv"
        final_expand = None
        norm_eps = 1e-5

    elif variant == "l1":
        backbone = efficientvit_backbone_l1()
        in_channels = [512, 256, 128]
        head_width = 128
        head_depth = 3
        expand_ratio = 4
        middle_op = "fmbconv"
        final_expand = 8
        norm_eps = 1e-7

    elif variant == "l2":
        backbone = efficientvit_backbone_l2()
        in_channels = [512, 256, 128]
        head_width = 128
        head_depth = 3
        expand_ratio = 4
        middle_op = "fmbconv"
        final_expand = 8
        norm_eps = 1e-7

    else:
        raise ValueError(f"Unsupported variant: {variant}")

    head = SegHead(
        fid_list=["stage4", "stage3", "stage2"],
        in_channel_list=in_channels,
        stride_list=[32, 16, 8],
        head_stride=8,
        head_width=head_width,
        head_depth=head_depth,
        expand_ratio=expand_ratio,
        middle_op=middle_op,
        final_expand=final_expand,
        n_classes=num_classes,
        dropout=0.0,
        norm="bn2d",
        act_func="hswish",
    )

    model = EfficientViTSeg(backbone, head)

    # 统一 norm eps
    for m in model.modules():
        if isinstance(m, (nn.BatchNorm2d, nn.SyncBatchNorm)):
            m.eps = norm_eps

    return model


# =========================================================
# 2. 注册一个“可被 cfg build 的网络”
# =========================================================
@MODELS.register_module()
class EfficientViTSegNet(nn.Module):
    def __init__(self, variant="b1", num_classes=6, **kwargs):
        super().__init__()
        self.model = build_efficientvit_seg(variant, num_classes)
        self.num_classes = num_classes

    def forward(self, x):
        return self.model(x)


# =========================================================
# 3. mmseg Segmentor（你训练/验证真正用的）
# =========================================================
@MODELS.register_module()
class EfficientViTSegmentorAllInOne(BaseSegmentor):

    def __init__(
        self,
        net,
        decode_loss=dict(type="CrossEntropyLoss", use_sigmoid=False, loss_weight=1.0),
        data_preprocessor=None,
        train_cfg=None,
        test_cfg=None,
        init_cfg=None,
    ):
        super().__init__(data_preprocessor=data_preprocessor, init_cfg=init_cfg)

        self.train_cfg = train_cfg
        self.test_cfg = test_cfg

        self.net = MODELS.build(net)
        self.loss_decode = MODELS.build(decode_loss)
        self.num_classes = getattr(self.net, "num_classes", None)

    # ===== 必须实现的抽象方法 =====
    def extract_feat(self, inputs):
        return None

    def encode_decode(self, inputs, batch_img_metas=None):
        logits = self.net(inputs)
        if logits.shape[-2:] != inputs.shape[-2:]:
            logits = F.interpolate(
                logits, size=inputs.shape[-2:], mode="bilinear", align_corners=False
            )
        return logits

    def _forward(self, inputs, data_samples=None):
        return self.encode_decode(inputs)

    def loss(self, inputs, data_samples):
        logits = self.encode_decode(inputs)
        gt = torch.stack(
            [ds.gt_sem_seg.data for ds in data_samples], dim=0
        ).squeeze(1).long()

        loss = self.loss_decode(logits, gt)
        return dict(loss_seg=loss, loss=loss)

    @torch.no_grad()
    def predict(self, inputs, data_samples=None):
        logits = self.encode_decode(inputs)
        seg_pred = logits.argmax(dim=1)

        if data_samples is None:
            return seg_pred

        for i in range(len(data_samples)):
            data_samples[i].pred_sem_seg = PixelData(
                data=seg_pred[i].unsqueeze(0)
            )
        return data_samples
