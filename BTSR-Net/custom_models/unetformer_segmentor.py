import torch
import torch.nn.functional as F

from mmseg.models import BaseSegmentor
from mmseg.registry import MODELS
from mmseg.structures import SegDataSample

from custom_models.unetformer_net import UNetFormer
from mmengine.structures import PixelData

@MODELS.register_module()
class UNetFormerSegmentor(BaseSegmentor):
    """
    mmseg wrapper for GeoSeg UNetFormer
    """

    def __init__(
        self,
        num_classes,
        decode_channels=64,
        dropout=0.1,
        backbone_name='swsl_resnet18',
        pretrained=True,
        window_size=8,
        loss_decode=None,
        loss_aux=None,
        use_aux=True,
        data_preprocessor=None,
        train_cfg=None,
        test_cfg=None,
        init_cfg=None,
    ):
        super().__init__(
            data_preprocessor=data_preprocessor,
            init_cfg=init_cfg
        )

        self.num_classes = num_classes
        self.use_aux = use_aux

        # ===== GeoSeg UNetFormer =====
        self.model = UNetFormer(
            decode_channels=decode_channels,
            dropout=dropout,
            backbone_name=backbone_name,
            pretrained=pretrained,
            window_size=window_size,
            num_classes=num_classes,
        )

        # ===== losses =====
        self.loss_decode = MODELS.build(loss_decode)
        self.loss_aux = MODELS.build(loss_aux) if use_aux else None

        self.train_cfg = train_cfg
        self.test_cfg = test_cfg

    # ------------------------------------------------
    # 1. extract_feat（mmseg 强制接口）
    # ------------------------------------------------
    def extract_feat(self, inputs):
        """
        UNetFormer 自己在 forward 里做 backbone + decoder，
        mmseg 不需要中间特征，这里直接返回 inputs
        """
        return inputs

    # ------------------------------------------------
    # 2. encode_decode（推理时用）
    # ------------------------------------------------
    def encode_decode(self, inputs, batch_img_metas):
        logits = self.model(inputs)
        return logits

    # ------------------------------------------------
    # 3. _forward（train / test 的底层调用）
    # ------------------------------------------------
    def _forward(self, inputs, data_samples=None):
        return self.model(inputs)

    # ------------------------------------------------
    # training forward
    # ------------------------------------------------
    def loss(self, inputs, data_samples):
        # ===== 1. collect GT =====
        seg_gt = torch.stack(
            [ds.gt_sem_seg.data for ds in data_samples],
            dim=0
        )

        # [B, 1, H, W] -> [B, H, W]
        if seg_gt.ndim == 4:
            seg_gt = seg_gt.squeeze(1)

        # 强制 dtype & device
        seg_gt = seg_gt.long().to(inputs.device)

        # ===== 2. forward =====
        if self.use_aux:
            seg_logit, aux_logit = self.model(inputs)
        else:
            seg_logit = self.model(inputs)
            aux_logit = None

        # ===== 3. resize logits（极其重要）=====
        seg_logit = F.interpolate(
            seg_logit,
            size=seg_gt.shape[-2:],
            mode='bilinear',
            align_corners=False
        )

        losses = {}

        # ===== 4. main loss =====
        losses['loss_seg'] = self.loss_decode(
            seg_logit,
            seg_gt,
            ignore_index=255
        )

        # ===== 5. aux loss =====
        if self.use_aux and aux_logit is not None:
            aux_logit = F.interpolate(
                aux_logit,
                size=seg_gt.shape[-2:],
                mode='bilinear',
                align_corners=False
            )
            losses['loss_aux'] = self.loss_aux(
                aux_logit,
                seg_gt,
                ignore_index=255
            )

        return losses

    # ------------------------------------------------
    # inference
    # ------------------------------------------------
    def predict(self, inputs, data_samples=None):
        seg_logit = self.model(inputs)
        if isinstance(seg_logit, (tuple, list)):
            seg_logit = seg_logit[0]

        seg_pred = seg_logit.argmax(dim=1, keepdim=True)  # [B, 1, H, W]

        if data_samples is None:
            data_samples = [SegDataSample() for _ in range(seg_pred.size(0))]

        results = []
        for i in range(seg_pred.size(0)):
            data_sample = data_samples[i]
            data_sample.pred_sem_seg = PixelData(
                data=seg_pred[i]
            )
            results.append(data_sample)

        return results