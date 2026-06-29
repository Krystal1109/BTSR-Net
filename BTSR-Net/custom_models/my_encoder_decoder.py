from typing import List, Tuple

import torch
import torch.nn.functional as F
from torch import nn

from mmseg.registry import MODELS
from mmseg.models.segmentors import EncoderDecoder
from mmseg.structures import SegDataSample
from mmengine.structures import PixelData

# 创新点一：边界 + 距离 head
from .boundary_head import BoundaryDistanceHead  # noqa: F401
# 创新点二：拓扑骨架 head
from .topology_head import TopologyHead          # noqa: F401
# 双流结构细化 head（新版 Innovation-3）
from .structure_refine_head import StructureRefineHead  # noqa: F401

IGNORE_INDEX_DEFAULT = 255

@MODELS.register_module()
class MyEncoderDecoder(EncoderDecoder):
    """双流版 EncoderDecoder（三个创新点）.

    - Innovation-1: BoundaryDistanceHead
    - Innovation-2: TopologyHead + 多尺度 TSR 融合
    - Innovation-3: 双流 StructureRefineHead
        * 语义流：OCRHead 输出 seg_logits_raw，用全图 CE 训练（主 mIoU 指标）
        * 结构流：seg_logits_raw.detach + {boundary, dist, topo} 提示
            -> refine_logits，在窄带区域用 CE 训练，仅更新结构流参数
        * 推理：final_logits = seg_logits_raw + λ * band_mask * (refine_logits - seg_logits_raw)
          （band_mask 由距离分支 dist_logits 预测得到，只在“结构窄带”融合）
    """

    def __init__(
        self,
        backbone,
        decode_head,
        neck=None,
        auxiliary_head=None,
        boundary_head=None,      # 创新点一
        topology_head=None,      # 创新点二
        refine_head=None,        # 创新点三（结构流 head）
        train_cfg=None,
        test_cfg=None,
        data_preprocessor=None,
        pretrained=None,
        init_cfg=None,
        boundary_width: int = 2,
        ignore_index: int = IGNORE_INDEX_DEFAULT,
        topology_fuse_index: int = -1,      # -1: 所有尺度都融合；>=0: 只融合某一层
        topology_loss_weight: float = 0.2,  # 拓扑“核心区域”loss 权重
        topology_lambda: float = 0.5,       # TSR gate 残差强度 λ
        topology_fuse_channels=None,        # 每个尺度的通道数，可选；默认从 decode_head.in_channels 推断
        bt_consistency_weight: float = 0.1, # 边界-拓扑一致性 loss 权重（正则）
        # ⭐ 双流结构流相关超参数
        refine_loss_weight: float = 0.3,    # 结构流在窄带上的 CE 权重
        refine_infer_lambda: float = 0.3,   # 推理时 seg / refine 融合权重 λ（只在窄带区域生效）
    ):
        super().__init__(
            backbone=backbone,
            decode_head=decode_head,
            neck=neck,
            auxiliary_head=auxiliary_head,
            train_cfg=train_cfg,
            test_cfg=test_cfg,
            data_preprocessor=data_preprocessor,
            pretrained=pretrained,
            init_cfg=init_cfg,
        )

        self.ignore_index = int(ignore_index)
        self.boundary_width = int(boundary_width)

        self.topology_fuse_index = topology_fuse_index
        self.topology_loss_weight = float(topology_loss_weight)
        self.topology_lambda = float(topology_lambda)
        self.bt_consistency_weight = float(bt_consistency_weight)

        self.refine_loss_weight = float(refine_loss_weight)
        self.refine_infer_lambda = float(refine_infer_lambda)

        # -------- 边界 + 距离 Head（创新点一）--------
        if boundary_head is not None:
            self.with_boundary_head = True
            self.boundary_head = MODELS.build(boundary_head)
        else:
            self.with_boundary_head = False
            self.boundary_head = None

        # -------- 拓扑骨架 Head（创新点二）--------
        if topology_head is not None:
            self.with_topology_head = True
            self.topology_head = MODELS.build(topology_head)
        else:
            self.with_topology_head = False
            self.topology_head = None

        # -------- 结构细化 Head（双流 Innovation-3）--------
        if refine_head is not None:
            self.with_refine_head = True
            self.refine_head = MODELS.build(refine_head)
        else:
            self.with_refine_head = False
            self.refine_head = None

        # -------- 多尺度拓扑 gate 融合 conv（TSR）--------
        if self.with_topology_head:
            guide_ch = getattr(self.topology_head, 'guide_channels', None)
            if guide_ch is None:
                raise AttributeError(
                    'TopologyHead 中必须有 guide_channels 属性，'
                    '请确认 topology_head 的实现。'
                )

            # 决定每个尺度特征的通道数 C_i
            if topology_fuse_channels is not None:
                fuse_channels = list(topology_fuse_channels)
            else:
                in_chs = getattr(self.decode_head, 'in_channels', None)
                if isinstance(in_chs, int):
                    fuse_channels = [in_chs]
                elif isinstance(in_chs, (list, tuple)):
                    fuse_channels = list(in_chs)
                else:
                    raise TypeError(
                        '无法从 decode_head.in_channels 推断各尺度通道数，'
                        f'当前类型为 {type(in_chs)}，请在 config 中显式设置 '
                        '`topology_fuse_channels=[48,96,192,384]` 等。'
                    )

            fuse_convs = []
            for c in fuse_channels:
                fuse_convs.append(
                    nn.Sequential(
                        nn.Conv2d(c + guide_ch, c, kernel_size=1, bias=False),
                        nn.BatchNorm2d(c),
                        nn.Sigmoid(),   # 输出 0~1 gate
                    )
                )
            self.topology_fuse_convs = nn.ModuleList(fuse_convs)
        else:
            self.topology_fuse_convs = None

    # ================================================================
    # 小工具：stack GT
    # ================================================================
    @staticmethod
    def _stack_gt(data_samples: List[SegDataSample], device: torch.device) -> torch.Tensor:
        gt_list = []
        for sample in data_samples:
            gt = sample.gt_sem_seg.data  # [1,H,W] 或 [H,W]
            if gt.dim() == 3 and gt.shape[0] == 1:
                gt = gt[0]
            gt_list.append(gt.to(device).long())
        return torch.stack(gt_list, dim=0)  # [B,H,W]

    # ================================================================
    # OCR 主分支
    # ================================================================
    def _forward_ocr(self, feats):
        if not self.with_auxiliary_head:
            raise RuntimeError('MyEncoderDecoderTopo 假设存在 auxiliary_head 用作 OCR prev_output。')

        aux_logits = self.auxiliary_head(feats)  # [B,C,h,w]
        seg_logits = self.decode_head(
            feats,
            prev_output=aux_logits
        )  # [B,C,h,w]

        return seg_logits, aux_logits

    # ================================================================
    # 通用 CE + 像素精度
    # ================================================================
    def _compute_ce_and_acc(
        self,
        logits: torch.Tensor,
        target: torch.Tensor,
        num_classes: int,
        weight: float = 1.0,
        align_corners: bool = False,
        reduction: str = 'mean',
    ):
        B, C, h, w = logits.shape
        H, W = target.shape[-2:]

        logits_up = F.interpolate(
            logits,
            size=(H, W),
            mode='bilinear',
            align_corners=align_corners,
        )

        tgt = target.clone()
        invalid = (tgt < 0) | ((tgt >= num_classes) & (tgt != self.ignore_index))
        if invalid.any():
            tgt[invalid] = self.ignore_index

        ce = F.cross_entropy(
            logits_up,
            tgt,
            ignore_index=self.ignore_index,
            reduction=reduction,
        )
        if reduction != 'none':
            ce = ce * weight

        with torch.no_grad():
            pred = logits_up.argmax(dim=1)
            valid_mask = (tgt != self.ignore_index)
            if valid_mask.any():
                acc = (pred[valid_mask] == tgt[valid_mask]).float().mean() * 100.0
            else:
                acc = torch.tensor(0.0, device=logits.device)

        return ce, acc

    # ================================================================
    # 从语义 GT 生成：边界 + 距离标签（创新点一）
    # ================================================================
    def _generate_boundary_distance_targets(
        self,
        gt_sem: torch.Tensor,
        num_classes: int,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, H, W = gt_sem.shape

        tgt = gt_sem.clone()
        invalid = (tgt < 0) | ((tgt >= num_classes) & (tgt != self.ignore_index))
        if invalid.any():
            tgt[invalid] = self.ignore_index

        ignore_mask = (tgt == self.ignore_index)

        safe_tgt = tgt.clone()
        safe_tgt[ignore_mask] = 0

        bnd = torch.zeros_like(safe_tgt, dtype=torch.bool)

        # 与右邻
        diff = safe_tgt[:, :, :-1] != safe_tgt[:, :, 1:]
        bnd[:, :, :-1] |= diff
        bnd[:, :, 1:]  |= diff
        # 与下邻
        diff = safe_tgt[:, :-1, :] != safe_tgt[:, 1:, :]
        bnd[:, :-1, :] |= diff
        bnd[:, 1:, :]  |= diff

        bnd[ignore_mask] = False

        boundary_target = bnd.float().unsqueeze(1)           # [B,1,H,W]
        valid_mask = (~ignore_mask).unsqueeze(1).float()     # [B,1,H,W]

        # 距离等级: far / mid / near
        bnd_f = boundary_target

        d1 = F.max_pool2d(bnd_f, kernel_size=3, stride=1, padding=1)
        d3 = F.max_pool2d(bnd_f, kernel_size=7, stride=1, padding=3)

        near = (d1 > 0.5).squeeze(1)
        band = (d3 > 0.5).squeeze(1) & (~near)
        far  = ~(d3 > 0.5).squeeze(1)

        dist_target = torch.zeros_like(tgt, dtype=torch.long)
        dist_target[band] = 1
        dist_target[near] = 2
        dist_target[ignore_mask] = self.ignore_index

        return boundary_target, dist_target, valid_mask

    # ================================================================
    # 边界 + 距离损失（创新点一）
    # ================================================================
    def _compute_boundary_distance_loss(
        self,
        boundary_logits: torch.Tensor,
        dist_logits: torch.Tensor,
        gt_sem: torch.Tensor,
        num_classes: int,
    ):
        B, _, h, w = boundary_logits.shape
        H, W = gt_sem.shape[-2:]

        boundary_logits_up = F.interpolate(
            boundary_logits,
            size=(H, W),
            mode='bilinear',
            align_corners=False,
        )
        dist_logits_up = F.interpolate(
            dist_logits,
            size=(H, W),
            mode='bilinear',
            align_corners=False,
        )

        boundary_target, dist_target, valid_mask = \
            self._generate_boundary_distance_targets(gt_sem, num_classes=num_classes)

        bce = F.binary_cross_entropy_with_logits(
            boundary_logits_up,
            boundary_target,
            reduction='none',
        )
        bce = (bce * valid_mask).sum() / valid_mask.sum().clamp(min=1.0)

        dist_ce = F.cross_entropy(
            dist_logits_up,
            dist_target,
            ignore_index=self.ignore_index,
        )

        wb = getattr(self.boundary_head, 'loss_boundary_weight', 1.0)
        wd = getattr(self.boundary_head, 'loss_distance_weight', 0.4)

        loss_boundary = bce * wb
        loss_dist = dist_ce * wd
        loss_total = loss_boundary + loss_dist

        log_dict = {
            'boundary.bce': loss_boundary,
            'boundary.dist': loss_dist,
            'boundary.loss': loss_total,
        }
        return loss_total, log_dict, dist_target

    # ================================================================
    # TSR：Topology-guided Structural Refinement（多尺度 gate 融合）
    # ================================================================
    def _fuse_topology_feat(self, feats, topo_feat):
        if (not self.with_topology_head) or (self.topology_fuse_convs is None):
            return feats

        feats = list(feats)
        n_layer = min(len(feats), len(self.topology_fuse_convs))

        if self.topology_fuse_index is None or self.topology_fuse_index < 0:
            fuse_indices = range(n_layer)
        else:
            idx = int(self.topology_fuse_index)
            if 0 <= idx < n_layer:
                fuse_indices = [idx]
            else:
                return tuple(feats)

        for i in fuse_indices:
            f = feats[i]                       # [B,C_i,H,W]
            B, C, H, W = f.shape

            topo_up = F.interpolate(
                topo_feat,
                size=(H, W),
                mode='bilinear',
                align_corners=False,
            )

            gate_in = torch.cat([f, topo_up], dim=1)       # [B, C_i+guide_ch, H, W]
            alpha = self.topology_fuse_convs[i](gate_in)   # [B, C_i, H, W], 0~1

            feats[i] = f * (1.0 + self.topology_lambda * alpha)

        return tuple(feats)

    # ================================================================
    # 拓扑“核心区域”loss（Innovation-2，可选）
    # ================================================================
    def _compute_topology_loss(
        self,
        topo_logits: torch.Tensor,
        dist_target: torch.Tensor,
        gt_sem: torch.Tensor,
    ):
        if self.topology_loss_weight <= 0:
            loss_topo = topo_logits.new_tensor(0.0)
            log_dict = {'topology.bce': loss_topo}
            return loss_topo, log_dict

        B, _, h, w = topo_logits.shape
        H, W = gt_sem.shape[-2:]

        logits_up = F.interpolate(
            topo_logits,
            size=(H, W),
            mode='bilinear',
            align_corners=False,
        )

        ignore_mask = (gt_sem == self.ignore_index)
        core_mask = (dist_target == 0) & (~ignore_mask)   # far 区域

        skel_target = core_mask.float().unsqueeze(1)      # [B,1,H,W]
        valid_mask = (~ignore_mask).unsqueeze(1).float()  # [B,1,H,W]

        bce = F.binary_cross_entropy_with_logits(
            logits_up,
            skel_target,
            reduction='none',
        )
        bce = (bce * valid_mask).sum() / valid_mask.sum().clamp(min=1.0)

        loss_topo = bce * self.topology_loss_weight
        log_dict = {
            'topology.bce': loss_topo,
        }
        return loss_topo, log_dict

    # ================================================================
    # 边界-拓扑一致性 loss（老版 Innovation-3，正则作用）
    # ================================================================
    def _compute_bt_consistency_loss(
        self,
        topo_logits: torch.Tensor,
        dist_target: torch.Tensor,
        gt_sem: torch.Tensor,
    ):
        if self.bt_consistency_weight <= 0:
            loss_bt = topo_logits.new_tensor(0.0)
            log_dict = {'bt_consistency.loss': loss_bt}
            return loss_bt, log_dict

        B, _, h, w = topo_logits.shape
        H, W = gt_sem.shape[-2:]

        logits_up = F.interpolate(
            topo_logits,
            size=(H, W),
            mode='bilinear',
            align_corners=False,
        )

        ignore_mask = (gt_sem == self.ignore_index)
        far_mask  = (dist_target == 0) & (~ignore_mask)
        near_mask = (dist_target == 2) & (~ignore_mask)

        target = torch.zeros_like(logits_up)
        target[far_mask.unsqueeze(1)] = 1.0

        w_far = 1.0
        w_near = 0.0

        weight = torch.zeros_like(logits_up)
        weight[far_mask.unsqueeze(1)] = w_far
        weight[near_mask.unsqueeze(1)] = w_near

        valid_mask = (~ignore_mask).unsqueeze(1).float()
        weight = weight * valid_mask

        bce = F.binary_cross_entropy_with_logits(
            logits_up,
            target,
            reduction='none',
        )

        loss_map = bce * weight
        denom = weight.sum().clamp(min=1.0)
        loss = loss_map.sum() / denom

        loss_bt = loss * self.bt_consistency_weight
        log_dict = {
            'bt_consistency.loss': loss_bt,
        }
        return loss_bt, log_dict

    # ================================================================
    # 训练：loss()
    # ================================================================
    def loss(self, inputs, data_samples: List[SegDataSample], **kwargs):
        device = inputs.device
        feats = self.extract_feat(inputs)
        gt_sem = self._stack_gt(data_samples, device)

        losses = {}
        total_loss = 0.0
        dist_target = None
        topo_logits_raw = None
        boundary_logits = None
        dist_logits = None

        # 1) 拓扑分支 + TSR 融合
        if self.with_topology_head and (self.topology_head is not None):
            topo_logits_raw, topo_feat = self.topology_head(list(feats))
            feats = self._fuse_topology_feat(feats, topo_feat)

        # 2) 边界 + 距离
        if self.with_boundary_head and (self.boundary_head is not None):
            boundary_logits, dist_logits = self.boundary_head(feats)
            b_loss, b_logs, dist_target = self._compute_boundary_distance_loss(
                boundary_logits,
                dist_logits,
                gt_sem,
                num_classes=self.decode_head.num_classes,
            )
            total_loss = total_loss + b_loss
            losses.update(b_logs)

        # 3-a) 拓扑核心区域 loss
        if (self.with_topology_head and (self.topology_head is not None)
                and dist_target is not None and topo_logits_raw is not None):
            t_loss, t_logs = self._compute_topology_loss(
                topo_logits=topo_logits_raw,
                dist_target=dist_target,
                gt_sem=gt_sem,
            )
            total_loss = total_loss + t_loss
            losses.update(t_logs)

        # 3-b) 边界-拓扑一致性正则
        if (self.with_topology_head and self.with_boundary_head
                and dist_target is not None and topo_logits_raw is not None):
            bt_loss, bt_logs = self._compute_bt_consistency_loss(
                topo_logits=topo_logits_raw,
                dist_target=dist_target,
                gt_sem=gt_sem,
            )
            total_loss = total_loss + bt_loss
            losses.update(bt_logs)

        # 4) OCR 主/辅头（语义流）
        seg_logits_raw, aux_logits = self._forward_ocr(feats)

        main_loss_ce, main_acc = self._compute_ce_and_acc(
            seg_logits_raw,
            gt_sem,
            num_classes=self.decode_head.num_classes,
            weight=1.0,
            align_corners=getattr(self.decode_head, 'align_corners', False),
        )

        aux_align = getattr(self.auxiliary_head, 'align_corners', False) \
            if hasattr(self.auxiliary_head, 'align_corners') else False

        aux_loss_ce, aux_acc = self._compute_ce_and_acc(
            aux_logits,
            gt_sem,
            num_classes=self.decode_head.num_classes,
            weight=0.4,
            align_corners=aux_align,
        )

        losses.update({
            'loss_ce': main_loss_ce,
            'acc_seg': main_acc,
            'aux.loss_ce': aux_loss_ce,
            'aux.acc_seg': aux_acc,
        })

        total_loss = total_loss + main_loss_ce + aux_loss_ce

        # 5) 结构流：窄带 CE（仅更新 refine_head）
        if (self.with_refine_head and (self.refine_head is not None)
                and (boundary_logits is not None)
                and (dist_logits is not None)
                and (topo_logits_raw is not None)
                and (dist_target is not None)
                and self.refine_loss_weight > 0):

            seg_det = seg_logits_raw.detach()
            bnd_det = boundary_logits.detach()
            dist_det = dist_logits.detach()
            topo_det = topo_logits_raw.detach()

            refine_logits = self.refine_head(
                seg_logits=seg_det,
                boundary_logits=bnd_det,
                dist_logits=dist_det,
                topo_logits=topo_det,
            )  # [B,C,h,w]

            B, C, h, w = refine_logits.shape
            H, W = gt_sem.shape[-2:]
            logits_up = F.interpolate(
                refine_logits,
                size=(H, W),
                mode='bilinear',
                align_corners=getattr(self.decode_head, 'align_corners', False),
            )

            tgt = gt_sem.clone()
            invalid = (tgt < 0) | ((tgt >= self.decode_head.num_classes)
                                   & (tgt != self.ignore_index))
            if invalid.any():
                tgt[invalid] = self.ignore_index

            # 窄带：靠近边界/带状区域(dist_target != 0 且 != ignore)
            band_mask = (dist_target != 0) & (dist_target != self.ignore_index)  # [B,H,W]
            band_mask_f = band_mask.float()

            ce_all = F.cross_entropy(
                logits_up,
                tgt,
                ignore_index=self.ignore_index,
                reduction='none',
            )  # [B,H,W]

            num_valid = band_mask_f.sum().clamp(min=1.0)
            ce_band = (ce_all * band_mask_f).sum() / num_valid

            refine_loss = ce_band * self.refine_loss_weight
            total_loss = total_loss + refine_loss
            losses['refine.ce'] = refine_loss

        losses['loss'] = total_loss
        return losses

    # ================================================================
    # 推理：predict()
    # ================================================================
    @torch.no_grad()
    def predict(self, inputs, data_samples: List[SegDataSample], **kwargs):
        feats = self.extract_feat(inputs)

        topo_logits = None
        boundary_logits = None
        dist_logits = None

        # 拓扑分支 + TSR 融合
        if self.with_topology_head and (self.topology_head is not None):
            topo_logits, topo_feat = self.topology_head(list(feats))
            feats = self._fuse_topology_feat(feats, topo_feat)

        # 边界分支
        if self.with_boundary_head and (self.boundary_head is not None):
            boundary_logits, dist_logits = self.boundary_head(feats)

        # 语义流 seg logits
        if self.with_auxiliary_head:
            seg_logits_raw, _ = self._forward_ocr(feats)
        else:
            seg_logits_raw = self.decode_head(feats)

        final_logits = seg_logits_raw

        # 结构流细化 + 结构窄带融合
        if (self.with_refine_head and (self.refine_head is not None)
                and (boundary_logits is not None)
                and (dist_logits is not None)
                and (topo_logits is not None)
                and self.refine_infer_lambda > 0):

            refine_logits = self.refine_head(
                seg_logits=seg_logits_raw,
                boundary_logits=boundary_logits,
                dist_logits=dist_logits,
                topo_logits=topo_logits,
            )  # [B,C,h,w]

            # === 利用 dist_logits 预测结构窄带 mask（dist_pred != 0 视为窄带） ===
            with torch.no_grad():
                # dist_logits: [B,3,h,w] (far/mid/near)
                dist_prob = F.softmax(dist_logits, dim=1)            # [B,3,h,w]
                dist_pred = dist_prob.argmax(dim=1, keepdim=True)    # [B,1,h,w]
                band_mask = (dist_pred != 0).float()                 # 0 -> far, 1/2 -> band

            lam = self.refine_infer_lambda
            # 只在 band_mask=1 的窄带区域做残差融合，其它区域保持 seg_logits_raw
            final_logits = seg_logits_raw + lam * band_mask * (refine_logits - seg_logits_raw)

        results: List[SegDataSample] = []
        for logit, sample in zip(final_logits, data_samples):
            img_h, img_w = sample.metainfo['img_shape'][:2]
            upsampled = F.interpolate(
                logit.unsqueeze(0),
                size=(img_h, img_w),
                mode='bilinear',
                align_corners=getattr(self.decode_head, 'align_corners', False),
            ).squeeze(0)
            pred_seg = upsampled.argmax(dim=0, keepdim=True)
            sample.pred_sem_seg = PixelData(data=pred_seg.cpu())
            results.append(sample)

        return results
