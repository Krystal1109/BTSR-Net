# custom_models/boundary_utils.py
import torch
import torch.nn.functional as F

def seg_to_binary_boundary(gt, boundary_width=2, ignore_index=255):
    """
    gt: LongTensor [B, H, W] or [B,1,H,W]
    return: FloatTensor [B,1,H,W] in {0,1}
    """
    if gt.dim() == 4:
        gt = gt.squeeze(1)  # [B,H,W]

    # 先把 ignore 像素设成一个不会与任何类相等的值（比如 -1）
    gt_proc = gt.clone()
    gt_proc[gt_proc == ignore_index] = -1

    # one-hot 展开每个类别，然后在每个通道上做 max-pool 看邻域变化
    # 为了简单我们直接在 label 上做 max/min：
    # 取邻域最大值 / 最小值，如果不相等说明邻域里有别的类别
    gt_max = F.max_pool2d(gt_proc.float().unsqueeze(1), kernel_size=3, stride=1, padding=1)
    gt_min = F.max_pool2d((-gt_proc).float().unsqueeze(1), kernel_size=3, stride=1, padding=1)
    gt_min = -gt_min

    boundary = (gt_max != gt_min)  # [B,1,H,W] bool
    boundary = boundary & (gt.unsqueeze(1) != ignore_index)

    # 可以再扩张一下边界宽度
    if boundary_width > 1:
        kernel = torch.ones(1, 1, boundary_width, boundary_width, device=gt.device)
        boundary = F.conv2d(boundary.float(), kernel, padding=boundary_width // 2) > 0

    return boundary.float()  # 0/1
