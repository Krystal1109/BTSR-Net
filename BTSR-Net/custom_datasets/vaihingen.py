# custom_datasets/vaihingen.py
from mmseg.datasets import BaseSegDataset
from mmseg.registry import DATASETS

@DATASETS.register_module()
class VaihingenDataset(BaseSegDataset):
    """ISPRS Vaihingen（已由 prepare_vaihingen.py 转成索引掩码）"""
    METAINFO = dict(
        classes=(
            'impervious',  # 0
            'building',    # 1
            'low_veg',     # 2
            'tree',        # 3
            'car',         # 4
            'clutter'      # 5
        ),
        # RGB 调色板（只用于渲染/可视化）
        palette=[
            [255, 255, 255],  # impervious -> white
            [0,   0, 255],    # building   -> blue
            [0, 255, 255],    # low_veg    -> cyan
            [0, 255,   0],    # tree       -> green
            [255, 255, 0],    # car        -> yellow
            [255,   0, 0],    # clutter    -> red
        ],
        ignore_index=255
    )

    def __init__(self,
                 img_suffix='.png',
                 seg_map_suffix='.png',
                 reduce_zero_label=False,  # 0 是有效类，不能减 1
                 **kwargs):
        super().__init__(
            img_suffix=img_suffix,
            seg_map_suffix=seg_map_suffix,
            reduce_zero_label=reduce_zero_label,
            **kwargs
        )
