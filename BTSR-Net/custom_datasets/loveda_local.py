# custom_datasets/loveda_local.py
from mmseg.registry import DATASETS
from mmseg.datasets import BaseSegDataset

@DATASETS.register_module()
class LoveDALocalDataset(BaseSegDataset):
    METAINFO = dict(
        classes=(
            'Background',   # 0
            'Building',     # 1
            'Road',         # 2
            'Water',        # 3
            'Barren',       # 4
            'Forest',       # 5
            'Farmland',     # 6
        ),
        palette=[
            [255, 255, 255],  # 0 Background
            [255,   0,   0],  # 1 Building
            [255, 255,   0],  # 2 Road
            [0,     0, 255],  # 3 Water
            [159, 129, 183],  # 4 Barren
            [0,   255,   0],  # 5 Forest
            [255, 195, 128],  # 6 Farmland
        ]
    )

    def __init__(self,
                 data_root,
                 data_prefix,
                 ann_file,
                 pipeline,
                 img_suffix='.png',
                 seg_map_suffix='.png',
                 reduce_zero_label=False):
        super().__init__(
            data_root=data_root,
            data_prefix=data_prefix,
            ann_file=ann_file,
            pipeline=pipeline,
            img_suffix=img_suffix,
            seg_map_suffix=seg_map_suffix,
            reduce_zero_label=reduce_zero_label,
        )
