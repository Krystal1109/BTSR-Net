# custom_datasets/transforms.py
import numpy as np

from mmengine.registry import TRANSFORMS

@TRANSFORMS.register_module()
class RemapBoundaryToIgnore:
    """把某个类别 id（比如 Potsdam 的 Boundary=6）映射为 ignore_index（比如 255）"""

    def __init__(self, boundary_id=6, ignore_index=255):
        self.boundary_id = int(boundary_id)
        self.ignore_index = int(ignore_index)

    def transform(self, results: dict) -> dict:
        # mmseg 的 LoadAnnotations 会把 mask 放在 results['gt_seg_map']
        if 'gt_seg_map' not in results:
            return results

        seg = results['gt_seg_map']
        # seg 可能是 np.ndarray / PIL 转成的 np
        if not isinstance(seg, np.ndarray):
            seg = np.array(seg)

        seg = seg.astype(np.int64, copy=False)
        seg[seg == self.boundary_id] = self.ignore_index
        results['gt_seg_map'] = seg.astype(np.uint8, copy=False)
        return results

    def __call__(self, results: dict) -> dict:
        return self.transform(results)

    def __repr__(self) -> str:
        return f'{self.__class__.__name__}(boundary_id={self.boundary_id}, ignore_index={self.ignore_index})'
