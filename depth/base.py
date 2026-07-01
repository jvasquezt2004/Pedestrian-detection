from abc import ABC, abstractmethod

import numpy as np

from vision_tools.config import DEFAULT_DEPTH_KERNEL


class BaseDepth(ABC):
    def __init__(self, device=None):
        from vision_tools.model_io import get_device

        self.device = device or get_device()

    @abstractmethod
    def infer(self, image):
        pass

    def get_depth_at_bbox(self, depth_map, x1, y1, x2, y2, kernel_size=None):
        depth_map = np.asarray(depth_map).squeeze()
        h, w = depth_map.shape[:2]
        x_min = max(0, int(min(x1, x2)))
        x_max = min(w, int(max(x1, x2)))
        y_min = max(0, int(min(y1, y2)))
        y_max = min(h, int(max(y1, y2)))
        region = depth_map[y_min:y_max, x_min:x_max]
        if region.size > 0:
            return float(np.median(1.0 / (region + 1e-6)))

        cx = int((x1 + x2) / 2)
        cy = int((y1 + y2) / 2)
        return self.get_depth_at_point(depth_map, cx, cy, kernel_size)

    def get_depth_at_point(self, depth_map, x, y, kernel_size=None):
        kernel_size = kernel_size or DEFAULT_DEPTH_KERNEL
        depth_map = np.asarray(depth_map).squeeze()
        h, w = depth_map.shape[:2]
        x, y = int(x), int(y)
        half_k = kernel_size // 2
        x_min = max(0, x - half_k)
        x_max = min(w, x + half_k + 1)
        y_min = max(0, y - half_k)
        y_max = min(h, y + half_k + 1)
        region = depth_map[y_min:y_max, x_min:x_max]
        if region.size > 0:
            return float(np.median(1.0 / (region + 1e-6)))
        return float(1.0 / (depth_map[min(y, h - 1), min(x, w - 1)] + 1e-6))
