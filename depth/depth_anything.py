import cv2
import numpy as np

from vision_tools.depth.base import BaseDepth
from vision_tools.model_io import load_depth_anything


class DepthAnything(BaseDepth):
    def __init__(self, encoder="vits", device=None):
        super().__init__(device)
        self.encoder = encoder
        self.model, self.device = load_depth_anything(encoder, self.device)

    def infer(self, image):
        if isinstance(image, str):
            image = cv2.imread(image)
        return self.model.infer_image(image)

    def colorize(self, depth):
        depth = depth.max() - depth
        depth = (depth - depth.min()) / (depth.max() - depth.min() + 1e-8)
        depth = (depth * 255).astype(np.uint8)
        return cv2.applyColorMap(depth, cv2.COLORMAP_JET)
