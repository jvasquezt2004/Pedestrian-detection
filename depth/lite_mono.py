import cv2
import torch
from PIL import Image as PILImage

from vision_tools.depth.base import BaseDepth
from vision_tools.model_io import load_lite_mono


class LiteMono(BaseDepth):
    def __init__(self, device=None):
        super().__init__(device)
        self.encoder, self.decoder, self.device, self.feed_h, self.feed_w = (
            load_lite_mono(self.device)
        )

    def infer(self, image_path):
        from torchvision import transforms

        if isinstance(image_path, str):
            input_image = PILImage.open(image_path).convert("RGB")
        else:
            input_image = PILImage.fromarray(
                cv2.cvtColor(image_path, cv2.COLOR_BGR2RGB)
            )

        original_w, original_h = input_image.size
        input_image = input_image.resize((self.feed_w, self.feed_h), PILImage.LANCZOS)
        input_tensor = transforms.ToTensor()(input_image).unsqueeze(0).to(self.device)

        with torch.no_grad():
            features = self.encoder(input_tensor)
            outputs = self.decoder(features)
            disp = outputs[("disp", 0)]

        disp_resized = torch.nn.functional.interpolate(
            disp, (original_h, original_w), mode="bilinear", align_corners=False
        )
        return disp_resized.squeeze().cpu().numpy()
