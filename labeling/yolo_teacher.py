import os
from pathlib import Path

from PIL import Image
from ultralytics import YOLO
from tqdm import tqdm

from vision_tools.labeling.base import BaseLabeler
from vision_tools.model_io import get_device
from vision_tools.visualization.detections import draw_yolo_boxes


class YOLOTeacher(BaseLabeler):
    def __init__(
        self,
        model_path="yolo12x.pt",
        class_names=None,
        conf=0.25,
        iou=0.45,
        device=None,
    ):
        from vision_tools.config import CLASS_NAMES

        class_names = class_names or CLASS_NAMES
        super().__init__(class_names, conf, iou, device)
        self.model_path = Path(model_path)
        self.device = device or get_device()

    def _load_model(self):
        print(f"Loading model from {self.model_path}...")
        model = YOLO(str(self.model_path))
        model.to(self.device)
        return model

    def label(self, images_dir, output_dir, limit=None):
        images_dir = Path(images_dir)
        output_dir = Path(output_dir)
        vis_dir = output_dir / "vis"

        if not images_dir.exists():
            raise FileNotFoundError(f"Input folder not found: {images_dir}")

        os.makedirs(output_dir, exist_ok=True)
        os.makedirs(vis_dir, exist_ok=True)

        model = self._load_model()
        target_set = set(self.class_names)

        image_files = self.collect_images(images_dir, limit)
        print(f"Found {len(image_files)} images to process")
        print(f"Target classes: {self.class_names}")
        print(f"Confidence: {self.conf}, IoU: {self.iou}, Device: {self.device}")

        total_annotations = 0

        for img_path in tqdm(image_files, desc="Labeling"):
            img = Image.open(img_path)
            img_width, img_height = img.size

            results = model.predict(img, conf=self.conf, iou=self.iou, verbose=False)

            annotations = []
            if results and results[0].boxes is not None:
                boxes = results[0].boxes
                for box, cls_id in zip(boxes.xyxy, boxes.cls):
                    cid = int(cls_id)
                    class_name = model.names.get(cid, None)
                    if class_name in target_set:
                        x1, y1, x2, y2 = box.cpu().numpy()
                        target_id = self.class_names.index(class_name)
                        x_center = (x1 + x2) / 2 / img_width
                        y_center = (y1 + y2) / 2 / img_height
                        w = (x2 - x1) / img_width
                        h = (y2 - y1) / img_height
                        annotations.append((target_id, x_center, y_center, w, h))

            label_path = output_dir / (img_path.stem + ".txt")
            self._write_yolo_label(label_path, annotations)
            total_annotations += len(annotations)

            vis_path = vis_dir / img_path.name
            draw_yolo_boxes(img_path, label_path, vis_path, self.class_names)

        print(f"Completed: {len(image_files)} images, {total_annotations} annotations")
        print(f"Labels: {output_dir}")
        print(f"Visualizations: {vis_dir}")
        return output_dir
