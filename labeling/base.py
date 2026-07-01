from abc import ABC, abstractmethod
from pathlib import Path


class BaseLabeler(ABC):
    def __init__(self, class_names, conf=0.25, iou=0.45, device=None):
        self.class_names = class_names
        self.conf = conf
        self.iou = iou
        self.device = device

    @abstractmethod
    def label(self, images_dir, output_dir, limit=None):
        pass

    @staticmethod
    def _write_yolo_label(label_path, annotations):
        if annotations:
            with open(label_path, "w") as f:
                for class_id, x_center, y_center, width, height in annotations:
                    f.write(
                        f"{class_id} {x_center:.6f} {y_center:.6f} "
                        f"{width:.6f} {height:.6f}\n"
                    )
        else:
            label_path.touch()

    @staticmethod
    def collect_images(images_dir, limit=None):
        images_dir = Path(images_dir)
        image_files = sorted(
            f
            for f in images_dir.iterdir()
            if f.suffix.lower() in (".jpg", ".jpeg", ".png")
        )
        if limit:
            image_files = image_files[:limit]
        return image_files
