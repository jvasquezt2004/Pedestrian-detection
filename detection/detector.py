from vision_tools.model_io import load_yolo, get_device


class YOLODetector:
    def __init__(self, model_path, class_names=None, conf=0.25, device=None):
        self.class_names = class_names
        self.conf = conf
        self.device = device or get_device()
        self.model = load_yolo(model_path, self.device)

    def predict(self, image):
        results = self.model.predict(image, conf=self.conf, verbose=False)
        return extract_detections(results, self.class_names, self.model)


def extract_detections(results, target_classes, model):
    detections = []
    if not results or results[0].boxes is None:
        return detections

    target_set = set(target_classes) if target_classes else None
    class_to_idx = (
        {name: i for i, name in enumerate(target_classes)} if target_classes else None
    )
    boxes = results[0].boxes

    for box, cls_id, conf in zip(boxes.xyxy, boxes.cls, boxes.conf):
        cid = int(cls_id)
        class_name = model.names.get(cid, None)
        if class_name is None:
            continue
        if target_set is not None and class_name not in target_set:
            continue

        x1, y1, x2, y2 = box.cpu().numpy()
        detections.append(
            {
                "bbox": [float(x1), float(y1), float(x2), float(y2)],
                "confidence": float(conf),
                "class_id": class_to_idx[class_name] if class_to_idx else cid,
                "class_name": class_name,
            }
        )

    return detections
