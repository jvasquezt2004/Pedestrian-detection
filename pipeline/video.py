import cv2
import numpy as np
from tqdm import tqdm

from vision_tools.depth.depth_anything import DepthAnything
from vision_tools.depth.lite_mono import LiteMono
from vision_tools.detection.detector import YOLODetector


def _load_depth_model(depth_model, depth_encoder, device):
    if depth_model == "none":
        return None
    if depth_model == "lite-mono":
        return LiteMono(device=device)
    if depth_model == "depth-anything":
        return DepthAnything(encoder=depth_encoder, device=device)
    raise ValueError(f"Unsupported depth model: {depth_model}")


def _colorize_depth(depth_map):
    depth = np.asarray(depth_map).squeeze().astype(np.float32)
    depth = depth - depth.min()
    max_value = depth.max()
    if max_value > 0:
        depth = depth / max_value
    depth = (depth * 255).astype(np.uint8)
    return cv2.applyColorMap(depth, cv2.COLORMAP_JET)


def _draw_detection(frame, detection, depth_value=None, depth_unit="rel"):
    x1, y1, x2, y2 = [int(v) for v in detection["bbox"]]
    class_name = detection["class_name"]
    confidence = detection["confidence"]
    color = (0, 255, 0)

    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

    label = f"{class_name} {confidence:.2f}"
    if depth_value is not None:
        label += f" {depth_value:.2f}{depth_unit}"

    label_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)
    label_y = max(y1, label_size[1] + 10)
    cv2.rectangle(
        frame,
        (x1, label_y - label_size[1] - 10),
        (x1 + label_size[0], label_y),
        color,
        -1,
    )
    cv2.putText(
        frame,
        label,
        (x1, label_y - 5),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (0, 0, 0),
        2,
    )


def process_video(
    video_path,
    yolo_model_path,
    depth_model="lite-mono",
    depth_encoder="vits",
    depth_interval=15,
    depth_scale=1.0,
    depth_unit="rel",
    output_path="output.mp4",
    conf=0.25,
    device=None,
    class_names=None,
    show_depth=False,
):
    print(f"Processing video: {video_path}")

    if depth_model != "none" and depth_interval < 1:
        raise ValueError("depth_interval must be greater than 0")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    fps = int(cap.get(cv2.CAP_PROP_FPS))
    if fps <= 0:
        fps = 30
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    print(f"Video: {width}x{height} @ {fps}fps, {total_frames} frames")

    detector = YOLODetector(
        yolo_model_path, class_names=class_names, conf=conf, device=device
    )
    depth_estimator = _load_depth_model(depth_model, depth_encoder, device)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    frame_idx = 0
    latest_depth = None
    pbar = tqdm(total=total_frames, desc="Processing frames")

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        detections = detector.predict(frame)

        if depth_estimator and (latest_depth is None or frame_idx % depth_interval == 0):
            latest_depth = depth_estimator.infer(frame)

        output_frame = frame.copy()
        if show_depth and latest_depth is not None:
            output_frame = _colorize_depth(latest_depth)
            output_frame = cv2.resize(output_frame, (width, height))

        scale_x = scale_y = 1.0
        if latest_depth is not None:
            depth_h, depth_w = latest_depth.shape[:2]
            scale_x = depth_w / width
            scale_y = depth_h / height

        for det in detections:
            x1, y1, x2, y2 = det["bbox"]
            depth_value = None
            if depth_estimator and latest_depth is not None:
                depth_value = depth_estimator.get_depth_at_bbox(
                    latest_depth,
                    x1 * scale_x,
                    y1 * scale_y,
                    x2 * scale_x,
                    y2 * scale_y,
                )
                depth_value *= depth_scale

            _draw_detection(output_frame, det, depth_value, depth_unit)

        out.write(output_frame)
        frame_idx += 1
        pbar.update(1)

    pbar.close()
    cap.release()
    out.release()

    print(f"Output saved to: {output_path}")
    return output_path
