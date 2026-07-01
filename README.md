# Vision Tools

Computer vision utilities for a real-time pedestrian urban obstacle detection system. The project supports YOLO-based object detection, monocular depth estimation, video inference, auto-labeling, evaluation, and visualization workflows used around the paper **"Real-Time Object Detection System for Pedestrian Urban Environments Using Computer Vision"**.

## Research Snapshot

| Component | Selected Approach | Result |
| --- | --- | --- |
| Object detection | YOLOv9s INT8 on Jetson Orin Nano Super | 48.19 FPS, 0.768 mAP@50 |
| Distance estimation | Lite-Mono with median bbox depth | 29.08% MAPE |
| Integrated pipeline | YOLO every frame, Lite-Mono every 15 frames | 22 FPS, 44.16 ms latency |
| Target context | Pedestrian urban environments | Portable edge deployment |

## Pipeline

```mermaid
flowchart LR
    A[Camera frame] --> B[YOLO detector]
    A --> C[Lite-Mono depth estimator]
    C --> D[Depth map refreshed every N frames]
    B --> E[Bounding boxes]
    D --> F[Median depth inside each box]
    E --> F
    F --> G[Class, confidence, estimated distance]
```

The final paper configuration uses YOLOv9s for detection and Lite-Mono for monocular distance estimation. The code keeps Depth Anything V2 as an optional backend for comparison.

## Repository Layout

| Path | Purpose |
| --- | --- |
| `cli/` | Command-line entry points for detection, labeling, evaluation, and visualization |
| `detection/` | YOLO loading, prediction parsing, bbox utilities |
| `depth/` | Lite-Mono and Depth Anything V2 wrappers |
| `evaluation/` | Detection and depth metric helpers |
| `labeling/` | YOLO teacher model auto-labeling |
| `pipeline/` | Integrated video processing pipeline |
| `preprocessing/` | Image enhancement and augmentation helpers |
| `visualization/` | Bounding box drawing utilities |

## Installation

Create an environment and install the Python dependencies.

Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install -e .
```

macOS/Linux:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

On Jetson devices, install the NVIDIA-compatible PyTorch and TorchVision wheels first, then install the remaining requirements. TensorRT itself is provided through the Jetson/NVIDIA stack rather than this `requirements.txt` file.

## Quick Start

Run the paper-style video pipeline with a trained YOLO model or TensorRT engine:

```bash
vision-detect \
  --video data/demo.mp4 \
  --yolo-model models/yolov9s_int8.engine \
  --output outputs/demo.mp4 \
  --depth-model lite-mono \
  --depth-interval 15
```

If you calibrated Lite-Mono with measured distances, pass the scale factor and show distances in meters:

```bash
vision-detect \
  --video data/demo.mp4 \
  --yolo-model models/yolov9s_int8.engine \
  --depth-scale 2.14 \
  --depth-unit m
```

To render the depth map instead of the original video frame:

```bash
vision-detect --video data/demo.mp4 --yolo-model models/yolov9s_int8.engine --show-depth
```

## Common Workflows

Auto-label images with a teacher YOLO model:

```bash
vision-label --input data/images --output data/labels --model yolo12x.pt --classes person bicycle car motorcycle bus
```

Evaluate one or more YOLO models against YOLO-format labels:

```bash
vision-evaluate --images data/images --labels data/labels --models models/yolov9s.pt models/yolov12m.pt
```

Create visual comparisons between ground truth and predictions:

```bash
vision-visualize --images data/images --labels data/labels --models models/yolov9s.pt --output outputs/vis
```

## Depth Calibration

The monocular depth models produce relative depth values. To convert them to approximate meters, compute a scale factor from measured reference samples:

```text
scale = median(real_distance / raw_depth)
distance = scale * raw_depth
```

The video pipeline estimates object distance from the median relative depth inside each detected bounding box, which is more robust to noisy object edges than using a single pixel.

## Assets Not Included

Large or externally licensed assets are intentionally not stored in this repository:

| Asset | Reason |
| --- | --- |
| VIDVIP dataset | External dataset |
| Cityscapes dataset | External dataset |
| Private calibration samples | Local measurement dataset |
| Trained YOLO/TensorRT weights | Large generated artifacts |
| Lite-Mono weights | Downloaded on first Lite-Mono use |

## Limitations

- Monocular distance estimation is approximate and should be treated as near/far guidance, not precise ranging.
- The paper reports adaptability metrics from auto-labeled data, so those values estimate generalization rather than exact human-annotated accuracy.
- Assistive technology use would require additional safety, usability, and user acceptance studies.

## Paper

If you use this code, cite the related paper:

```text
Real-Time Object Detection System for Pedestrian Urban Environments Using Computer Vision
Jorge Alonso Vasquez Trujillo, Aldo Yael Hernandez Flores, Daniel Sanchez Ruiz, Jesus Garcia Ramirez
```
