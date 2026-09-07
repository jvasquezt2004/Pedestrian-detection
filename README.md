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
| `jetson_benchmarks/` | Benchmark scripts for latency, depth staleness, and power/thermal stability on Jetson (see [Jetson Benchmarks](#jetson-benchmarks)) |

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

## Jetson Benchmarks

`jetson_benchmarks/` implements the experimental measurement protocol (block B, protocol `IEEE-ESL-Jun-26-0482`) used to characterize the pipeline on the Jetson Orin Nano Super. It replicates the exact production logic (same thresholds, preprocessing, and depth-every-N-frames policy) and produces the per-frame CSVs and summaries reported in the paper.

| Script | Purpose | Where to run |
| --- | --- | --- |
| `B0_document_config.py` | Document the device configuration before measuring: power mode (`nvpmodel`), clocks (`jetson_clocks`), JetPack/L4T/CUDA/TensorRT versions, Python libraries, CPU governors, memory. Writes a text report. | Jetson |
| `B1_measure_latency.py` | Measure per-frame latency broken down by stage (capture, detection, depth, fusion) and write a CSV with one row per frame. Supports looping the video and time-bounded runs. | Jetson |
| `B1_analyze_latency.py` | Aggregate the B1 CSVs into the latency table (mean, p50, p95, p99, max, equivalent FPS) for detection-only frames, depth frames, and global, plus per-stage breakdown. | Any machine |
| `B2_analyze_staleness.py` | Quantify depth map staleness in milliseconds (age of the map on each frame), the theoretical worst case, and the induced position error for relative speeds of 1.5, 3.0, and 4.5 m/s. | Any machine |
| `B3_sustained_run.py` | Orchestrate the sustained run (default 30 minutes): documents config, starts `tegrastats` logging, and runs B1 with the video on loop. | Jetson |
| `B3_analyze_tegrastats.py` | Parse the tegrastats log and the frame CSV: power draw (VDD_IN, VDD_CPU_GPU_CV, VDD_SOC), energy per frame, FPS/W, peak RAM, temperature, throttling detection, FPS stability (minute 30 vs. minute 1), and an FPS/temperature-vs-time figure. | Any machine |

### Requirements on the Jetson

- A YOLO model at the project root: `9s_fp16.engine`, `9s_int8.engine`, or `9s.pt` (auto-detected in that order, or force one with `--engine`). This must be the same engine used for the reported 44.16 ms figures.
- The Lite-Mono 8M ONNX export at `lite-mono-8m_onnx/encoder.onnx` and `decoder.onnx` (see [Assets Not Included](#assets-not-included)).
- `tegrastats` (part of the Jetson/NVIDIA stack) for the B3 sustained run.

### Typical workflow

1. Capture and archive the device configuration (also record the `NV Power Mode` in the paper, without it FPS numbers are not comparable across power modes):

   ```bash
   python3 B0_document_config.py
   ```

2. Measure per-frame latency on each test scene (use videos with at least 3000 frames):

   ```bash
   python3 B1_measure_latency.py --video /path/scene1.mp4 --out salidas/B1_scene1.csv
   ```

3. Analyze the runs on any machine. The first 200 frames of each run (TensorRT warmup) are discarded automatically:

   ```bash
   python3 B1_analyze_latency.py salidas/B1_scene1.csv
   python3 B2_analyze_staleness.py salidas/B1_scene1.csv --depth-every 15
   ```

4. Run the sustained 30-minute benchmark with power and thermal logging:

   ```bash
   python3 B3_sustained_run.py /path/scene1.mp4
   python3 B3_analyze_tegrastats.py \
       --tegrastats salidas/B3_<ts>/tegrastats_30min.log \
       --frames salidas/B3_<ts>/B3_frames_30min.csv
   ```

### Outputs

All artifacts are written under `jetson_benchmarks/salidas/`: the B0 text report, the per-frame B1 CSVs, the B1/B2 summary CSVs, and one `B3_<timestamp>/` folder per sustained run containing the tegrastats log, the frame CSV, the `B3_resumen.csv` summary, and the FPS/temperature figure.

If the pipeline runs inside Docker, `tegrastats` is not available in the container: run `B3_sustained_run.py` with `--sin-tegrastats` and start `tegrastats` manually on the Jetson host with the log path the script prints.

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
| Lite-Mono 8M ONNX export (`lite-mono-8m_onnx/`) | Exported from the Lite-Mono checkpoint for the Jetson benchmarks |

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
