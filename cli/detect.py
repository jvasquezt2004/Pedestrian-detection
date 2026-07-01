import argparse
from vision_tools.pipeline.video import process_video


def main():
    parser = argparse.ArgumentParser(
        description="YOLO + monocular depth video processing"
    )
    parser.add_argument("-v", "--video", required=True, help="Path to input video file")
    parser.add_argument(
        "-y",
        "--yolo-model",
        required=True,
        help="Path to trained YOLO model or TensorRT engine",
    )
    parser.add_argument(
        "--depth-model",
        default="lite-mono",
        choices=["lite-mono", "depth-anything", "none"],
        help="Depth backend (default: lite-mono)",
    )
    parser.add_argument(
        "-d",
        "--depth-encoder",
        default="vits",
        choices=["vits", "vitb", "vitl", "vitg"],
        help="Depth Anything encoder, used only with --depth-model depth-anything",
    )
    parser.add_argument(
        "--depth-interval",
        type=int,
        default=15,
        help="Run depth estimation every N frames (default: 15)",
    )
    parser.add_argument(
        "--depth-scale",
        type=float,
        default=1.0,
        help="Calibration multiplier applied to raw relative depth (default: 1.0)",
    )
    parser.add_argument(
        "--depth-unit",
        default="rel",
        help="Unit suffix shown in labels, for example 'm' after calibration",
    )
    parser.add_argument(
        "-o", "--output", default="output.mp4", help="Output video path"
    )
    parser.add_argument(
        "-c", "--conf", type=float, default=0.25, help="YOLO confidence threshold"
    )
    parser.add_argument("--device", type=str, default=None, help="Device to use")
    parser.add_argument(
        "--classes",
        nargs="*",
        default=None,
        help="Optional class names to keep. Defaults to all model classes.",
    )
    parser.add_argument(
        "--show-depth",
        action="store_true",
        help="Render the depth map instead of the original video frame",
    )

    args = parser.parse_args()

    process_video(
        video_path=args.video,
        yolo_model_path=args.yolo_model,
        depth_model=args.depth_model,
        depth_encoder=args.depth_encoder,
        depth_interval=args.depth_interval,
        depth_scale=args.depth_scale,
        depth_unit=args.depth_unit,
        output_path=args.output,
        conf=args.conf,
        device=args.device,
        class_names=args.classes,
        show_depth=args.show_depth,
    )

    print(f"Done! Output video: {args.output}")
