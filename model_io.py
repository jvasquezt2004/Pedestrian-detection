import pickle
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import torch

from ultralytics import YOLO

from vision_tools.config import (
    DEPTH_ANYTHING_CONFIGS,
    DEPTH_ANYTHING_URLS,
    LITE_MONO_REPO,
    LITE_MONO_WEIGHTS_URL,
)


class LightningUnpickler(pickle.Unpickler):
    def __init__(self, file, checkpoint_dir):
        super().__init__(file)
        self._checkpoint_dir = Path(checkpoint_dir).resolve()

    def persistent_load(self, saved_id):
        if isinstance(saved_id, tuple) and len(saved_id) >= 5:
            file_index = saved_id[2]
            if isinstance(file_index, str) and file_index.isdigit():
                tensor_path = self._checkpoint_dir / "data" / file_index
                if tensor_path.exists():
                    data = np.fromfile(tensor_path, dtype=np.float16)
                    return torch.HalfStorage(data.tolist())
        return None


def get_device(device=None):
    if device:
        return device
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_yolo(model_path, device=None):
    model_path = Path(model_path)
    device = get_device(device)

    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")

    if model_path.is_file():
        model = YOLO(str(model_path))
        if model_path.suffix in (".pt", ".pth"):
            model.to(device)
        return model

    if model_path.is_dir() and (model_path / "data.pkl").exists():
        with open(model_path / "data.pkl", "rb") as f:
            unpickler = LightningUnpickler(f, model_path)
            checkpoint = unpickler.load()

        if isinstance(checkpoint, dict):
            if "model" in checkpoint:
                model_obj = checkpoint["model"]
                for param in model_obj.parameters():
                    param.data = param.data.float()
                base_model = YOLO("yolo12l.pt")
                base_model.model = model_obj
                base_model.to(device)
                return base_model

            if "state_dict" in checkpoint:
                state_dict = checkpoint["state_dict"]
                model = YOLO("yolo12l.pt")
                model_state = dict(model.model.state_dict())
                filtered = {
                    k: v
                    for k, v in state_dict.items()
                    if k in model_state and v.shape == model_state[k].shape
                }
                model.model.load_state_dict(filtered, strict=False)
                model.to(device)
                return model

        raise ValueError(f"Unrecognized checkpoint format: {model_path}")

    raise FileNotFoundError(f"Model not found or invalid format: {model_path}")


def load_depth_anything(encoder="vits", device=None):
    try:
        from depth_anything_v2.dpt import DepthAnythingV2
    except ImportError as exc:
        raise ImportError(
            "Depth Anything V2 is not installed. Install the optional "
            "depth-anything-v2 dependency before using this backend."
        ) from exc

    device = get_device(device)
    print(f"Loading Depth Anything V2 ({encoder}) on {device}...")

    config = DEPTH_ANYTHING_CONFIGS[encoder]
    model = DepthAnythingV2(**config)

    checkpoint_dir = Path("checkpoints")
    checkpoint_dir.mkdir(exist_ok=True)
    checkpoint_path = checkpoint_dir / f"depth_anything_v2_{encoder}.pth"

    if not checkpoint_path.exists():
        print(f"Downloading Depth Anything V2 {encoder} model...")
        urllib.request.urlretrieve(DEPTH_ANYTHING_URLS[encoder], checkpoint_path)
        print(f"Downloaded to {checkpoint_path}")

    model.load_state_dict(torch.load(checkpoint_path, map_location="cpu"))
    model = model.to(device).eval()
    print("Depth model loaded successfully!")
    return model, device


def load_lite_mono(device=None):
    repos_dir = Path("repos/Lite-Mono")
    if not repos_dir.exists():
        print("Cloning Lite-Mono repo...")
        repos_dir.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "clone", LITE_MONO_REPO, str(repos_dir)], check=True)

    if str(repos_dir) not in sys.path:
        sys.path.insert(0, str(repos_dir))

    base_dir = repos_dir / "weights"
    base_dir.mkdir(parents=True, exist_ok=True)

    weights_dir = None
    for subdir in base_dir.iterdir():
        if subdir.is_dir():
            enc = subdir / "encoder.pth"
            dec = subdir / "depth.pth"
            if enc.exists() and dec.exists():
                weights_dir = subdir
                break

    if weights_dir is None:
        print("Downloading Lite-Mono weights...")
        zip_path = base_dir / "lite-mono.zip"
        urllib.request.urlretrieve(LITE_MONO_WEIGHTS_URL, zip_path)

        with zipfile.ZipFile(zip_path, "r") as z:
            z.extractall(base_dir)
        zip_path.unlink()

        for subdir in base_dir.iterdir():
            if subdir.is_dir():
                enc = subdir / "encoder.pth"
                dec = subdir / "depth.pth"
                if enc.exists() and dec.exists():
                    weights_dir = subdir
                    break

    if weights_dir is None:
        raise FileNotFoundError("Lite-Mono weights not found after download")

    device = get_device(device)
    print(f"Loading Lite-Mono on {device}...")

    import networks

    encoder_dict = torch.load(weights_dir / "encoder.pth", map_location=device)
    decoder_dict = torch.load(weights_dir / "depth.pth", map_location=device)

    feed_height = encoder_dict["height"]
    feed_width = encoder_dict["width"]

    encoder = networks.LiteMono(model="lite-mono", height=feed_height, width=feed_width)
    model_dict = encoder.state_dict()
    encoder.load_state_dict({k: v for k, v in encoder_dict.items() if k in model_dict})
    encoder.to(device).eval()

    depth_decoder = networks.DepthDecoder(np.array(encoder.num_ch_enc), scales=range(3))
    depth_decoder.load_state_dict(
        {k: v for k, v in decoder_dict.items() if k in depth_decoder.state_dict()}
    )
    depth_decoder.to(device).eval()

    print("Lite-Mono loaded successfully!")
    return encoder, depth_decoder, device, feed_height, feed_width
