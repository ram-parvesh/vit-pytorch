"""Video folder dataset and shared preprocessing for ViT3D."""

from pathlib import Path

import av
import numpy as np
import torch
from torch.utils.data import Dataset
from torchvision.transforms import Compose, Normalize, Resize, CenterCrop


VIDEO_EXTENSIONS = {".avi", ".mp4", ".mov", ".mkv", ".webm"}


def load_video_clip(path, frames=16, image_size=112):
    """Decode a video and return the normalized C,F,H,W tensor used by ViT3D."""
    path = Path(path)
    transform = Compose([
        Resize(image_size),
        CenterCrop(image_size),
        Normalize(mean=(0.45, 0.45, 0.45), std=(0.225, 0.225, 0.225)),
    ])
    decoded_frames = []
    try:
        with av.open(str(path)) as container:
            for frame in container.decode(video=0):
                decoded_frames.append(frame.to_rgb().to_ndarray())
    except Exception as exc:
        raise RuntimeError(f"Could not decode video {path}: {exc}") from exc
    if not decoded_frames:
        raise RuntimeError(f"Video contains no decodable frames: {path}")

    # Even temporal sampling; short videos repeat their last frame.
    indices = np.linspace(0, len(decoded_frames) - 1, frames).round().astype(np.int64)
    clip = torch.from_numpy(np.stack([decoded_frames[i] for i in indices]))
    clip = clip.permute(0, 3, 1, 2).float() / 255.
    return torch.stack([transform(frame) for frame in clip], dim=1)


class VideoFolderDataset(Dataset):
    """Read clips from ``split/class_name/video`` and return C,F,H,W tensors."""

    def __init__(self, root, classes, frames=16, image_size=112):
        self.root = Path(root)
        print(f"Loading video dataset from {self.root}")
        self.classes = list(classes)
        self.class_to_idx = {name: index for index, name in enumerate(self.classes)}
        self.frames = frames
        self.image_size = image_size
        self.samples = []
        for class_name, label in self.class_to_idx.items():
            class_dir = self.root / class_name
            if class_dir.is_dir():
                self.samples.extend((p, label) for p in sorted(class_dir.rglob("*"))
                                    if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS)
        if not self.samples:
            raise RuntimeError(f"No supported video files found under {self.root}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        path, label = self.samples[index]
        return load_video_clip(path, self.frames, self.image_size), label


def class_names(split_dir):
    return sorted(path.name for path in Path(split_dir).iterdir() if path.is_dir())
