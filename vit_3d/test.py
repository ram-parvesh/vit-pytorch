"""Evaluate a saved ViT3D checkpoint on data/test/class_name/video."""

import argparse
from collections import defaultdict
from pathlib import Path

import torch
from torch.utils.data import DataLoader

if __package__:
    from .video_data import VideoFolderDataset
    from .vit_3d import ViT3D
else:  # Also support: python vit_3d/test.py
    from video_data import VideoFolderDataset
    from vit_3d import ViT3D


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/ucf101"))
    parser.add_argument("--checkpoint", type=Path,
                        default=Path("vit_3d/checkpoints/ucf101_vit3d.pt"))
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if not args.checkpoint.is_file():
        parser.error(f"Checkpoint not found: {args.checkpoint}")
    test_dir = args.data / "test"
    if not test_dir.is_dir():
        parser.error(
            f"Test split not found: {test_dir}. Prepare the dataset first with: "
            "python vit_3d/prepare_ucf101.py data/download data/ucf101"
        )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    config, classes = checkpoint["config"], checkpoint["classes"]
    dataset = VideoFolderDataset(args.data / "test", classes,
                                 frames=config["frame"], image_size=config["image_size"])
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False,
                        num_workers=args.workers, pin_memory=device.type == "cuda")
    model = ViT3D(**config).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()

    correct_by_class = defaultdict(int)
    total_by_class = defaultdict(int)
    total_correct = total = 0
    with torch.inference_mode():
        for clips, labels in loader:
            predictions = model(clips.to(device)).argmax(dim=1).cpu()
            for target, prediction in zip(labels.tolist(), predictions.tolist()):
                total_by_class[target] += 1
                correct_by_class[target] += int(target == prediction)
                total += 1
                total_correct += int(target == prediction)
    print(f"Test clips: {total}; accuracy: {total_correct / total:.4f}")
    for index, name in enumerate(classes):
        n = total_by_class[index]
        if n:
            print(f"{name}: {correct_by_class[index]}/{n} ({correct_by_class[index] / n:.4f})")


if __name__ == "__main__":
    main()
