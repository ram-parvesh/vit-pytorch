from pathlib import Path

import torch
import torchvision.transforms as T
from torch.utils.data import DataLoader
from torchvision.datasets import CIFAR10

from vit_pytorch.vit import ViT


BATCH_SIZE = 128
IMAGE_SIZE = 32
PATCH_SIZE = 4
NUM_PREDICTIONS_TO_PRINT = 10
PROJECT_DIR = Path(__file__).resolve().parent
CHECKPOINT_PATH = PROJECT_DIR / "vit_cifar10.pth"


def build_model():
    return ViT(
        image_size=IMAGE_SIZE,
        patch_size=PATCH_SIZE,
        num_classes=10,
        dim=256,
        depth=4,
        heads=8,
        mlp_dim=512,
        dropout=0.1,
        emb_dropout=0.1,
    )


def main():
    if not CHECKPOINT_PATH.is_file():
        raise FileNotFoundError(
            f"Checkpoint not found: {CHECKPOINT_PATH}. Run `python train.py` first."
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Testing on: {device}")

    transform = T.Compose([
        T.ToTensor(),
        T.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
    ])
    dataset = CIFAR10(
        root=PROJECT_DIR / "data",
        train=False,
        transform=transform,
        download=True,
    )
    dataloader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        pin_memory=device.type == "cuda",
    )

    model = build_model().to(device)
    state_dict = torch.load(CHECKPOINT_PATH, map_location=device, weights_only=True)
    model.load_state_dict(state_dict)
    model.eval()

    correct = 0
    total = 0
    predictions_printed = 0
    with torch.inference_mode():
        for images, labels in dataloader:
            images = images.to(device, non_blocking=device.type == "cuda")
            labels = labels.to(device, non_blocking=device.type == "cuda")
            predictions = model(images).argmax(dim=1)

            correct += (predictions == labels).sum().item()
            total += labels.size(0)

            count = min(NUM_PREDICTIONS_TO_PRINT - predictions_printed, labels.size(0))
            for prediction, label in zip(predictions[:count], labels[:count]):
                print(
                    f"Predicted: {dataset.classes[prediction.item()]} | "
                    f"Actual: {dataset.classes[label.item()]}"
                )
                predictions_printed += 1

    print(f"Test accuracy: {correct / total:.2%} ({correct}/{total})")


if __name__ == "__main__":
    main()
