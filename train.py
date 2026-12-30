from pathlib import Path

import torch
import torch.nn.functional as F
import torchvision.transforms as T
from accelerate import Accelerator
from torch.utils.data import DataLoader
from torchvision.datasets import CIFAR10

from vit_pytorch.vit import ViT


BATCH_SIZE = 128
LEARNING_RATE = 3e-4
EPOCHS = 10
IMAGE_SIZE = 32
PATCH_SIZE = 4
CHECKPOINT_PATH = Path(__file__).resolve().parent / "vit_cifar10.pth"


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
    accelerator = Accelerator()
    accelerator.print(f"Training on: {accelerator.device}")

    transform = T.Compose([
        T.RandomCrop(IMAGE_SIZE, padding=4),
        T.RandomHorizontalFlip(),
        T.ToTensor(),
        T.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
    ])
    dataset = CIFAR10(
        root=Path(__file__).resolve().parent / "data",
        train=True,
        transform=transform,
        download=True,
    )
    dataloader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        pin_memory=accelerator.device.type == "cuda",
    )

    model = build_model()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)
    model, optimizer, dataloader = accelerator.prepare(model, optimizer, dataloader)

    for epoch in range(EPOCHS):
        model.train()
        loss_sum = torch.zeros((), device=accelerator.device)
        sample_count = torch.zeros((), device=accelerator.device)
        for step, (images, labels) in enumerate(dataloader, start=1):
            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = F.cross_entropy(logits, labels)
            accelerator.backward(loss)
            optimizer.step()

            batch_size = labels.size(0)
            loss_sum += loss.detach() * batch_size
            sample_count += batch_size
            if accelerator.is_main_process and step % 100 == 0:
                print(f"Epoch {epoch + 1}/{EPOCHS}, step {step}, loss {loss.item():.4f}")

        totals = torch.stack((loss_sum, sample_count))
        totals = accelerator.reduce(totals, reduction="sum")
        average_loss = (totals[0] / totals[1]).item()
        accelerator.print(f"Epoch {epoch + 1}/{EPOCHS} average loss: {average_loss:.4f}")

    accelerator.wait_for_everyone()
    if accelerator.is_main_process:
        accelerator.save(accelerator.unwrap_model(model).state_dict(), CHECKPOINT_PATH)
        print(f"Saved model to {CHECKPOINT_PATH}")


if __name__ == "__main__":
    main()
