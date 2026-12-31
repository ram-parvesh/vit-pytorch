"""Evaluate a saved vit_5d checkpoint on CIFAR-10 or an ImageFolder split."""

import argparse
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import transforms as T
from torchvision.datasets import CIFAR10, ImageFolder
from accelerate import Accelerator

from vit_5d import ViT


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', choices=('imagefolder', 'cifar10'), default='imagefolder')
    parser.add_argument('--data-dir', type=Path, required=True,
                        help='ImageFolder dataset directory, or CIFAR-10 cache directory.')
    parser.add_argument('--checkpoint', type=Path, default=Path(__file__).with_name('vit_5d.pth'))
    parser.add_argument('--split', default='test',
                        help='ImageFolder split directory (default: test, then val if present).')
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--workers', type=int, default=4)
    return parser.parse_args()


def main():
    args = parse_args()
    if not args.checkpoint.is_file():
        raise FileNotFoundError(f'Checkpoint not found: {args.checkpoint}')

    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    if 'model' not in checkpoint:
        raise ValueError(f'Checkpoint does not contain model weights: {args.checkpoint}')
    image_size = checkpoint['image_size']
    patch_size = checkpoint['patch_size']
    num_classes = checkpoint['num_classes']
    eval_transform = T.Compose([
        T.Resize((image_size, image_size)), T.ToTensor(),
        T.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    ])

    if args.dataset == 'cifar10':
        eval_transform = T.Compose([
            T.Resize((image_size, image_size)), T.ToTensor(),
            T.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
        ])
        dataset = CIFAR10(args.data_dir, train=False, download=True, transform=eval_transform)
    else:
        split_dir = args.data_dir / args.split
        if not split_dir.is_dir() and args.split == 'test' and (args.data_dir / 'val').is_dir():
            split_dir = args.data_dir / 'val'
        if not split_dir.is_dir():
            split_dir = args.data_dir
        dataset = ImageFolder(split_dir, transform=eval_transform)
        expected_mapping = checkpoint.get('class_to_idx')
        if expected_mapping is not None and dataset.class_to_idx != expected_mapping:
            raise ValueError(
                'Dataset class folders do not match the checkpoint class mapping. '
                f'Checkpoint: {expected_mapping}; dataset: {dataset.class_to_idx}'
            )
        if len(dataset.classes) != num_classes:
            raise ValueError(f'Checkpoint has {num_classes} classes, dataset has {len(dataset.classes)}.')

    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False,
                        num_workers=args.workers, pin_memory=torch.cuda.is_available())
    model = ViT(image_size=image_size, patch_size=patch_size, num_classes=num_classes,
                dim=256, depth=6, heads=8, dim_head=32, mlp_dim=512,
                dropout=0.1, emb_dropout=0.1)
    model.load_state_dict(checkpoint['model'])

    accelerator = Accelerator()
    if accelerator.device.type == 'cuda':
        accelerator.print(f'Inference device: GPU ({torch.cuda.get_device_name(accelerator.device)})')
    else:
        accelerator.print('Inference device: CPU')
    model, loader = accelerator.prepare(model, loader)
    model.eval()
    loss_sum = torch.zeros((), device=accelerator.device)
    correct = torch.zeros((), device=accelerator.device)
    count = torch.zeros((), device=accelerator.device)
    with torch.no_grad():
        for images, labels in loader:
            logits = model(images)
            loss_sum += F.cross_entropy(logits, labels, reduction='sum')
            correct += (logits.argmax(dim=1) == labels).sum()
            count += labels.numel()

    metrics = accelerator.reduce(torch.stack((loss_sum, correct, count)), reduction='sum')
    accelerator.print(
        f'Test samples: {int(metrics[2])}, loss: {float(metrics[0] / metrics[2]):.4f}, '
        f'accuracy: {float(metrics[1] / metrics[2]):.4%}'
    )


if __name__ == '__main__':
    main()
