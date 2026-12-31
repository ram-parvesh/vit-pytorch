"""Train vit_5d.ViT on CIFAR-10 or an ImageFolder dataset.

ImageFolder layout may be either ``DATA_DIR/class_name/image.jpg`` or
``DATA_DIR/train/class_name/...`` with an optional matching ``val/`` folder.
"""

import argparse
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from torchvision import transforms as T
from torchvision.datasets import CIFAR10, ImageFolder
from accelerate import Accelerator

from vit_5d import ViT


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', choices=('imagefolder', 'cifar10'), default='imagefolder')
    parser.add_argument('--data-dir', type=Path, required=True,
                        help='ImageFolder directory, or CIFAR-10 download/cache directory.')
    parser.add_argument('--image-size', type=int, default=128)
    parser.add_argument('--patch-size', type=int, default=16)
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--lr', type=float, default=3e-4)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--checkpoint', type=Path, default=Path(__file__).with_name('vit_5d.pth'))
    parser.add_argument('--log-dir', type=Path, default=Path('runs/vit5d'),
                        help='TensorBoard event directory.')
    return parser.parse_args()


def main():
    args = parse_args()
    if args.image_size % args.patch_size:
        raise ValueError('--image-size must be divisible by --patch-size')

    accelerator = Accelerator()
    if accelerator.device.type == 'cuda':
        accelerator.print(f'Training device: GPU ({torch.cuda.get_device_name(accelerator.device)})')
    else:
        accelerator.print('Training device: CPU')
    writer = (SummaryWriter(log_dir=str(args.log_dir))
              if accelerator.is_main_process else None)
    if writer is not None:
        writer.add_text('run/config', str(vars(args)), global_step=0)
        accelerator.print(f'TensorBoard logs: {args.log_dir}')
    size = args.image_size
    if args.dataset == 'cifar10':
        train_transform = T.Compose([
            T.Resize((size, size)), T.RandomHorizontalFlip(), T.ToTensor(),
            T.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
        ])
        eval_transform = T.Compose([
            T.Resize((size, size)), T.ToTensor(),
            T.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
        ])
        train_data = CIFAR10(args.data_dir, train=True, download=True, transform=train_transform)
        val_data = CIFAR10(args.data_dir, train=False, download=True, transform=eval_transform)
        num_classes = 10
    else:
        train_root = args.data_dir / 'train' if (args.data_dir / 'train').is_dir() else args.data_dir
        val_root = args.data_dir / 'val'
        train_transform = T.Compose([
            T.Resize((size, size)), T.RandomHorizontalFlip(), T.ToTensor(),
            T.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
        ])
        eval_transform = T.Compose([
            T.Resize((size, size)), T.ToTensor(),
            T.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
        ])
        train_data = ImageFolder(train_root, transform=train_transform)
        val_data = ImageFolder(val_root, transform=eval_transform) if val_root.is_dir() else None
        if val_data is not None and val_data.class_to_idx != train_data.class_to_idx:
            raise ValueError('Train and val folders must contain the same class subfolders.')
        num_classes = len(train_data.classes)

    train_loader = DataLoader(train_data, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.workers, pin_memory=torch.cuda.is_available())
    val_loader = (DataLoader(val_data, batch_size=args.batch_size, shuffle=False,
                             num_workers=args.workers, pin_memory=torch.cuda.is_available())
                  if val_data is not None else None)
    model = ViT(image_size=size, patch_size=args.patch_size, num_classes=num_classes,
                dim=256, depth=6, heads=8, dim_head=32, mlp_dim=512,
                dropout=0.1, emb_dropout=0.1)
    total_params = sum(parameter.numel() for parameter in model.parameters())
    trainable_params = sum(parameter.numel() for parameter in model.parameters()
                           if parameter.requires_grad)
    accelerator.print(
        f'Model: ViT | image_size={size} | patch_size={args.patch_size} | '
        f'classes={num_classes} | parameters={total_params:,} '
        f'(trainable={trainable_params:,})'
    )
    accelerator.print(model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.05)
    if val_loader is None:
        model, optimizer, train_loader = accelerator.prepare(model, optimizer, train_loader)
    else:
        model, optimizer, train_loader, val_loader = accelerator.prepare(
            model, optimizer, train_loader, val_loader)

    best_accuracy = -1.0
    for epoch in range(args.epochs):
        model.train()
        loss_total = torch.zeros((), device=accelerator.device)
        seen = torch.zeros((), device=accelerator.device)
        for images, labels in train_loader:
            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = F.cross_entropy(logits, labels)
            accelerator.backward(loss)
            optimizer.step()
            loss_total += loss.detach() * labels.size(0)
            seen += labels.size(0)
        totals = accelerator.reduce(torch.stack((loss_total, seen)), reduction='sum')
        train_loss = float(totals[0] / totals[1])
        message = f'Epoch {epoch + 1}/{args.epochs}: train loss {train_loss:.4f}'

        accuracy = -1.0
        if val_loader is not None:
            model.eval()
            correct = torch.zeros((), device=accelerator.device)
            count = torch.zeros((), device=accelerator.device)
            with torch.no_grad():
                for images, labels in val_loader:
                    predictions = model(images).argmax(dim=1)
                    correct += (predictions == labels).sum()
                    count += labels.numel()
            metrics = accelerator.reduce(torch.stack((correct, count)), reduction='sum')
            accuracy = float(metrics[0] / metrics[1])
            message += f', val accuracy {accuracy:.4%}'
        accelerator.print(message)

        if writer is not None:
            writer.add_scalar('loss/train', train_loss, epoch + 1)
            if val_loader is not None:
                writer.add_scalar('accuracy/validation', accuracy, epoch + 1)
            writer.add_scalar('learning_rate', optimizer.param_groups[0]['lr'], epoch + 1)
            writer.flush()

        score = accuracy if val_loader is not None else -float(totals[0] / totals[1])
        if score > best_accuracy:
            best_accuracy = score
            accelerator.wait_for_everyone()
            if accelerator.is_main_process:
                args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
                torch.save({
                    'model': accelerator.unwrap_model(model).state_dict(),
                    'num_classes': num_classes,
                    'image_size': size,
                    'patch_size': args.patch_size,
                    'class_to_idx': getattr(train_data, 'class_to_idx', None),
                    'epoch': epoch + 1,
                }, args.checkpoint)
                accelerator.print(f'Saved checkpoint: {args.checkpoint}')
            accelerator.wait_for_everyone()

    if writer is not None:
        writer.close()


if __name__ == '__main__':
    main()
