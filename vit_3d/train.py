"""Train ViT3D on clips arranged as data/{train,val}/class_name/video."""

import argparse
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

if __package__:
    from .video_data import VideoFolderDataset, class_names
    from .vit_3d import ViT3D
else:  # Also support: python vit_3d/train.py
    from video_data import VideoFolderDataset, class_names
    from vit_3d import ViT3D


def evaluate(model, loader, device, amp):
    model.eval()
    loss_sum = correct = count = 0
    criterion = nn.CrossEntropyLoss()
    with torch.inference_mode():
        for clips, labels in loader:
            clips, labels = clips.to(device), labels.to(device)
            with torch.autocast(device_type=device.type, enabled=amp):
                logits = model(clips)
                loss = criterion(logits, labels)
            loss_sum += loss.item() * labels.size(0)
            correct += (logits.argmax(1) == labels).sum().item()
            count += labels.size(0)
    return loss_sum / count, correct / count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/ucf101"))
    parser.add_argument("--output", type=Path, default=Path("vit_3d/checkpoints/ucf101_vit3d.pt"))
    parser.add_argument("--resume-from", type=Path, default=None,
                        help="Checkpoint to resume from (auto-detects latest/best by default)")
    parser.add_argument("--no-resume", action="store_true",
                        help="Start from scratch even if a checkpoint exists")
    parser.add_argument("--log-dir", type=Path, default=Path("runs/vit3d"),
                        help="TensorBoard event directory")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--frames", type=int, default=16)
    parser.add_argument("--image-size", type=int, default=112)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    train_dir = args.data / "train"
    if not train_dir.is_dir():
        parser.error(
            f"Training split not found: {train_dir}. Download and extract UCF101, "
            "then prepare it with: python vit_3d/prepare_ucf101.py "
            "data/download data/ucf101"
        )
    classes = class_names(train_dir)
    if not classes:
        parser.error(f"No class folders found in {args.data / 'train'}")
    if not (args.data / "val").is_dir():
        parser.error(f"Validation folder is required: {args.data / 'val'}")
    train_ds = VideoFolderDataset(args.data / "train", classes, args.frames, args.image_size)
    val_ds = VideoFolderDataset(args.data / "val", classes, args.frames, args.image_size)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.workers, pin_memory=torch.cuda.is_available())
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                            num_workers=args.workers, pin_memory=torch.cuda.is_available())

    config = dict(image_size=args.image_size, patch_size=16, frame=args.frames,
                  frame_patch_size=4, num_classes=len(classes), dim=256, depth=4,
                  heads=4, mlp_dim=512, dropout=0.1, emb_dropout=0.1)
    model = ViT3D(**config).to("cuda" if torch.cuda.is_available() else "cpu")
    device = next(model.parameters()).device
    amp = device.type == "cuda"
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.05)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    best_accuracy = -1.0
    latest_path = args.output.with_name(f"{args.output.stem}_latest{args.output.suffix}")
    resume_path = args.resume_from
    if resume_path is None and not args.no_resume:
        if latest_path.is_file():
            resume_path = latest_path
        elif args.output.is_file():
            resume_path = args.output

    start_epoch = 1
    if resume_path is not None:
        if not resume_path.is_file():
            parser.error(f"Resume checkpoint not found: {resume_path}")
        checkpoint = torch.load(resume_path, map_location=device, weights_only=False)
        if checkpoint.get("config") != config or checkpoint.get("classes") != classes:
            parser.error(f"Checkpoint model or class configuration does not match: {resume_path}")
        model.load_state_dict(checkpoint["model"])
        best_accuracy = checkpoint.get("best_val_accuracy", -1.0)
        start_epoch = checkpoint.get("epoch", 0) + 1
        if "optimizer" in checkpoint:
            optimizer.load_state_dict(checkpoint["optimizer"])
            scheduler.load_state_dict(checkpoint["scheduler"])
            # --epochs is the desired total number of epochs, so allow the cosine
            # schedule to extend when training is resumed with a larger value.
            scheduler.T_max = args.epochs
            scaler.load_state_dict(checkpoint["scaler"])
            torch.set_rng_state(checkpoint["rng_state"].cpu())
            if torch.cuda.is_available() and checkpoint.get("cuda_rng_state") is not None:
                torch.cuda.set_rng_state_all([state.cpu() for state in checkpoint["cuda_rng_state"]])
            print(f"Resumed full training state from {resume_path} at epoch {start_epoch}")
        else:
            print(f"Resumed model weights from {resume_path} at epoch {start_epoch}; "
                  "optimizer state was not present and has been reset")

    writer = SummaryWriter(log_dir=str(args.log_dir))

    print(f"Device: {device}; classes: {len(classes)}; train clips: {len(train_ds)}; val clips: {len(val_ds)}")
    print(f"TensorBoard logs: {args.log_dir}")
    writer.add_text("run/config", f"{config}\n\nargs={vars(args)}", global_step=0)
    for epoch in range(start_epoch, args.epochs + 1):
        model.train()
        loss_sum = correct = count = 0
        for clips, labels in train_loader:
            clips, labels = clips.to(device), labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=amp):
                logits = model(clips)
                loss = criterion(logits, labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            loss_sum += loss.item() * labels.size(0)
            correct += (logits.argmax(1) == labels).sum().item()
            count += labels.size(0)
        val_loss, val_accuracy = evaluate(model, val_loader, device, amp)
        scheduler.step()
        train_loss = loss_sum / count
        train_accuracy = correct / count
        current_lr = optimizer.param_groups[0]["lr"]
        print(f"epoch {epoch:03d}/{args.epochs} train_loss={train_loss:.4f} "
              f"train_acc={train_accuracy:.4f} val_loss={val_loss:.4f} val_acc={val_accuracy:.4f}")
        writer.add_scalar("loss/train", train_loss, epoch)
        writer.add_scalar("loss/validation", val_loss, epoch)
        writer.add_scalar("accuracy/train", train_accuracy, epoch)
        writer.add_scalar("accuracy/validation", val_accuracy, epoch)
        writer.add_scalar("learning_rate", current_lr, epoch)
        writer.flush()
        if val_accuracy > best_accuracy:
            best_accuracy = val_accuracy
            args.output.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"model": model.state_dict(), "classes": classes, "config": config,
                        "best_val_accuracy": best_accuracy, "epoch": epoch}, args.output)
            print(f"saved best checkpoint: {args.output}")
        latest_path.parent.mkdir(parents=True, exist_ok=True)
        latest_checkpoint = {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "scaler": scaler.state_dict(),
            "classes": classes,
            "config": config,
            "best_val_accuracy": best_accuracy,
            "epoch": epoch,
            "rng_state": torch.get_rng_state(),
            "cuda_rng_state": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        }
        temporary_path = latest_path.with_suffix(latest_path.suffix + ".tmp")
        torch.save(latest_checkpoint, temporary_path)
        temporary_path.replace(latest_path)
        print(f"saved latest training state: {latest_path}")
    writer.close()


if __name__ == "__main__":
    main()
