"""Create train/val/test folders from the official UCF101 split 1 files."""

# Run from the repository root after downloading and extracting UCF101:
#   python vit_3d/prepare_ucf101.py data/download data/ucf101
# Reserve 20% of official training videos for validation instead of the default 10%:
#   python vit_3d/prepare_ucf101.py data/download data/ucf101 --val-fraction 0.2

import argparse
import os
import random
import shutil
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ucf_root", type=Path,
                        help="Directory containing the extracted UCF101 videos and split lists")
    parser.add_argument("output", type=Path, help="Output dataset directory")
    parser.add_argument("--val-fraction", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    root = args.ucf_root
    video_dirs = ([root] if root.is_dir() and root.name == "UCF-101" else
                  [path for path in root.rglob("UCF-101") if path.is_dir()] if root.is_dir() else [])
    list_dirs = ([path.parent for path in root.rglob("trainlist01.txt")
                  if (path.parent / "testlist01.txt").is_file()] if root.is_dir() else [])
    if not video_dirs or not list_dirs:
        parser.error(
            f"Could not find both the extracted UCF-101 video folder and split lists under {root}. "
            "Expected folders named UCF-101/ and ucfTrainTestlist/ containing "
            "trainlist01.txt and testlist01.txt. Check that both archives were extracted."
        )
    videos, lists = video_dirs[0], list_dirs[0]
    train_list, test_list = lists / "trainlist01.txt", lists / "testlist01.txt"
    if not 0 <= args.val_fraction < 1:
        parser.error("--val-fraction must be in [0, 1)")

    official_train = {}
    for line in train_list.read_text().splitlines():
        rel = line.split()[0]
        official_train.setdefault(Path(rel).parent.name, []).append(rel)
    official_test = [line.split()[0] for line in test_list.read_text().splitlines() if line.strip()]
    rng = random.Random(args.seed)

    def place(rel, split):
        src = videos / rel
        if not src.is_file():
            # The official lists and extracted archive differ in capitalization
            # for the HandstandPushups directory on some releases.
            listed_class = Path(rel).parent.name
            matching_dir = next((p for p in videos.iterdir()
                                 if p.is_dir() and p.name.casefold() == listed_class.casefold()), None)
            if matching_dir is not None:
                src = matching_dir / Path(rel).name
        if not src.is_file():
            raise FileNotFoundError(f"Listed video is missing: {src}")
        dst = args.output / split / Path(rel).parent.name / Path(rel).name
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.is_file():
            return
        try:
            # os.link works on Python 3.8; Path.hardlink_to was added later.
            os.link(str(src), str(dst))
        except OSError:
            shutil.copy2(src, dst)

    for class_name, paths in sorted(official_train.items()):
        rng.shuffle(paths)
        n_val = max(1, round(len(paths) * args.val_fraction)) if args.val_fraction else 0
        for rel in paths[n_val:]:
            place(rel, "train")
        for rel in paths[:n_val]:
            place(rel, "val")
    for rel in official_test:
        place(rel, "test")
    print(f"Prepared UCF101 split 1 at {args.output}")


if __name__ == "__main__":
    main()
