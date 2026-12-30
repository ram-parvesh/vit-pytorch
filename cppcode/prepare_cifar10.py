"""Convert the project's torchvision CIFAR-10 dataset into compact C++ records."""
from pathlib import Path

from torchvision.datasets import CIFAR10


HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parent
OUTPUT_DIR = HERE / "data"


def write_split(dataset: CIFAR10, output_path: Path) -> None:
    with output_path.open("wb") as output:
        for image, label in zip(dataset.data, dataset.targets):
            output.write(bytes([label]))
            output.write(image.transpose(2, 0, 1).tobytes())
    print(f"Wrote {len(dataset)} records to {output_path}")


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    train_set = CIFAR10(root=PROJECT_ROOT / "data", train=True, download=True)
    test_set = CIFAR10(root=PROJECT_ROOT / "data", train=False, download=True)
    write_split(train_set, OUTPUT_DIR / "cifar10_train.bin")
    write_split(test_set, OUTPUT_DIR / "cifar10_test.bin")


if __name__ == "__main__":
    main()
