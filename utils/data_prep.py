"""Dataset downloading, preprocessing, augmentation, and stratified splitting for PlantVillage."""

from __future__ import annotations

import argparse
import csv
import json
import random
import shutil
from collections import Counter
from pathlib import Path
from typing import Callable

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def get_transforms(image_size: int = 224) -> tuple[transforms.Compose, transforms.Compose]:
    """Return (train_transform, eval_transform) with resizing, normalization, and augmentation."""
    train_tf = transforms.Compose(
        [
            transforms.RandomResizedCrop(image_size, scale=(0.8, 1.0)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.25),
            transforms.RandomRotation(degrees=25),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.15, hue=0.03),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )
    eval_tf = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )
    return train_tf, eval_tf


class ManifestImageDataset(Dataset):
    """PyTorch Dataset backed by a CSV manifest of (filepath, class_name, label, split)."""

    def __init__(
        self,
        records: list[tuple[str, int]],
        transform: Callable | None = None,
    ) -> None:
        self.records = records
        self.transform = transform

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        img_path, label = self.records[idx]
        with Image.open(img_path) as img:
            rgb = img.convert("RGB")
        if self.transform is not None:
            tensor = self.transform(rgb)
        else:
            tensor = transforms.ToTensor()(rgb)
        return tensor, label


def _count_images_in_dir(directory: Path) -> int:
    return sum(1 for p in directory.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)


def find_class_root(search_root: Path) -> Path:
    """Locate the directory whose direct children are class folders containing leaf images.

    Avoids double-counting nested duplicate directories (a known quirk in some PlantVillage zips).
    """
    candidates: list[tuple[int, int, Path]] = []
    for candidate in [search_root, *search_root.rglob("*")]:
        if not candidate.is_dir():
            continue
        subdirs = [d for d in candidate.iterdir() if d.is_dir()]
        if len(subdirs) < 2:
            continue
        class_dirs_with_imgs = 0
        total_imgs = 0
        for sd in subdirs:
            n_imgs = _count_images_in_dir(sd)
            if n_imgs > 0:
                class_dirs_with_imgs += 1
                total_imgs += n_imgs
        if class_dirs_with_imgs >= 2:
            candidates.append((class_dirs_with_imgs, total_imgs, candidate))

    if not candidates:
        raise FileNotFoundError(
            f"Could not find class subdirectories containing images under '{search_root}'."
        )

    # Prefer the directory with the most class folders, breaking ties by total image count.
    candidates.sort(key=lambda item: (item[0], item[1]), reverse=True)
    return candidates[0][2]


def download_plantvillage(
    dataset_slug: str = "emmarex/plantdisease",
    target_dir: str | Path = "data/raw",
) -> Path:
    """Download PlantVillage from Kaggle via kagglehub and return the class root directory."""
    import kagglehub

    downloaded_path = Path(kagglehub.dataset_download(dataset_slug))
    class_root = find_class_root(downloaded_path)

    # Mirror/link info into target_dir for transparency
    target = Path(target_dir)
    target.mkdir(parents=True, exist_ok=True)
    pointer_file = target / "dataset_source.json"
    pointer_file.write_text(
        json.dumps(
            {
                "dataset_slug": dataset_slug,
                "downloaded_path": str(downloaded_path),
                "class_root": str(class_root),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return class_root


def build_stratified_splits(
    class_root: str | Path,
    output_dir: str | Path = "data",
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> dict[str, object]:
    """Scan class_root, create stratified train/val/test splits, and save manifest + stats."""
    root = Path(class_root)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    class_dirs = sorted(
        [d for d in root.iterdir() if d.is_dir() and _count_images_in_dir(d) > 0],
        key=lambda p: p.name,
    )
    if not class_dirs:
        raise ValueError(f"No valid class image folders found in '{root}'.")

    class_names = [d.name for d in class_dirs]
    class_to_idx = {name: idx for idx, name in enumerate(class_names)}

    all_paths: list[str] = []
    all_labels: list[int] = []
    per_class_counts: dict[str, int] = {}

    for cls_dir in class_dirs:
        imgs = sorted(
            [p for p in cls_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS]
        )
        per_class_counts[cls_dir.name] = len(imgs)
        idx = class_to_idx[cls_dir.name]
        for img_path in imgs:
            all_paths.append(str(img_path))
            all_labels.append(idx)

    rng = random.Random(seed)
    train_paths, val_paths, test_paths = [], [], []
    train_labels, val_labels, test_labels = [], [], []

    by_label: dict[int, list[str]] = {}
    for path, label in zip(all_paths, all_labels):
        by_label.setdefault(label, []).append(path)

    for label, paths in sorted(by_label.items()):
        shuffled = list(paths)
        rng.shuffle(shuffled)
        n_total = len(shuffled)
        n_val = max(1, int(round(n_total * val_ratio)))
        n_test = max(1, int(round(n_total * test_ratio)))
        if n_val + n_test >= n_total:
            n_val = max(1, n_total // 5)
            n_test = max(1, n_total // 5)
        n_train = n_total - n_val - n_test

        t_slice = shuffled[:n_train]
        v_slice = shuffled[n_train : n_train + n_val]
        e_slice = shuffled[n_train + n_val :]

        train_paths.extend(t_slice)
        train_labels.extend([label] * len(t_slice))
        val_paths.extend(v_slice)
        val_labels.extend([label] * len(v_slice))
        test_paths.extend(e_slice)
        test_labels.extend([label] * len(e_slice))

    manifest_path = out_dir / "splits_manifest.csv"
    with manifest_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["filepath", "class_name", "label", "split"])
        for split_name, paths, labels in (
            ("train", train_paths, train_labels),
            ("val", val_paths, val_labels),
            ("test", test_paths, test_labels),
        ):
            for path, label in zip(paths, labels):
                writer.writerow([path, class_names[label], label, split_name])

    summary = {
        "class_root": str(root),
        "num_classes": len(class_names),
        "class_names": class_names,
        "total_images": len(all_paths),
        "split_counts": {
            "train": len(train_paths),
            "val": len(val_paths),
            "test": len(test_paths),
        },
        "per_class_counts": per_class_counts,
        "seed": seed,
    }
    (out_dir / "dataset_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def export_sample_images(
    manifest_path: str | Path = "data/splits_manifest.csv",
    samples_dir: str | Path = "assets/samples",
    max_samples: int = 8,
) -> list[Path]:
    """Copy representative test-split leaf images into assets/samples/ for quick app demos."""
    samples_out = Path(samples_dir)
    samples_out.mkdir(parents=True, exist_ok=True)

    test_by_class: dict[str, list[str]] = {}
    with Path(manifest_path).open("r", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            if row["split"] == "test":
                test_by_class.setdefault(row["class_name"], []).append(row["filepath"])

    # Pick diverse classes (prioritize common diseased + healthy leaves)
    sorted_classes = sorted(test_by_class.keys())
    step = max(1, len(sorted_classes) // max_samples)
    chosen_classes = sorted_classes[::step][:max_samples]

    copied: list[Path] = []
    for cls_name in chosen_classes:
        src = Path(test_by_class[cls_name][0])
        dst = samples_out / f"{cls_name}{src.suffix.lower()}"
        shutil.copy2(src, dst)
        copied.append(dst)
    return copied


def create_dataloaders(
    manifest_path: str | Path = "data/splits_manifest.csv",
    image_size: int = 224,
    batch_size: int = 32,
    num_workers: int = 2,
) -> tuple[dict[str, DataLoader], list[str], dict[str, int]]:
    """Load splits_manifest.csv and construct train/val/test PyTorch DataLoaders."""
    splits: dict[str, list[tuple[str, int]]] = {"train": [], "val": [], "test": []}
    label_to_name: dict[int, str] = {}

    with Path(manifest_path).open("r", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            label = int(row["label"])
            label_to_name[label] = row["class_name"]
            splits[row["split"]].append((row["filepath"], label))

    class_names = [label_to_name[i] for i in sorted(label_to_name)]
    train_tf, eval_tf = get_transforms(image_size=image_size)

    datasets = {
        "train": ManifestImageDataset(splits["train"], transform=train_tf),
        "val": ManifestImageDataset(splits["val"], transform=eval_tf),
        "test": ManifestImageDataset(splits["test"], transform=eval_tf),
    }

    pin_memory = torch.cuda.is_available()
    loaders = {
        split_name: DataLoader(
            ds,
            batch_size=batch_size,
            shuffle=(split_name == "train"),
            num_workers=num_workers,
            pin_memory=pin_memory,
            persistent_workers=(num_workers > 0),
        )
        for split_name, ds in datasets.items()
    }

    train_label_counts = Counter(label for _, label in splits["train"])
    split_counts = {k: len(v) for k, v in splits.items()}
    split_counts["min_train_class_count"] = min(train_label_counts.values())
    return loaders, class_names, split_counts


def preprocess_single_image(image: Image.Image, image_size: int = 224) -> torch.Tensor:
    """Preprocess a single PIL image into a (1, 3, H, W) tensor ready for inference."""
    _, eval_tf = get_transforms(image_size=image_size)
    return eval_tf(image.convert("RGB")).unsqueeze(0)


def main() -> None:
    parser = argparse.ArgumentParser(description="Download and prepare PlantVillage dataset.")
    parser.add_argument(
        "--dataset",
        default="emmarex/plantdisease",
        help="Kaggle dataset slug (e.g., emmarex/plantdisease or abdallahalidev/plantvillage-dataset).",
    )
    parser.add_argument("--local-dir", default=None, help="Use an already-downloaded local folder.")
    parser.add_argument("--output-dir", default="data", help="Where to save manifests and summaries.")
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--test-ratio", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.local_dir:
        class_root = find_class_root(Path(args.local_dir))
    else:
        class_root = download_plantvillage(dataset_slug=args.dataset)

    summary = build_stratified_splits(
        class_root=class_root,
        output_dir=args.output_dir,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        seed=args.seed,
    )
    samples = export_sample_images(
        manifest_path=Path(args.output_dir) / "splits_manifest.csv",
        samples_dir="assets/samples",
    )
    print(f"Prepared {summary['total_images']} images across {summary['num_classes']} classes.")
    print(f"Splits: {summary['split_counts']}")
    print(f"Exported {len(samples)} sample test images to assets/samples/.")


if __name__ == "__main__":
    main()
