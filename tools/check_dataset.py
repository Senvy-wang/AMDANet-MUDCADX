#!/usr/bin/env python3
import argparse
from pathlib import Path
from typing import List, Set, Tuple

import cv2
import numpy as np


def read_split(path: Path) -> List[str]:
    if not path.is_file():
        raise FileNotFoundError(f"Split file not found: {path}")
    with path.open("r", encoding="utf-8") as file:
        return [line.strip() for line in file if line.strip()]


def load_image(path: Path, flag: int) -> np.ndarray:
    image = cv2.imread(str(path), flag)
    if image is None:
        raise RuntimeError(f"Cannot read image: {path}")
    return image


def parse_ids(text: str) -> Set[int]:
    if not text.strip():
        return set()
    return {int(item.strip()) for item in text.split(",") if item.strip()}


def check_split(
    dataset_root: Path,
    split_name: str,
    rgb_folder: str,
    x_folder: str,
    label_folder: str,
    rgb_ext: str,
    x_ext: str,
    label_ext: str,
    expected_label_ids: Set[int],
    scan_limit: int,
) -> Tuple[int, Set[int]]:
    names = read_split(dataset_root / f"{split_name}.txt")
    observed_ids: Set[int] = set()
    errors: List[str] = []

    for index, name in enumerate(names):
        rgb_path = dataset_root / rgb_folder / f"{name}{rgb_ext}"
        x_path = dataset_root / x_folder / f"{name}{x_ext}"
        label_path = dataset_root / label_folder / f"{name}{label_ext}"

        missing = [
            str(path)
            for path in (rgb_path, x_path, label_path)
            if not path.is_file()
        ]
        if missing:
            errors.append(f"{name}: missing {', '.join(missing)}")
            continue

        rgb = load_image(rgb_path, cv2.IMREAD_COLOR)
        modal_x = load_image(x_path, cv2.IMREAD_UNCHANGED)
        label = load_image(label_path, cv2.IMREAD_GRAYSCALE)

        if rgb.shape[:2] != modal_x.shape[:2] or rgb.shape[:2] != label.shape[:2]:
            errors.append(
                f"{name}: size mismatch RGB={rgb.shape[:2]}, "
                f"X={modal_x.shape[:2]}, label={label.shape[:2]}"
            )

        if scan_limit <= 0 or index < scan_limit:
            observed_ids.update(int(value) for value in np.unique(label))

    if errors:
        preview = "\n".join(f"  - {error}" for error in errors[:20])
        suffix = "" if len(errors) <= 20 else f"\n  ... {len(errors) - 20} more"
        raise RuntimeError(
            f"Dataset check failed for split '{split_name}':\n{preview}{suffix}"
        )

    unknown_ids = observed_ids - expected_label_ids if expected_label_ids else set()
    if unknown_ids:
        raise RuntimeError(
            f"Split '{split_name}' contains unexpected label IDs: "
            f"{sorted(unknown_ids)}"
        )

    return len(names), observed_ids


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Check RGB, infrared, label, and split-file consistency."
    )
    parser.add_argument("--dataset_root", default="./datasets/MUDCAD_X")
    parser.add_argument("--rgb_folder", default="Visible")
    parser.add_argument("--x_folder", default="LWIR")
    parser.add_argument("--label_folder", default="labels")
    parser.add_argument("--rgb_ext", default=".png")
    parser.add_argument("--x_ext", default=".png")
    parser.add_argument("--label_ext", default=".png")
    parser.add_argument(
        "--splits",
        nargs="+",
        default=["train", "val", "test"],
        help="Split files to check without the .txt suffix.",
    )
    parser.add_argument(
        "--expected_label_ids",
        default="0,20,65,74,99,120,135,149,151,156,201,202,255",
        help="Comma-separated raw label IDs. Use an empty string to skip this check.",
    )
    parser.add_argument(
        "--scan_limit",
        type=int,
        default=0,
        help="Maximum labels to scan per split; 0 checks every label.",
    )
    args = parser.parse_args()

    dataset_root = Path(args.dataset_root).expanduser().resolve()
    expected_ids = parse_ids(args.expected_label_ids)

    print(f"Dataset root: {dataset_root}")
    total = 0
    all_ids: Set[int] = set()
    for split_name in args.splits:
        count, observed_ids = check_split(
            dataset_root=dataset_root,
            split_name=split_name,
            rgb_folder=args.rgb_folder,
            x_folder=args.x_folder,
            label_folder=args.label_folder,
            rgb_ext=args.rgb_ext,
            x_ext=args.x_ext,
            label_ext=args.label_ext,
            expected_label_ids=expected_ids,
            scan_limit=args.scan_limit,
        )
        total += count
        all_ids.update(observed_ids)
        print(
            f"{split_name}: {count} samples, "
            f"observed label IDs={sorted(observed_ids)}"
        )

    print(f"Dataset check passed. Split entries checked: {total}")
    print(f"All observed label IDs: {sorted(all_ids)}")


if __name__ == "__main__":
    main()
