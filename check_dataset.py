"""Verify the selected PlantVillage color-image class folders."""

import argparse
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_DATA_DIR = (
    PROJECT_ROOT / "dataset" / "raw" / "PlantVillage-Dataset" / "raw" / "color"
)

EXPECTED_CLASSES = (
    "Pepper,_bell___Bacterial_spot",
    "Pepper,_bell___healthy",
    "Potato___Early_blight",
    "Potato___Late_blight",
    "Potato___healthy",
    "Tomato___Early_blight",
    "Tomato___Late_blight",
    "Tomato___healthy",
)

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}


def count_images(class_dir: Path) -> int:
    return sum(
        1
        for path in class_dir.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Inspect PlantVillage color-image folders and verify the eight selected classes."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=DEFAULT_DATA_DIR,
        help=(
            "Path to PlantVillage's raw/color folder "
            f"(default: {DEFAULT_DATA_DIR})"
        ),
    )
    args = parser.parse_args()
    data_dir = args.data_dir.expanduser()

    if not data_dir.is_dir():
        print(f"Color-image folder not found: {data_dir}", file=sys.stderr)
        print(
            "Download the dataset by following the Phase 1 instructions in README.md.",
            file=sys.stderr,
        )
        return 1

    class_dirs = sorted(
        (path for path in data_dir.iterdir() if path.is_dir()),
        key=lambda path: path.name.casefold(),
    )
    found_names = {path.name for path in class_dirs}

    print(f"Dataset folder: {data_dir.resolve()}")
    print(f"Class folders found: {len(class_dirs)}")
    for class_dir in class_dirs:
        print(f"  {class_dir.name}")

    print("\nSelected class image counts:")
    missing = []
    empty = []
    total_images = 0
    for class_name in EXPECTED_CLASSES:
        if class_name not in found_names:
            print(f"  MISSING  {class_name}")
            missing.append(class_name)
            continue

        image_count = count_images(data_dir / class_name)
        print(f"  {image_count:>6}  {class_name}")
        total_images += image_count
        if image_count == 0:
            empty.append(class_name)

    if missing or empty:
        if missing:
            print(f"\nMissing selected class folders: {len(missing)}", file=sys.stderr)
        if empty:
            print(
                f"Selected class folders with no recognized images: {len(empty)}",
                file=sys.stderr,
            )
        return 1

    print(f"\nAll {len(EXPECTED_CLASSES)} selected classes are present.")
    print(f"Total images in selected classes: {total_images}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
