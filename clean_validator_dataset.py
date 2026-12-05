
from pathlib import Path
from PIL import Image
import imagehash
import numpy as np
import shutil

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "dataset" / "validator_split"
OUTPUT = ROOT / "dataset" / "validator_split_clean"

CLASSES = ["maize_leaf", "cotton_leaf", "invalid"]
EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

if OUTPUT.exists() and any(OUTPUT.iterdir()):
    raise FileExistsError(
        f"{OUTPUT} already contains files. "
        "Rename it before running this script again."
    )


def load_hashes(folder):
    paths = []
    bits = []

    for path in folder.rglob("*"):
        if path.is_file() and path.suffix.lower() in EXTENSIONS:
            try:
                with Image.open(path) as img:
                    h = imagehash.phash(img.convert("RGB")).hash.flatten().astype(np.uint8)
                    paths.append(path)
                    bits.append(h)
            except Exception as error:
                print("Could not read:", path, error)

    matrix = np.stack(bits, axis=0) if bits else np.empty((0, 64), dtype=np.uint8)
    return paths, matrix


def copy_file(source_path, source_root, destination_root):
    relative_path = source_path.relative_to(source_root)
    destination = destination_root / relative_path
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source_path, destination)


total_removed = 0

for class_name in CLASSES:
    print(f"\n========== {class_name.upper()} ==========")

    train_folder = SOURCE / "train" / class_name
    train_paths, train_matrix = load_hashes(train_folder)

    # Copy all training images unchanged
    train_output = OUTPUT / "train" / class_name

    for path in train_paths:
        copy_file(path, train_folder, train_output)

    print("Training images copied:", len(train_paths))

    for split in ["validation", "test"]:
        split_folder = SOURCE / split / class_name
        split_paths, split_matrix = load_hashes(split_folder)

        kept = 0
        removed = 0

        if len(split_paths) > 0 and len(train_paths) > 0:
            # Vectorized Hamming distance across 64-bit phashes
            dists = np.count_nonzero(
                split_matrix[:, None, :] != train_matrix[None, :, :],
                axis=2
            )
            has_match_arr = (dists <= 4).any(axis=1)
        else:
            has_match_arr = np.zeros(len(split_paths), dtype=bool)

        for path, has_match in zip(split_paths, has_match_arr):
            if has_match:
                removed += 1
            else:
                copy_file(
                    path,
                    split_folder,
                    OUTPUT / split / class_name
                )
                kept += 1

        total_removed += removed

        print(
            f"{split}: kept {kept}, excluded {removed}"
        )

print("\n========== CLEANING COMPLETED ==========")
print("Total images excluded:", total_removed)

for split in ["train", "validation", "test"]:
    print(f"\n{split.upper()}")

    for class_name in CLASSES:
        folder = OUTPUT / split / class_name
        count = sum(
            1 for p in folder.rglob("*")
            if p.is_file() and p.suffix.lower() in EXTENSIONS
        ) if folder.exists() else 0

        print(f"{class_name}: {count}")

print("\nClean dataset saved at:", OUTPUT)
print("Original dataset has not been changed.")
