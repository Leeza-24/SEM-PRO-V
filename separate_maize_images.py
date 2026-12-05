
from pathlib import Path
from PIL import Image
import imagehash
import shutil

ROOT = Path(__file__).resolve().parent

TRAIN_FOLDER = ROOT / "dataset" / "maize"
VAL_FOLDER = ROOT / "dataset" / "validation" / "maize_leaf" / "data"

OUTPUT_FOLDER = (
    ROOT / "dataset" / "validation" / "maize_leaf_unmatched"
)

EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

print("Loading maize training images...")

train_hashes = []

for path in TRAIN_FOLDER.rglob("*"):
    if path.is_file() and path.suffix.lower() in EXTENSIONS:
        try:
            with Image.open(path) as img:
                train_hashes.append(
                    imagehash.phash(img.convert("RGB"))
                )
        except Exception:
            pass

print("Training images loaded:", len(train_hashes))
print("Checking validation images...")

copied = 0
matched = 0

for path in VAL_FOLDER.rglob("*"):
    if not path.is_file() or path.suffix.lower() not in EXTENSIONS:
        continue

    try:
        with Image.open(path) as img:
            val_hash = imagehash.phash(img.convert("RGB"))

        is_match = any(
            val_hash - train_hash == 0
            for train_hash in train_hashes
        )

        if is_match:
            matched += 1
            continue

        # Preserve the original class folder
        class_name = path.parent.name
        destination_folder = OUTPUT_FOLDER / class_name
        destination_folder.mkdir(parents=True, exist_ok=True)

        destination = destination_folder / path.name

        # Avoid overwriting files
        if destination.exists():
            destination = destination_folder / (
                path.stem + "_unmatched" + path.suffix
            )

        shutil.copy2(path, destination)
        copied += 1

    except Exception as error:
        print("Skipped:", path, error)

print("\n========== COMPLETED ==========")
print("Matching images skipped:", matched)
print("Unmatched images copied:", copied)
print("New folder:", OUTPUT_FOLDER)
