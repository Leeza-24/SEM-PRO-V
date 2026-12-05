
from pathlib import Path
from PIL import Image
import imagehash
import shutil

ROOT = Path(__file__).resolve().parent

TRAIN_FOLDER = ROOT / "dataset" / "cotton"

VAL_FOLDER = (
    ROOT / "dataset" / "validation" /
    "cotton_leaf" / "Cotton_Original_Dataset"
)

OUTPUT_FOLDER = (
    ROOT / "dataset" / "validation" / "cotton_leaf_unmatched"
)

EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

print("Loading cotton training images...")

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
print("Checking cotton validation images...")

exact_matches = 0
similar_matches = 0
copied = 0

for path in VAL_FOLDER.rglob("*"):
    if not path.is_file() or path.suffix.lower() not in EXTENSIONS:
        continue

    try:
        with Image.open(path) as img:
            val_hash = imagehash.phash(img.convert("RGB"))

        distances = [
            val_hash - train_hash for train_hash in train_hashes
        ]

        if any(distance == 0 for distance in distances):
            exact_matches += 1
            continue

        if any(distance <= 4 for distance in distances):
            similar_matches += 1
            continue

        relative_path = path.relative_to(VAL_FOLDER)
        destination = OUTPUT_FOLDER / relative_path
        destination.parent.mkdir(parents=True, exist_ok=True)

        shutil.copy2(path, destination)
        copied += 1

    except Exception as error:
        print("Skipped:", path, error)

print("\n========== COMPLETED ==========")
print("Exact matches:", exact_matches)
print("Possible similar matches:", similar_matches)
print("Unmatched images copied:", copied)
print("New folder:", OUTPUT_FOLDER)
