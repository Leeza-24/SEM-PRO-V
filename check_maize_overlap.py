
from pathlib import Path
from PIL import Image
import imagehash

ROOT = Path(__file__).resolve().parent

train = ROOT / "dataset/maize"
validation = ROOT / "dataset/validation/maize_leaf"

def load_hashes(folder):
    result = {}

    for path in folder.rglob("*"):
        if path.suffix.lower() not in (".jpg", ".jpeg", ".png", ".bmp", ".webp"):
            continue
        try:
            with Image.open(path) as img:
                result[path] = imagehash.phash(img.convert("RGB"))
        except Exception:
            continue

    return result

train_hashes = load_hashes(train)
val_hashes = load_hashes(validation)

matched = set()
similar = set()

for val_path, val_hash in val_hashes.items():
    for train_hash in train_hashes.values():
        distance = val_hash - train_hash

        if distance == 0:
            matched.add(val_path)
            break
        elif distance <= 4:
            similar.add(val_path)

print("Total validation images:", len(val_hashes))
print("Unique exact/perceptual matches:", len(matched))
print("Unique possible similar images:", len(similar - matched))
print("Unique unmatched images:", len(val_hashes) - len(matched) - len(similar))
