
from pathlib import Path
from PIL import Image
import imagehash

ROOT = Path(__file__).resolve().parent
DATASET = ROOT / "dataset" / "validator_split_clean"

CLASSES = ["maize_leaf", "cotton_leaf", "invalid"]
EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

def get_hashes(folder):
    result = {}

    for path in folder.rglob("*"):
        if path.is_file() and path.suffix.lower() in EXTENSIONS:
            try:
                with Image.open(path) as img:
                    result[path] = imagehash.phash(img.convert("RGB"))
            except Exception:
                pass

    return result

total_exact = 0
total_similar = 0

for class_name in CLASSES:
    print(f"\n========== {class_name.upper()} ==========")

    train = get_hashes(DATASET / "train" / class_name)

    for split in ["validation", "test"]:
        other = get_hashes(DATASET / split / class_name)

        exact = set()
        similar = set()

        for path, current_hash in other.items():
            for train_hash in train.values():
                distance = current_hash - train_hash

                if distance == 0:
                    exact.add(path)
                    break
                elif distance <= 4:
                    similar.add(path)

        similar -= exact

        total_exact += len(exact)
        total_similar += len(similar)

        print(split.upper())
        print("Exact matches:", len(exact))
        print("Possible similar matches:", len(similar))

print("\n========== FINAL RESULTS ==========")
print("Total exact matches:", total_exact)
print("Total possible similar matches:", total_similar)
