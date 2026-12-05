
from pathlib import Path
from PIL import Image
import imagehash

ROOT = Path(__file__).resolve().parent
DATASET = ROOT / "dataset" / "validator_split"

CLASSES = ["maize_leaf", "cotton_leaf", "invalid"]
EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

def load_hashes(folder):
    result = {}
    for path in folder.rglob("*"):
        if path.is_file() and path.suffix.lower() in EXTENSIONS:
            try:
                with Image.open(path) as img:
                    result[path] = imagehash.phash(img.convert("RGB"))
            except Exception:
                pass
    return result

for class_name in CLASSES:
    print(f"\n========== {class_name.upper()} ==========")

    train = load_hashes(DATASET / "train" / class_name)

    for split in ["validation", "test"]:
        other = load_hashes(DATASET / split / class_name)

        exact_files = set()
        similar_files = set()

        for other_path, other_hash in other.items():
            for train_hash in train.values():
                distance = other_hash - train_hash

                if distance == 0:
                    exact_files.add(other_path)
                    break
                elif distance <= 4:
                    similar_files.add(other_path)

        similar_files -= exact_files

        print(f"{split.upper()}:")
        print("Total images:", len(other))
        print("Unique exact-matched images:", len(exact_files))
        print("Unique possibly similar images:", len(similar_files))
        print("Unmatched images:", len(other) - len(exact_files) - len(similar_files))

print("\nCheck completed. No images were changed.")
