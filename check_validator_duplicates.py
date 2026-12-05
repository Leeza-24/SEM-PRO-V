
from pathlib import Path
from PIL import Image
import imagehash

ROOT = Path(__file__).resolve().parent
DATASET = ROOT / "dataset" / "validator_split"

SPLITS = ["train", "validation", "test"]
CLASSES = ["maize_leaf", "cotton_leaf", "invalid"]
EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

def load_hashes(folder):
    hashes = {}

    for path in folder.rglob("*"):
        if not path.is_file() or path.suffix.lower() not in EXTENSIONS:
            continue

        try:
            with Image.open(path) as img:
                hashes[path] = imagehash.phash(img.convert("RGB"))
        except Exception:
            pass

    return hashes

print("Loading validator images...")

data = {}

for split in SPLITS:
    for class_name in CLASSES:
        folder = DATASET / split / class_name
        data[(split, class_name)] = load_hashes(folder)
        print(split, class_name, len(data[(split, class_name)]))

print("\nChecking duplicates across splits...")

exact_matches = []
similar_matches = []

for class_name in CLASSES:
    train = data[("train", class_name)]
    
    for split in ["validation", "test"]:
        other = data[(split, class_name)]

        for other_path, other_hash in other.items():
            for train_path, train_hash in train.items():
                distance = other_hash - train_hash

                if distance == 0:
                    exact_matches.append(
                        (class_name, split, other_path, train_path)
                    )
                    break

                elif distance <= 4:
                    similar_matches.append(
                        (class_name, split, other_path, train_path, distance)
                    )

print("\n========== RESULTS ==========")
print("Exact matches:", len(exact_matches))
print("Possible similar matches:", len(similar_matches))

report = ROOT / "validator_duplicate_report.txt"

with open(report, "w", encoding="utf-8") as file:
    file.write("VALIDATOR DUPLICATE REPORT\n\n")

    for item in exact_matches:
        file.write(f"EXACT MATCH: {item}\n")

    for item in similar_matches:
        file.write(f"POSSIBLE SIMILAR MATCH: {item}\n")

print("Report saved:", report)
