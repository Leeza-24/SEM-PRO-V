
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATASET = ROOT / "dataset" / "validator_split_clean"

splits = ["train", "validation", "test"]
classes = ["maize_leaf", "cotton_leaf", "invalid"]

grand_total = 0

for split in splits:
    print(f"\n========== {split.upper()} ==========")
    split_total = 0

    for class_name in classes:
        folder = DATASET / split / class_name
        count = sum(
            1 for file in folder.rglob("*")
            if file.is_file() and file.suffix.lower()
            in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
        )

        print(f"{class_name}: {count}")
        split_total += count

    print("Split total:", split_total)
    grand_total += split_total

print("\n========== GRAND TOTAL ==========")
print("Total images:", grand_total)
