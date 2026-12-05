
from pathlib import Path
from PIL import Image
import imagehash

ROOT = Path(__file__).resolve().parent

PAIRS = {
    "MAIZE": (
        ROOT / "dataset/maize",
        ROOT / "dataset/validation/maize_leaf",
    ),
    "COTTON": (
        ROOT / "dataset/cotton",
        ROOT / "dataset/validation/cotton_leaf",
    ),
}

EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

def get_hashes(folder):
    hashes = {}

    for path in folder.rglob("*"):
        if path.is_file() and path.suffix.lower() in EXTENSIONS:
            try:
                with Image.open(path) as img:
                    hashes[path] = imagehash.phash(img.convert("RGB"))
            except Exception:
                pass

    return hashes

for crop, (train_folder, val_folder) in PAIRS.items():
    print(f"\n========== {crop} DUPLICATE CHECK ==========")

    train_hashes = get_hashes(train_folder)
    val_hashes = get_hashes(val_folder)

    print("Training images:", len(train_hashes))
    print("Validation images:", len(val_hashes))

    exact_matches = []
    similar_matches = []

    for val_path, val_hash in val_hashes.items():
        for train_path, train_hash in train_hashes.items():
            distance = val_hash - train_hash

            if distance == 0:
                exact_matches.append((val_path, train_path))
            elif distance <= 4:
                similar_matches.append((val_path, train_path, distance))

    print("Exact/perceptual matches:", len(exact_matches))
    print("Possible similar images:", len(similar_matches))

    report = ROOT / f"{crop.lower()}_duplicate_report.txt"

    with open(report, "w", encoding="utf-8") as file:
        file.write(f"{crop} DUPLICATE REPORT\n\n")

        for val, train in exact_matches:
            file.write(f"MATCH:\nValidation: {val}\nTraining: {train}\n\n")

        for val, train, distance in similar_matches:
            file.write(
                f"POSSIBLE MATCH (distance {distance}):\n"
                f"Validation: {val}\nTraining: {train}\n\n"
            )

    print("Report saved:", report)

print("\n========== CHECK COMPLETE ==========")
