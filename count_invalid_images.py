
from pathlib import Path

ROOT = Path(__file__).resolve().parent
INVALID = ROOT / "dataset" / "validation" / "invalid"

EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

for folder in INVALID.rglob("*"):
    if folder.is_dir():
        count = sum(
            1 for file in folder.iterdir()
            if file.is_file() and file.suffix.lower() in EXTENSIONS
        )
        if count:
            print(f"{folder.relative_to(INVALID)}: {count}")

total = sum(
    1 for file in INVALID.rglob("*")
    if file.is_file() and file.suffix.lower() in EXTENSIONS
)

print("\nTotal invalid images:", total)
