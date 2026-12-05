
from pathlib import Path
import random
import shutil

ROOT = Path(__file__).resolve().parent
DATASET = ROOT / "dataset"

MAIZE = DATASET / "validation" / "maize_leaf_unmatched"
COTTON = DATASET / "validation" / "cotton_leaf_unmatched"
MAIZE_DISEASE = DATASET / "maize"
COTTON_DISEASE = DATASET / "cotton"

INVALID = DATASET / "validator" / "invalid"
PLANTVILLAGE = INVALID / "other_crop_leaves"
INTEL = INVALID / "non_leaf_scenery"
CIFAR10 = INVALID / "cifar10_objects"
SYNTHETIC = INVALID / "synthetic_negatives"

OUTPUT = DATASET / "validator_split"

EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
random.seed(42)

SPLITS = ("train", "validation", "test")


def get_images(folder):
    return [
        p for p in folder.rglob("*")
        if p.is_file() and p.suffix.lower() in EXTENSIONS
    ]


def copy_images(images, split, label, source_name):
    destination = OUTPUT / split / label
    destination.mkdir(parents=True, exist_ok=True)

    for index, image in enumerate(images):
        filename = (
            f"{source_name}_{index}_{image.name}"
        )
        shutil.copy2(image, destination / filename)


def split_regular_classes(source_root, label, prefix="", max_per_class=None):
    """Split images proportionally within each source class."""
    total = 0

    for class_folder in sorted(source_root.iterdir()):
        if not class_folder.is_dir():
            continue

        images = get_images(class_folder)
        random.shuffle(images)
        if max_per_class is not None:
            images = images[:max_per_class]

        n = len(images)
        train_end = int(n * 0.70)
        val_end = int(n * 0.85)

        groups = {
            "train": images[:train_end],
            "validation": images[train_end:val_end],
            "test": images[val_end:]
        }

        source_tag = f"{prefix}_{class_folder.name}" if prefix else class_folder.name
        for split, selected in groups.items():
            copy_images(
                selected, split, label, source_tag
            )

        total += n

    return total


# Check required source folders
required = [MAIZE, COTTON, MAIZE_DISEASE, COTTON_DISEASE, PLANTVILLAGE, INTEL]

for folder in required:
    if not folder.exists():
        raise FileNotFoundError(
            f"Required folder not found: {folder}"
        )

# Avoid accidentally mixing an old split with a new one
if OUTPUT.exists() and any(OUTPUT.iterdir()):
    raise FileExistsError(
        f"{OUTPUT} already contains files. "
        "Rename or remove that output folder before running again."
    )

print("Preparing maize leaf images...")
maize_count = split_regular_classes(MAIZE, "maize_leaf", prefix="unmatched")
maize_disease_count = split_regular_classes(
    MAIZE_DISEASE, "maize_leaf", prefix="disease", max_per_class=220
)

print("Preparing cotton leaf images...")
cotton_count = split_regular_classes(
    COTTON, "cotton_leaf", prefix="unmatched", max_per_class=180
)
cotton_disease_count = split_regular_classes(
    COTTON_DISEASE, "cotton_leaf", prefix="disease", max_per_class=150
)

print("Preparing other-crop leaf images...")
plant_count = split_regular_classes(
    PLANTVILLAGE, "invalid"
)

def split_presplit_sources(source_root, prefix):
    """Split sources that already have train_source/test_source folders."""
    if not source_root.exists():
        return 0

    total = 0

    for class_folder in sorted(source_root.iterdir()):
        if not class_folder.is_dir():
            continue

        train_source = class_folder / "train_source"
        test_source = class_folder / "test_source"

        train_images = get_images(train_source) if train_source.exists() else []
        test_images = get_images(test_source) if test_source.exists() else []

        random.shuffle(train_images)

        val_end = int(len(train_images) * 0.85)
        train_group = train_images[:val_end]
        validation_group = train_images[val_end:]

        copy_images(
            train_group, "train", "invalid",
            f"{prefix}_{class_folder.name}_train"
        )
        copy_images(
            validation_group, "validation", "invalid",
            f"{prefix}_{class_folder.name}_train"
        )
        copy_images(
            test_images, "test", "invalid",
            f"{prefix}_{class_folder.name}_test"
        )

        total += len(train_images) + len(test_images)

    return total


print("Preparing Intel scenery images...")
intel_count = split_presplit_sources(INTEL, "intel")

print("Preparing CIFAR-10 object images...")
cifar_count = split_presplit_sources(CIFAR10, "cifar10")

print("Preparing synthetic negative images...")
synth_count = split_presplit_sources(SYNTHETIC, "synth")

print("\n========== DATASET SPLIT COMPLETED ==========")
print("Maize leaf images (unmatched + disease):", maize_count + maize_disease_count)
print("Cotton leaf images (unmatched + disease):", cotton_count + cotton_disease_count)
print("Other-crop leaf images:", plant_count)
print("Intel scenery images:", intel_count)
print("CIFAR-10 object images:", cifar_count)
print("Synthetic negative images:", synth_count)
print(
    "Total images:",
    maize_count + maize_disease_count + cotton_count + cotton_disease_count
    + plant_count + intel_count + cifar_count + synth_count
)

for split in SPLITS:
    print(f"\n{split.upper()}")

    for label in ("maize_leaf", "cotton_leaf", "invalid"):
        folder = OUTPUT / split / label
        count = len(get_images(folder)) if folder.exists() else 0
        print(f"{label}: {count}")

print("\nSaved at:", OUTPUT)
