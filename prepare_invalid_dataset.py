
import pickle
from pathlib import Path
import random
import shutil

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent

INVALID = ROOT / "dataset" / "validation" / "invalid"

PLANTVILLAGE = INVALID / "plantvillage dataset" / "color"
INTEL_TRAIN = INVALID / "seg_train" / "seg_train"
INTEL_TEST = INVALID / "seg_test" / "seg_test"
CIFAR_DIR = ROOT / "cifar-10-batches-py"

OUTPUT = ROOT / "dataset" / "validator" / "invalid"

EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
random.seed(42)
np.random.seed(42)


def get_images(folder):
    return [
        p for p in folder.iterdir()
        if p.is_file() and p.suffix.lower() in EXTENSIONS
    ]


def copy_sample(images, destination, limit):
    destination.mkdir(parents=True, exist_ok=True)
    shuffled = list(images)
    random.shuffle(shuffled)
    selected = shuffled[:limit]

    for image in selected:
        shutil.copy2(image, destination / image.name)

    return len(selected)


def generate_synthetic_negatives(destination_root, train_count=180, test_count=60):
    """Generate synthetic non-leaf images: charts/grids, text blocks, solids, gradients, noise."""
    rng = np.random.default_rng(42)
    total = train_count + test_count
    splits = [("train_source", train_count), ("test_source", test_count)]
    idx = 0

    for split_name, count in splits:
        out_dir = destination_root / "synthetic" / split_name
        out_dir.mkdir(parents=True, exist_ok=True)

        for _ in range(count):
            kind = idx % 5
            size = 224

            if kind == 0:
                # Solid / near-solid color
                color = rng.integers(0, 256, size=3, dtype=np.uint8)
                arr = np.broadcast_to(color, (size, size, 3)).copy()
                img = Image.fromarray(arr)
            elif kind == 1:
                # Smooth linear gradient
                c1 = rng.integers(0, 256, size=3).astype(np.float32)
                c2 = rng.integers(0, 256, size=3).astype(np.float32)
                t = np.linspace(0, 1, size, dtype=np.float32)[:, None, None]
                if idx % 2 == 0:
                    t = np.transpose(t, (1, 0, 2))
                arr = np.clip((1 - t) * c1 + t * c2, 0, 255).astype(np.uint8)
                arr = np.broadcast_to(arr, (size, size, 3)).copy()
                img = Image.fromarray(arr)
            elif kind == 2:
                # Random noise / textured static
                arr = rng.integers(0, 256, size=(size, size, 3), dtype=np.uint8)
                img = Image.fromarray(arr)
            elif kind == 3:
                # Chart / confusion matrix / plot-like graphic on light background
                bg = tuple(int(v) for v in rng.integers(230, 256, size=3))
                img = Image.new("RGB", (size, size), bg)
                draw = ImageDraw.Draw(img)
                # Axes
                draw.line([(28, 20), (28, 196), (204, 196)], fill=(40, 40, 40), width=2)
                # Colored bars / matrix cells / lines
                if idx % 2 == 0:
                    cols = int(rng.integers(3, 8))
                    cell = 150 // cols
                    for r in range(cols):
                        for c in range(cols):
                            shade = tuple(int(v) for v in rng.integers(20, 235, size=3))
                            x0 = 36 + c * cell
                            y0 = 30 + r * cell
                            draw.rectangle([x0, y0, x0 + cell - 2, y0 + cell - 2], fill=shade)
                else:
                    pts = [(28 + k * 25, int(rng.integers(35, 190))) for k in range(8)]
                    draw.line(pts, fill=(30, 100, 200), width=3)
            else:
                # Document / UI screenshot-like layout (rectangles and lines)
                bg = tuple(int(v) for v in rng.integers(235, 256, size=3))
                img = Image.new("RGB", (size, size), bg)
                draw = ImageDraw.Draw(img)
                for y in range(16, 208, 22):
                    w = int(rng.integers(60, 190))
                    tone = tuple(int(v) for v in rng.integers(30, 180, size=3))
                    draw.rectangle([18, y, 18 + w, y + 10], fill=tone)

            img.save(out_dir / f"synth_{idx:04d}.png")
            idx += 1

    return total


def prepare_cifar10_objects(destination_root, train_per_class=90, test_per_class=30):
    """Sample diverse everyday non-leaf objects from CIFAR-10 train and test batches."""
    if not CIFAR_DIR.exists():
        print("CIFAR-10 folder not found, skipping:", CIFAR_DIR)
        return 0

    with open(CIFAR_DIR / "batches.meta", "rb") as f:
        label_names = [
            name.decode("utf-8")
            for name in pickle.load(f, encoding="bytes")[b"label_names"]
        ]

    def export_batches(batch_names, split_name, per_class):
        by_class = {i: [] for i in range(len(label_names))}
        for bname in batch_names:
            with open(CIFAR_DIR / bname, "rb") as f:
                batch = pickle.load(f, encoding="bytes")
            for img_data, lbl in zip(batch[b"data"], batch[b"labels"]):
                by_class[int(lbl)].append(img_data)

        copied = 0
        for lbl, items in by_class.items():
            cname = label_names[lbl]
            out_dir = destination_root / cname / split_name
            out_dir.mkdir(parents=True, exist_ok=True)
            indices = list(range(len(items)))
            random.shuffle(indices)
            for idx in indices[:per_class]:
                arr = items[idx].reshape(3, 32, 32).transpose(1, 2, 0)
                Image.fromarray(arr).save(out_dir / f"{cname}_{split_name}_{idx}.jpg")
                copied += 1
        return copied

    train_copied = export_batches(
        [f"data_batch_{i}" for i in range(1, 6)],
        "train_source",
        train_per_class
    )
    test_copied = export_batches(["test_batch"], "test_source", test_per_class)
    return train_copied + test_copied


if OUTPUT.exists():
    shutil.rmtree(OUTPUT)
OUTPUT.mkdir(parents=True, exist_ok=True)

# 1. Other-crop leaf images: 25 per PlantVillage class
print("Preparing other-crop leaf images...")

plant_total = 0

for class_folder in sorted(PLANTVILLAGE.iterdir()):
    if not class_folder.is_dir():
        continue

    images = get_images(class_folder)
    copied = copy_sample(
        images,
        OUTPUT / "other_crop_leaves" / class_folder.name,
        25
    )

    plant_total += copied
    print(class_folder.name, ":", copied)


# 2. Non-leaf scenery: 160 per Intel class (120 train + 40 test)
print("\nPreparing non-leaf scenery images...")

intel_total = 0

for class_folder in sorted(INTEL_TRAIN.iterdir()):
    if not class_folder.is_dir():
        continue

    train_images = get_images(class_folder)
    test_folder = INTEL_TEST / class_folder.name

    test_images = (
        get_images(test_folder)
        if test_folder.exists()
        else []
    )

    train_count = min(120, len(train_images))
    test_count = min(40, len(test_images))

    train_copied = copy_sample(
        train_images,
        OUTPUT / "non_leaf_scenery" / class_folder.name / "train_source",
        train_count
    )

    test_copied = copy_sample(
        test_images,
        OUTPUT / "non_leaf_scenery" / class_folder.name / "test_source",
        test_count
    )

    total = train_copied + test_copied
    intel_total += total

    print(class_folder.name, ":", total)


# 3. CIFAR-10 everyday object images (animals, vehicles, etc.)
print("\nPreparing CIFAR-10 object images...")
cifar_total = prepare_cifar10_objects(OUTPUT / "cifar10_objects")
print("CIFAR-10 object images:", cifar_total)

# 4. Synthetic non-leaf images (charts, UI blocks, solids, gradients, noise)
print("\nPreparing synthetic negative images...")
synth_total = generate_synthetic_negatives(OUTPUT / "synthetic_negatives")
print("Synthetic negative images:", synth_total)


print("\n========== COMPLETED ==========")
print("Other-crop leaf images:", plant_total)
print("Non-leaf scenery images:", intel_total)
print("CIFAR-10 object images:", cifar_total)
print("Synthetic negative images:", synth_total)
print("Total invalid images:", plant_total + intel_total + cifar_total + synth_total)
print("Saved in:", OUTPUT)
