
import pickle
from pathlib import Path
from PIL import Image

# Project paths
BASE_DIR = Path(__file__).resolve().parent
CIFAR_DIR = BASE_DIR / "cifar-10-batches-py"
OUTPUT_DIR = BASE_DIR / "dataset" / "validation" / "invalid"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

batch_files = [
    "data_batch_1",
    "data_batch_2",
    "data_batch_3",
    "data_batch_4",
    "data_batch_5",
    "test_batch"
]

image_count = 0

for batch_name in batch_files:
    batch_path = CIFAR_DIR / batch_name

    with open(batch_path, "rb") as file:
        batch = pickle.load(file, encoding="bytes")

    images = batch[b"data"]

    for image_data in images:
        # CIFAR images have 32x32 RGB pixels
        image = image_data.reshape(3, 32, 32).transpose(1, 2, 0)
        image = Image.fromarray(image)

        image.save(OUTPUT_DIR / f"invalid_{image_count:05d}.jpg")
        image_count += 1

print(f"Successfully converted {image_count} images.")
print("Saved in:", OUTPUT_DIR)
