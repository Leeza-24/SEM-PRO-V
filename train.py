
import argparse
import os
import json
import random
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

from pathlib import Path
from PIL import Image
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay

# ==========================================
# 1. CONFIGURATION
# ==========================================

SEED = 42
IMG_SIZE = 224
BATCH_SIZE = 32
EPOCHS_HEAD = 10
EPOCHS_FINE = 10

random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)

ROOT = Path(__file__).resolve().parent
DATASET_DIR = ROOT / "dataset"
OUTPUT_DIR = ROOT / "models"
OUTPUT_DIR.mkdir(exist_ok=True)

print("TensorFlow version:", tf.__version__)
print("Dataset directory:", DATASET_DIR)

# ==========================================
# 2. IMAGE COLLECTION
# ==========================================

MAIZE_UNMATCHED_MAP = {
    "Blight": "Northern Leaf Blight",
    "Common_Rust": "Common Rust",
    "Gray_Leaf_Spot": "Cercospora Leaf Spot",
    "Healthy": "Healthy",
}


def collect_images(crop_name):
    crop_path = DATASET_DIR / crop_name

    if not crop_path.exists():
        raise FileNotFoundError(f"Dataset folder not found: {crop_path}")

    class_dirs = sorted(
        [p for p in crop_path.iterdir() if p.is_dir()],
        key=lambda p: p.name.lower()
    )

    if len(class_dirs) < 2:
        raise ValueError(f"Not enough class folders in {crop_path}")

    class_names = [p.name for p in class_dirs]
    class_to_index = {name: idx for idx, name in enumerate(class_names)}

    paths = []
    labels = []
    domains = []

    def add_folder_images(folder, label, domain_tag):
        count = 0
        for file in folder.rglob("*"):
            if file.suffix.lower() not in [".jpg", ".jpeg", ".png", ".bmp"]:
                continue

            try:
                with Image.open(file) as img:
                    img.verify()

                paths.append(str(file))
                labels.append(label)
                domains.append(domain_tag)
                count += 1

            except Exception:
                print("Skipping damaged image:", file)
        return count

    for label, folder in enumerate(class_dirs):
        count = add_folder_images(folder, label, "primary")
        print(f"{folder.name}: {count} valid images")

    if crop_name == "maize":
        extra_root = DATASET_DIR / "validation" / "maize_leaf_unmatched"
        if extra_root.exists():
            print("\nAdding unmatched field maize images from:", extra_root)
            for src_name, target_class in MAIZE_UNMATCHED_MAP.items():
                src_folder = extra_root / src_name
                if src_folder.exists() and target_class in class_to_index:
                    domain_tag = "primary" if src_name == "Healthy" else "field"
                    added = add_folder_images(
                        src_folder,
                        class_to_index[target_class],
                        domain_tag
                    )
                    print(f"  + {src_name} -> {target_class}: {added} images ({domain_tag})")

    if len(paths) == 0:
        raise ValueError(f"No valid images found in {crop_path}")

    counts = np.bincount(labels, minlength=len(class_names))

    if np.any(counts < 3):
        raise ValueError(
            "Each class needs at least 3 valid images for splitting."
        )

    print(f"\nTotal {crop_name} images: {len(paths)}")
    print("Classes:", class_names)

    return np.array(paths), np.array(labels), np.array(domains), class_names


# ==========================================
# 3. CREATE TRAIN / VALIDATION / TEST SPLITS
# ==========================================

def create_datasets(paths, labels, domains, number_of_classes):

    strat_key = np.array([f"{lbl}_{dom}" for lbl, dom in zip(labels, domains)])

    train_paths, remaining_paths, train_labels, remaining_labels, train_domains, remaining_domains, _, rem_strat = (
        train_test_split(
            paths,
            labels,
            domains,
            strat_key,
            test_size=0.30,
            random_state=SEED,
            stratify=strat_key
        )
    )

    val_paths, test_paths, val_labels, test_labels, val_domains, test_domains = (
        train_test_split(
            remaining_paths,
            remaining_labels,
            remaining_domains,
            test_size=0.50,
            random_state=SEED,
            stratify=rem_strat
        )
    )

    # Oversample minority real-world field images in the training split only
    # so validation/test remain strictly clean and unleaked.
    field_mask = train_domains == "field"
    if np.any(field_mask):
        repeat_factor = 4
        extra_paths = np.repeat(train_paths[field_mask], repeat_factor)
        extra_labels = np.repeat(train_labels[field_mask], repeat_factor)
        train_paths = np.concatenate([train_paths, extra_paths])
        train_labels = np.concatenate([train_labels, extra_labels])

    print("\nSplit sizes:")
    print("Training:", len(train_paths))
    print("Validation:", len(val_paths))
    print("Testing:", len(test_paths))

    def load_image(path, label):
        image = tf.io.read_file(path)

        image = tf.io.decode_image(
            image,
            channels=3,
            expand_animations=False
        )

        image.set_shape([None, None, 3])

        image = tf.image.resize(
            image,
            [IMG_SIZE, IMG_SIZE]
        )

        image = tf.cast(image, tf.float32)

        return image, label

    def make_dataset(paths, labels, shuffle=False):
        ds = tf.data.Dataset.from_tensor_slices(
            (paths, labels)
        )

        if shuffle:
            ds = ds.shuffle(
                len(paths),
                seed=SEED,
                reshuffle_each_iteration=True
            )

        ds = ds.map(
            load_image,
            num_parallel_calls=tf.data.AUTOTUNE
        )

        ds = ds.batch(BATCH_SIZE)
        ds = ds.prefetch(tf.data.AUTOTUNE)

        return ds

    train_ds = make_dataset(
        train_paths, train_labels, shuffle=True
    )

    val_ds = make_dataset(
        val_paths, val_labels
    )

    test_ds = make_dataset(
        test_paths, test_labels
    )

    weights = compute_class_weight(
        class_weight="balanced",
        classes=np.arange(number_of_classes),
        y=train_labels
    )

    class_weights = {
        i: float(weight)
        for i, weight in enumerate(weights)
    }

    return train_ds, val_ds, test_ds, test_labels, test_domains, class_weights


# ==========================================
# 4. BUILD AI MODEL
# ==========================================

def build_model(number_of_classes):

    augmentation = tf.keras.Sequential([
        tf.keras.layers.RandomFlip("horizontal"),
        tf.keras.layers.RandomRotation(0.12),
        tf.keras.layers.RandomZoom(0.15),
        tf.keras.layers.RandomContrast(0.15),
        tf.keras.layers.RandomBrightness(0.15),
    ], name="data_augmentation")

    base_model = tf.keras.applications.MobileNetV2(
        input_shape=(IMG_SIZE, IMG_SIZE, 3),
        include_top=False,
        weights="imagenet"
    )

    base_model.trainable = False

    inputs = tf.keras.Input(
        shape=(IMG_SIZE, IMG_SIZE, 3)
    )

    x = augmentation(inputs)

    x = tf.keras.layers.Rescaling(
        1.0 / 127.5,
        offset=-1
    )(x)

    x = base_model(x, training=False)

    x = tf.keras.layers.GlobalAveragePooling2D()(x)

    x = tf.keras.layers.Dropout(0.35)(x)

    outputs = tf.keras.layers.Dense(
        number_of_classes,
        activation="softmax"
    )(x)

    model = tf.keras.Model(inputs, outputs)

    return model, base_model


# ==========================================
# 5. TRAIN ONE CROP MODEL
# ==========================================

def train_crop(crop_name):

    print("\n" + "=" * 55)
    print(f"STARTING {crop_name.upper()} MODEL TRAINING")
    print("=" * 55)

    paths, labels, domains, class_names = collect_images(crop_name)

    train_ds, val_ds, test_ds, test_labels, test_domains, class_weights = (
        create_datasets(
            paths,
            labels,
            domains,
            len(class_names)
        )
    )

    model, base_model = build_model(len(class_names))

    model_path = OUTPUT_DIR / f"{crop_name}_model.keras"

    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            str(model_path),
            monitor="val_accuracy",
            save_best_only=True,
            mode="max",
            verbose=1
        ),

        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=4,
            restore_best_weights=True,
            verbose=1
        ),

        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.2,
            patience=2,
            min_lr=1e-7,
            verbose=1
        ),

        tf.keras.callbacks.CSVLogger(
            str(OUTPUT_DIR / f"{crop_name}_training_log.csv")
        )
    ]

    # First training stage: train the classification head

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    print("\nTraining classification head...")

    history1 = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=EPOCHS_HEAD,
        class_weight=class_weights,
        callbacks=callbacks
    )

    # Second training stage: fine-tune selected base layers

    print("\nFine-tuning MobileNetV2...")

    base_model.trainable = True

    for layer in base_model.layers[:-50]:
        layer.trainable = False

    for layer in base_model.layers:
        if isinstance(layer, tf.keras.layers.BatchNormalization):
            layer.trainable = False

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.00001),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    history2 = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=EPOCHS_FINE,
        class_weight=class_weights,
        callbacks=callbacks
    )

    # Load best saved model

    model = tf.keras.models.load_model(model_path)

    # ======================================
    # 6. TEST MODEL
    # ======================================

    print("\nEvaluating", crop_name)

    test_loss, test_accuracy = model.evaluate(test_ds)

    print(f"\n{crop_name.upper()} TEST ACCURACY: {test_accuracy * 100:.2f}%")

    predictions = model.predict(test_ds)

    predicted_labels = np.argmax(predictions, axis=1)

    for dom in sorted(set(test_domains)):
        mask = test_domains == dom
        dom_acc = float(np.mean(predicted_labels[mask] == test_labels[mask]))
        print(f"  [{dom}] test accuracy (n={int(mask.sum())}): {dom_acc * 100:.2f}%")

    print("\nClassification Report:")

    report = classification_report(
        test_labels,
        predicted_labels,
        labels=list(range(len(class_names))),
        target_names=class_names,
        zero_division=0
    )

    print(report)

    # Save classification report

    report_path = OUTPUT_DIR / f"{crop_name}_classification_report.txt"

    with open(report_path, "w", encoding="utf-8") as file:
        file.write(report)

    # ======================================
    # 7. CONFUSION MATRIX
    # ======================================

    cm = confusion_matrix(
        test_labels,
        predicted_labels,
        labels=list(range(len(class_names)))
    )

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=class_names
    )

    fig, ax = plt.subplots(figsize=(10, 8))

    display.plot(
        ax=ax,
        cmap="Blues",
        xticks_rotation=45,
        colorbar=False
    )

    plt.title(f"{crop_name.upper()} Confusion Matrix")
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / f"{crop_name}_confusion_matrix.png",
        dpi=200
    )

    plt.close()

    # ======================================
    # 8. ACCURACY AND LOSS GRAPHS
    # ======================================

    histories = [history1.history, history2.history]

    accuracy = []
    val_accuracy = []
    loss = []
    val_loss = []

    for h in histories:
        accuracy.extend(h.get("accuracy", []))
        val_accuracy.extend(h.get("val_accuracy", []))
        loss.extend(h.get("loss", []))
        val_loss.extend(h.get("val_loss", []))

    epochs = range(1, len(accuracy) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    axes[0].plot(epochs, accuracy, label="Training Accuracy")
    axes[0].plot(epochs, val_accuracy, label="Validation Accuracy")
    axes[0].set_title("Accuracy")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()

    axes[1].plot(epochs, loss, label="Training Loss")
    axes[1].plot(epochs, val_loss, label="Validation Loss")
    axes[1].set_title("Loss")
    axes[1].set_xlabel("Epoch")
    axes[1].legend()

    plt.suptitle(f"{crop_name.upper()} Training History")
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / f"{crop_name}_training_history.png",
        dpi=200
    )

    plt.close()

    # ======================================
    # 9. SAVE CLASS NAMES AND RESULTS
    # ======================================

    with open(
        OUTPUT_DIR / f"{crop_name}_class_names.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(class_names, file, indent=4)

    results = {
        "crop": crop_name,
        "classes": class_names,
        "total_images": len(paths),
        "training_images": len(train_labels := labels),
        "test_accuracy": float(test_accuracy),
        "test_loss": float(test_loss)
    }

    with open(
        OUTPUT_DIR / f"{crop_name}_results.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(results, file, indent=4)

    print(f"\n{crop_name.upper()} MODEL SAVED:")
    print(model_path)

    print("Training completed successfully!")

    return results


# ==========================================
# 10. MAIN PROGRAM
# ==========================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser(description="Train CropGuard AI disease models")
    parser.add_argument(
        "--crop",
        nargs="+",
        choices=["maize", "cotton"],
        default=["maize", "cotton"],
        help="Crops to train (default: maize cotton)"
    )
    args = parser.parse_args()

    all_results = []

    try:
        for crop in args.crop:
            result = train_crop(crop)
            all_results.append(result)

        print("\n" + "=" * 55)
        print("ALL MODEL TRAINING COMPLETED!")
        print("=" * 55)

        for result in all_results:
            print(
                f"{result['crop'].upper()}: "
                f"{result['test_accuracy'] * 100:.2f}% test accuracy"
            )

        print("\nCheck the models folder for all saved files.")

    except Exception as error:
        print("\nTRAINING ERROR:")
        print(error)
        raise
