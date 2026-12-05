
import json
from pathlib import Path

import numpy as np
import tensorflow as tf
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import classification_report, confusion_matrix

# ---------------- CONFIGURATION ----------------

ROOT = Path(__file__).resolve().parent
DATASET_DIR = ROOT / "dataset" / "validator_split_clean"
MODEL_DIR = ROOT / "models"

IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32
INITIAL_EPOCHS = 8
FINE_TUNE_EPOCHS = 5
SEED = 42

MODEL_DIR.mkdir(parents=True, exist_ok=True)

# Keep this alphabetical order consistent with dataset loading.
CLASS_NAMES = ["cotton_leaf", "invalid", "maize_leaf"]

tf.keras.utils.set_random_seed(SEED)

# ---------------- LOAD DATASET ----------------

print("\nLoading validator datasets...")

train_ds = tf.keras.utils.image_dataset_from_directory(
    DATASET_DIR / "train",
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    class_names=CLASS_NAMES,
    label_mode="int",
    shuffle=True,
    seed=SEED
)

val_ds = tf.keras.utils.image_dataset_from_directory(
    DATASET_DIR / "validation",
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    class_names=CLASS_NAMES,
    label_mode="int",
    shuffle=False
)

test_ds = tf.keras.utils.image_dataset_from_directory(
    DATASET_DIR / "test",
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    class_names=CLASS_NAMES,
    label_mode="int",
    shuffle=False
)

AUTOTUNE = tf.data.AUTOTUNE

train_ds = train_ds.prefetch(AUTOTUNE)
val_ds = val_ds.prefetch(AUTOTUNE)
test_ds = test_ds.prefetch(AUTOTUNE)

# ---------------- CLASS WEIGHTS ----------------

EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
class_counts = np.array([
    sum(
        1 for p in (DATASET_DIR / "train" / class_name).rglob("*")
        if p.is_file() and p.suffix.lower() in EXTENSIONS
    )
    for class_name in CLASS_NAMES
])

print("\nTraining class counts:")
for name, count in zip(CLASS_NAMES, class_counts):
    print(f"{name}: {count}")

weights = compute_class_weight(
    class_weight="balanced",
    classes=np.arange(len(CLASS_NAMES)),
    y=np.concatenate([
        np.full(count, index)
        for index, count in enumerate(class_counts)
    ])
)

class_weights = {
    index: float(weight)
    for index, weight in enumerate(weights)
}

print("\nClass weights:")
for name, weight in zip(CLASS_NAMES, weights):
    print(f"{name}: {weight:.3f}")

# ---------------- BUILD MODEL ----------------

print("\nBuilding MobileNetV2 model...")

augmentation = tf.keras.Sequential([
    tf.keras.layers.RandomFlip("horizontal"),
    tf.keras.layers.RandomRotation(0.08),
    tf.keras.layers.RandomZoom(0.10),
])

base_model = tf.keras.applications.MobileNetV2(
    input_shape=(224, 224, 3),
    include_top=False,
    weights="imagenet"
)

base_model.trainable = False

inputs = tf.keras.Input(shape=(224, 224, 3))

x = augmentation(inputs)
x = tf.keras.layers.Rescaling(
    scale=1.0 / 127.5,
    offset=-1
)(x)

x = base_model(x, training=False)
x = tf.keras.layers.GlobalAveragePooling2D(name="embedding")(x)
x = tf.keras.layers.Dropout(0.35)(x)

outputs = tf.keras.layers.Dense(
    len(CLASS_NAMES),
    activation="softmax"
)(x)

model = tf.keras.Model(inputs, outputs)

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.0005),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# ---------------- CALLBACKS ----------------

callbacks = [
    tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=4,
        restore_best_weights=True
    ),
    tf.keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.3,
        patience=2,
        min_lr=1e-7
    )
]

# ---------------- INITIAL TRAINING ----------------

print("\n========== INITIAL TRAINING ==========")

history1 = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=INITIAL_EPOCHS,
    class_weight=class_weights,
    callbacks=callbacks
)

# ---------------- FINE TUNING ----------------

print("\n========== FINE TUNING ==========")

base_model.trainable = True

# Fine-tune only the last 30 layers.
for layer in base_model.layers[:-30]:
    layer.trainable = False

# Keep Batch Normalization layers frozen.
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
    epochs=FINE_TUNE_EPOCHS,
    class_weight=class_weights,
    callbacks=callbacks
)

# ---------------- SAVE MODEL ----------------

model_path = MODEL_DIR / "validator_model.keras"
classes_path = MODEL_DIR / "validator_class_names.json"

model.save(model_path)

with open(classes_path, "w", encoding="utf-8") as file:
    json.dump(CLASS_NAMES, file, indent=4)

print("\nModel saved:", model_path)
print("Class names saved:", classes_path)

# ---------------- EXPORT LEAF EMBEDDINGS ----------------

print("\nExporting normalized leaf reference embeddings...")

embedding_model = tf.keras.Model(
    inputs=model.input,
    outputs=model.get_layer("embedding").output
)


def extract_crop_embeddings(split_name, crop_label):
    crop_dir = DATASET_DIR / split_name / crop_label
    ds = tf.keras.utils.image_dataset_from_directory(
        crop_dir,
        labels=None,
        image_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        shuffle=False
    )
    feats = embedding_model.predict(ds, verbose=0)
    norms = np.linalg.norm(feats, axis=1, keepdims=True)
    return (feats / np.maximum(norms, 1e-8)).astype(np.float32)


cotton_embs = extract_crop_embeddings("train", "cotton_leaf")
maize_embs = extract_crop_embeddings("train", "maize_leaf")

emb_path = MODEL_DIR / "validator_leaf_embeddings.npz"
np.savez_compressed(
    emb_path,
    cotton_leaf=cotton_embs,
    maize_leaf=maize_embs
)
print(
    f"Saved leaf embeddings: {emb_path} "
    f"(cotton={len(cotton_embs)}, maize={len(maize_embs)})"
)

# Check top-5 cosine similarity distribution on validation/test leaves vs invalid
for split_name in ("validation", "test"):
    for crop_label, ref_embs in (("cotton_leaf", cotton_embs), ("maize_leaf", maize_embs)):
        split_embs = extract_crop_embeddings(split_name, crop_label)
        sims = split_embs @ ref_embs.T
        top5 = np.sort(sims, axis=1)[:, -5:].mean(axis=1)
        print(
            f"[{split_name}] {crop_label} top-5 sim: "
            f"min={top5.min():.4f}, p01={np.percentile(top5, 1):.4f}, "
            f"p05={np.percentile(top5, 5):.4f}, mean={top5.mean():.4f}"
        )
    inv_embs = extract_crop_embeddings(split_name, "invalid")
    inv_c_top5 = np.sort(inv_embs @ cotton_embs.T, axis=1)[:, -5:].mean(axis=1)
    inv_m_top5 = np.sort(inv_embs @ maize_embs.T, axis=1)[:, -5:].mean(axis=1)
    print(
        f"[{split_name}] invalid->cotton top-5 sim: max={inv_c_top5.max():.4f}, p95={np.percentile(inv_c_top5, 95):.4f}; "
        f"invalid->maize top-5 sim: max={inv_m_top5.max():.4f}, p95={np.percentile(inv_m_top5, 95):.4f}"
    )

# ---------------- TEST EVALUATION ----------------

print("\n========== TEST EVALUATION ==========")

test_loss, test_accuracy = model.evaluate(test_ds)

print(f"\nTest Loss: {test_loss:.4f}")
print(f"Test Accuracy: {test_accuracy * 100:.2f}%")

# ---------------- CLASSIFICATION REPORT ----------------

true_labels = np.concatenate([
    labels.numpy() for _, labels in test_ds
])

predictions = model.predict(test_ds)
predicted_labels = np.argmax(predictions, axis=1)

print("\nClassification Report:")
print(classification_report(
    true_labels,
    predicted_labels,
    labels=[0, 1, 2],
    target_names=CLASS_NAMES,
    zero_division=0
))

print("\nConfusion Matrix:")
print(confusion_matrix(
    true_labels,
    predicted_labels,
    labels=[0, 1, 2]
))

print("\n========== VALIDATOR TRAINING COMPLETE ==========")
