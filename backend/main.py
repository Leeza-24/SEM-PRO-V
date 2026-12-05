
import io
import json
from pathlib import Path

import numpy as np
import tensorflow as tf

from PIL import Image, UnidentifiedImageError
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware


# -----------------------------------------
# PATHS AND CONFIGURATION
# -----------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "models"

IMAGE_SIZE = (224, 224)

# Minimum confidence required from the validator.
VALIDATOR_THRESHOLD = 0.75
MAX_INVALID_PROB = 0.10

# Minimum mean top-5 cosine similarity to training leaf embeddings (OOD gate).
EMBEDDING_SIM_THRESHOLDS = {
    "cotton_leaf": 0.65,
    "maize_leaf": 0.60
}

EXPECTED_VALIDATOR_CLASSES = [
    "cotton_leaf",
    "invalid",
    "maize_leaf"
]


# -----------------------------------------
# LOAD DISEASE MODELS
# -----------------------------------------

def load_model_and_classes(crop):
    model_path = MODEL_DIR / f"{crop}_model.keras"
    class_path = MODEL_DIR / f"{crop}_class_names.json"

    if not model_path.exists():
        raise FileNotFoundError(f"Missing model: {model_path}")

    if not class_path.exists():
        raise FileNotFoundError(f"Missing class file: {class_path}")

    model = tf.keras.models.load_model(model_path)

    with open(class_path, "r", encoding="utf-8") as f:
        class_names = json.load(f)

    if model.output_shape[-1] != len(class_names):
        raise ValueError(
            f"{crop}: model output count does not match class names"
        )

    return model, class_names


# -----------------------------------------
# LOAD VALIDATOR MODEL
# -----------------------------------------

def load_validator():
    model_path = MODEL_DIR / "validator_model.keras"
    class_path = MODEL_DIR / "validator_class_names.json"

    if not model_path.exists():
        raise FileNotFoundError(f"Missing validator model: {model_path}")

    if not class_path.exists():
        raise FileNotFoundError(f"Missing validator class file: {class_path}")

    model = tf.keras.models.load_model(model_path)

    with open(class_path, "r", encoding="utf-8") as f:
        class_names = json.load(f)

    if class_names != EXPECTED_VALIDATOR_CLASSES:
        raise ValueError(
            f"Unexpected validator classes: {class_names}"
        )

    if model.output_shape[-1] != len(class_names):
        raise ValueError(
            "Validator output count does not match class names"
        )

    return model, class_names


def load_leaf_embeddings(validator):
    emb_path = MODEL_DIR / "validator_leaf_embeddings.npz"
    if not emb_path.exists():
        return None, None

    try:
        emb_layer = validator.get_layer("embedding")
    except ValueError:
        return None, None

    feature_model = tf.keras.Model(
        inputs=validator.input,
        outputs=[validator.output, emb_layer.output]
    )
    data = np.load(emb_path)
    embeddings = {
        crop: data[crop].astype(np.float32)
        for crop in ("cotton_leaf", "maize_leaf")
        if crop in data
    }
    return feature_model, embeddings


maize_model, maize_classes = load_model_and_classes("maize")
cotton_model, cotton_classes = load_model_and_classes("cotton")

validator_model, validator_classes = load_validator()
validator_feature_model, leaf_embeddings = load_leaf_embeddings(validator_model)


# -----------------------------------------
# FASTAPI APP
# -----------------------------------------

app = FastAPI(
    title="CropGuard AI Backend",
    description="AI-based Maize and Cotton Leaf Disease Detection",
    version="2.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:4173",
        "http://127.0.0.1:4173"
    ],
    allow_origin_regex=r"http://(localhost|127\.0\.0\.1)(:\d+)?",
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"]
)


# -----------------------------------------
# HOME AND HEALTH
# -----------------------------------------

@app.get("/")
def home():
    return {
        "message": "CropGuard AI backend is running",
        "models": ["maize", "cotton"],
        "validator": "active"
    }


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "maize_model_loaded": maize_model is not None,
        "cotton_model_loaded": cotton_model is not None,
        "validator_model_loaded": validator_model is not None
    }


# -----------------------------------------
# IMAGE PREPROCESSING
# -----------------------------------------

async def prepare_image(file: UploadFile):

    allowed_types = [
        "image/jpeg",
        "image/png"
    ]

    if file.content_type not in allowed_types:
        raise HTTPException(
            status_code=400,
            detail="Please upload a JPG or PNG image."
        )

    contents = await file.read()

    if not contents:
        raise HTTPException(
            status_code=400,
            detail="Uploaded image is empty."
        )

    if len(contents) > 10 * 1024 * 1024:
        raise HTTPException(
            status_code=413,
            detail="Image must be smaller than 10 MB."
        )

    try:
        with Image.open(io.BytesIO(contents)) as original:
            image = original.convert("RGB")
            image = image.resize(IMAGE_SIZE)

        array = np.asarray(image, dtype=np.float32)
        array = np.expand_dims(array, axis=0)

        return array

    except (UnidentifiedImageError, OSError):
        raise HTTPException(
            status_code=400,
            detail="The uploaded file is not a valid image."
        )


# -----------------------------------------
# VALIDATE CROP IMAGE
# -----------------------------------------


def validate_crop(image_array):
    leaf_similarity = None

    if validator_feature_model is not None and leaf_embeddings:
        raw_preds, raw_feat = validator_feature_model.predict(
            image_array,
            verbose=0
        )
        predictions = raw_preds[0]
        feat = raw_feat[0]
        norm = float(np.linalg.norm(feat))
        norm_feat = feat / max(norm, 1e-8)
    else:
        predictions = validator_model.predict(
            image_array,
            verbose=0
        )[0]
        norm_feat = None

    best_index = int(np.argmax(predictions))

    predicted_class = validator_classes[best_index]
    confidence = float(predictions[best_index])
    invalid_index = validator_classes.index("invalid")
    invalid_prob = float(predictions[invalid_index])

    # Keep all three probabilities for debugging.
    probabilities = {
        validator_classes[i]: round(float(predictions[i]) * 100, 2)
        for i in range(len(validator_classes))
    }

    if (
        norm_feat is not None
        and predicted_class in leaf_embeddings
        and len(leaf_embeddings[predicted_class]) > 0
    ):
        sims = leaf_embeddings[predicted_class] @ norm_feat
        k = min(5, len(sims))
        leaf_similarity = float(np.sort(sims)[-k:].mean())

    print("\n========== CROP VALIDATOR ==========")
    print("Predicted class:", predicted_class)
    print("Confidence:", round(confidence * 100, 2), "%")
    print("All probabilities:", probabilities)
    if leaf_similarity is not None:
        print("Top-5 leaf similarity:", round(leaf_similarity, 4))
    print("====================================\n")

    if predicted_class == "invalid":
        raise HTTPException(
            status_code=422,
            detail={
                "status": "invalid_image",
                "message": "Invalid image. Please upload a clear maize or cotton leaf image.",
                "validator_confidence": round(confidence * 100, 2),
                "validator_probabilities": probabilities
            }
        )

    if confidence < VALIDATOR_THRESHOLD or invalid_prob > MAX_INVALID_PROB:
        raise HTTPException(
            status_code=422,
            detail={
                "status": "uncertain",
                "message": "Unable to identify this image confidently. Please upload a clear maize or cotton leaf image.",
                "validator_confidence": round(confidence * 100, 2),
                "validator_probabilities": probabilities
            }
        )

    sim_threshold = EMBEDDING_SIM_THRESHOLDS.get(predicted_class)
    if (
        leaf_similarity is not None
        and sim_threshold is not None
        and leaf_similarity < sim_threshold
    ):
        raise HTTPException(
            status_code=422,
            detail={
                "status": "invalid_image",
                "message": "Invalid image. Please upload a clear maize or cotton leaf image.",
                "validator_confidence": round(confidence * 100, 2),
                "validator_probabilities": probabilities,
                "leaf_similarity": round(leaf_similarity, 4)
            }
        )

    return {
        "crop": predicted_class,
        "confidence": round(confidence * 100, 2),
        "probabilities": probabilities
    }


# -----------------------------------------
# DISEASE PREDICTION
# -----------------------------------------

def predict_disease(image_array, crop, model, class_names):

    predictions = model.predict(
        image_array,
        verbose=0
    )[0]

    top_indices = np.argsort(predictions)[::-1][:3]

    possible_conditions = [
        {
            "condition": class_names[int(index)],
            "confidence": round(
                float(predictions[index]) * 100,
                2
            )
        }
        for index in top_indices
    ]

    best = possible_conditions[0]

    return {
        "status": "success",
        "crop": crop,
        "prediction": best["condition"],
        "confidence": best["confidence"],
        "possible_conditions": possible_conditions,
        "message": "Prediction completed successfully"
    }


# -----------------------------------------
# COMMON PREDICTION FUNCTION
# -----------------------------------------

async def process_prediction(
    expected_crop,
    file,
    model,
    class_names
):

    # Step 1: Prepare uploaded image.
    image_array = await prepare_image(file)

    # Step 2: Validate crop type.
    validation = validate_crop(image_array)

    detected_crop = validation["crop"]

    # Step 3: Reject wrong crop.
    if detected_crop != expected_crop:
        raise HTTPException(
            status_code=422,
            detail={
                "status": "wrong_crop",
                "message": (
                    f"This appears to be a {detected_crop.replace('_leaf', '')} leaf. "
                    f"Please upload a {expected_crop.replace('_leaf', '')} leaf image."
                ),
                "detected_crop": detected_crop,
                "validator_confidence": validation["confidence"]
            }
        )

    # Step 4: Run correct disease model.
    result = predict_disease(
        image_array,
        expected_crop.replace("_leaf", ""),
        model,
        class_names
    )

    result["validator_confidence"] = validation["confidence"]

    return result


# -----------------------------------------
# MAIZE PREDICTION
# -----------------------------------------

@app.post("/predict/maize")
async def predict_maize(file: UploadFile = File(...)):

    return await process_prediction(
        "maize_leaf",
        file,
        maize_model,
        maize_classes
    )


# -----------------------------------------
# COTTON PREDICTION
# -----------------------------------------

@app.post("/predict/cotton")
async def predict_cotton(file: UploadFile = File(...)):

    return await process_prediction(
        "cotton_leaf",
        file,
        cotton_model,
        cotton_classes
    )
