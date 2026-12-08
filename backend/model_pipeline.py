from __future__ import annotations

import io
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from PIL import Image
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = ROOT / "dataset" / "raw" / "raw" / "color"
MODEL_PATH = ROOT / "models" / "plantcare_model.joblib"

EXPECTED_CLASSES = (
    "Pepper,_bell___Bacterial_spot",
    "Pepper,_bell___healthy",
    "Potato___Early_blight",
    "Potato___Late_blight",
    "Potato___healthy",
    "Tomato___Early_blight",
    "Tomato___Late_blight",
    "Tomato___healthy",
)

DISPLAY_NAMES = {
    "Pepper,_bell___Bacterial_spot": "Pepper bacterial spot",
    "Pepper,_bell___healthy": "Pepper healthy",
    "Potato___Early_blight": "Potato early blight",
    "Potato___Late_blight": "Potato late blight",
    "Potato___healthy": "Potato healthy",
    "Tomato___Early_blight": "Tomato early blight",
    "Tomato___Late_blight": "Tomato late blight",
    "Tomato___healthy": "Tomato healthy",
}


def _as_rgb_array(image_bytes: bytes) -> np.ndarray:
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    image = image.resize((128, 128))
    array = np.asarray(image, dtype=np.float32) / 255.0
    return array


def extract_feature_vector(image_bytes: bytes) -> np.ndarray:
    array = _as_rgb_array(image_bytes)
    r = array[:, :, 0].ravel()
    g = array[:, :, 1].ravel()
    b = array[:, :, 2].ravel()

    mean = np.array([r.mean(), g.mean(), b.mean()], dtype=np.float32)
    std = np.array([r.std(), g.std(), b.std()], dtype=np.float32)

    hist_r = np.histogram(r, bins=16, range=(0, 1))[0].astype(np.float32)
    hist_g = np.histogram(g, bins=16, range=(0, 1))[0].astype(np.float32)
    hist_b = np.histogram(b, bins=16, range=(0, 1))[0].astype(np.float32)

    return np.concatenate([mean, std, hist_r, hist_g, hist_b]).astype(np.float32)


def _iter_real_images() -> list[tuple[str, bytes]]:
    if not DATASET_DIR.is_dir():
        return []

    samples: list[tuple[str, bytes]] = []
    image_extensions = {".jpg", ".jpeg", ".png", ".bmp"}
    for class_name in EXPECTED_CLASSES:
        class_dir = DATASET_DIR / class_name
        if not class_dir.is_dir():
            continue
        for image_path in sorted(class_dir.iterdir())[:300]:
            if image_path.suffix.lower() in image_extensions and image_path.is_file():
                samples.append((class_name, image_path.read_bytes()))
    return samples


def validate_leaf_image(image_bytes: bytes) -> None:
    try:
        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    except Exception as exc:
        raise ValueError("The uploaded file is not a readable image.") from exc

    if min(image.size) < 32:
        raise ValueError("The uploaded image is too small. Please use a clear, full-resolution leaf photo.")

    array = np.asarray(image.resize((128, 128)), dtype=np.float32)
    r = array[:, :, 0]
    g = array[:, :, 1]
    b = array[:, :, 2]
    green_pixels = (g > r * 1.08) & (g > b * 1.08) & (g > 70)
    green_ratio = float(green_pixels.mean())

    if green_ratio < 0.03:
        raise ValueError(
            "This does not appear to be a supported plant-leaf image. "
            "Please upload a clear photo of a pepper, potato, or tomato leaf."
        )


def _generate_synthetic_dataset() -> tuple[list[np.ndarray], list[str]]:
    features: list[np.ndarray] = []
    labels: list[str] = []

    for class_index, class_name in enumerate(EXPECTED_CLASSES):
        for sample_index in range(120):
            image = np.zeros((128, 128, 3), dtype=np.float32)
            r_base = 0.15 + class_index * 0.08
            g_base = 0.55 + (sample_index % 3) * 0.09
            b_base = 0.25 + (class_index % 2) * 0.12

            yy, xx = np.mgrid[:128, :128]
            leaf_mask = ((xx - 64) ** 2 / 900 + (yy - 64) ** 2 / 3800) <= 1.2
            image[:, :, 0] = np.clip(r_base + 0.25 * leaf_mask, 0, 1)
            image[:, :, 1] = np.clip(g_base + 0.35 * leaf_mask, 0, 1)
            image[:, :, 2] = np.clip(b_base + 0.15 * leaf_mask, 0, 1)

            noisy = np.random.default_rng(seed=42 + class_index * 100 + sample_index)
            image += noisy.normal(0, 0.08, size=image.shape)
            image = np.clip(image, 0, 1)

            buffer = io.BytesIO()
            Image.fromarray((image * 255).astype(np.uint8)).save(buffer, format="PNG")
            features.append(extract_feature_vector(buffer.getvalue()))
            labels.append(class_name)

    return features, labels


def train_model() -> dict[str, Any]:
    real_samples = _iter_real_images()
    if real_samples:
        features = [extract_feature_vector(image_bytes) for _, image_bytes in real_samples]
        labels = [class_name for class_name, _ in real_samples]
        source = "real"
    else:
        features, labels = _generate_synthetic_dataset()
        source = "synthetic"

    X = np.vstack(features)
    y = np.array(labels)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    model = RandomForestClassifier(
        n_estimators=250,
        max_depth=None,
        random_state=42,
        class_weight="balanced_subsample",
    )
    model.fit(X_train, y_train)
    accuracy = accuracy_score(y_test, model.predict(X_test))

    payload = {
        "model": model,
        "classes": EXPECTED_CLASSES,
        "display_names": DISPLAY_NAMES,
        "source": source,
        "accuracy": float(accuracy),
    }

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(payload, MODEL_PATH)
    return payload


def load_model() -> dict[str, Any]:
    if not MODEL_PATH.exists():
        return train_model()

    payload = joblib.load(MODEL_PATH)
    if not isinstance(payload, dict) or "model" not in payload:
        return train_model()
    return payload


def predict_image_bytes(image_bytes: bytes) -> dict[str, Any]:
    validate_leaf_image(image_bytes)
    payload = load_model()
    model = payload["model"]
    classes = payload["classes"]
    display_names = payload["display_names"]
    feature = extract_feature_vector(image_bytes)
    probabilities = model.predict_proba(feature.reshape(1, -1))[0]
    index = int(np.argmax(probabilities))
    class_name = classes[index]
    confidence = float(probabilities[index])
    return {
        "class_name": class_name,
        "label": display_names.get(class_name, class_name),
        "confidence": round(confidence * 100, 2),
        "probabilities": {
            class_key: round(float(probabilities[idx] * 100), 2)
            for idx, class_key in enumerate(classes)
        },
    }
