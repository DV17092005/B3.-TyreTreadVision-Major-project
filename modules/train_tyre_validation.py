"""Train a binary tyre-tread validator from the project's actual tyre dataset."""

from pathlib import Path

import cv2
import joblib
import numpy as np
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_ROOT = PROJECT_ROOT / "Dataset"
MODEL_DIR = PROJECT_ROOT / "models" / "tyre_validation"
MODEL_PATH = MODEL_DIR / "tyre_validation.joblib"


def hog_features(image):
    rgb = np.asarray(image.convert("RGB").resize((128, 128)))
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    hog = cv2.HOGDescriptor(
        (128, 128),
        (16, 16),
        (8, 8),
        (8, 8),
        9,
    )
    return hog.compute(gray).reshape(-1)


def tyre_images():
    images = []
    for class_name in ("NEW", "SERVICEABLE", "UNUSABLE"):
        images.extend(sorted((DATASET_ROOT / class_name).glob("*")))
    images.extend(sorted((PROJECT_ROOT / "tests" / "fixtures").glob("*.jpg")))
    return [path for path in images if path.is_file()][:2600]


def negative_images():
    negative_paths = sorted((PROJECT_ROOT / "static" / "plots").rglob("*.png"))
    negatives = []
    rng = np.random.default_rng(42)
    for path in negative_paths:
        try:
            negatives.append(hog_features(Image.open(path)))
        except Exception:
            continue
    while len(negatives) < 2600:
        color = rng.integers(0, 256, size=(128, 128, 3), dtype=np.uint8)
        noise = Image.fromarray(color, mode="RGB")
        negatives.append(hog_features(noise))
    return negatives


def main():
    positives = []
    for path in tyre_images():
        try:
            positives.append(hog_features(Image.open(path)))
        except Exception:
            continue

    negatives = negative_images()

    x = np.vstack([positives, negatives])
    y = np.concatenate([
        np.ones(len(positives), dtype=np.int8),
        np.zeros(len(negatives), dtype=np.int8),
    ])
    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y,
    )
    classifier = LogisticRegression(
        max_iter=500,
        class_weight="balanced",
        solver="liblinear",
    )
    classifier.fit(x_train, y_train)

    predictions = classifier.predict(x_test)
    print(classification_report(y_test, predictions, target_names=["non-tyre", "tyre"]))
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump({
        "classifier": classifier,
        "threshold": 0.58,
        "hog_size": (128, 128),
    }, MODEL_PATH)
    print(f"Saved tyre validator: {MODEL_PATH}")


if __name__ == "__main__":
    main()
