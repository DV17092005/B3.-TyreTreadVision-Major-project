"""Authoritative tyre-tread image validation."""

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import os
import tempfile
import logging
from PIL import Image, ImageOps

from modules.config import Config


logger = logging.getLogger("tyre_validation")

INVALID_IMAGE_MESSAGE = "Invalid image. Please upload a valid image."
CORRUPTED_IMAGE_MESSAGE = "Corrupted image. Please upload a readable image."
UNSUPPORTED_IMAGE_MESSAGE = "Unsupported file. Please upload JPG, PNG, BMP, TIFF or WebP."
OVERSIZED_IMAGE_MESSAGE = "Image exceeds the 100 MB upload limit."

CONFIDENCE_THRESHOLD = 0.58
CLIP_TYRE_THRESHOLD = 0.55
CLIP_NEGATIVE_MARGIN = 0.05
MAX_IMAGE_PIXELS = 80_000_000
ALLOWED_FORMATS = {"JPEG", "PNG", "BMP", "TIFF", "WEBP"}
ALLOWED_MIME_TYPES = {
    "image/jpeg",
    "image/png",
    "image/bmp",
    "image/tiff",
    "image/webp",
}


@dataclass(frozen=True)
class ValidationResult:
    valid: bool
    message: str
    confidence: float = 0.0


@lru_cache(maxsize=1)
def _load_validator(model_path):
    import joblib
    path = Path(model_path)
    if not path.is_file():
        raise FileNotFoundError("Tyre validation model is unavailable.")
    payload = joblib.load(path)
    required = {"classifier", "threshold", "hog_size"}
    if not required.issubset(payload):
        raise ValueError("Tyre validation model is incomplete.")
    return payload


def _get_validator():
    model_path = Config.MODEL_FOLDER / "tyre_validation" / "tyre_validation.joblib"
    return _load_validator(str(model_path))


@lru_cache(maxsize=1)
def _load_clip_gate():
    import torch
    import open_clip
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, _, preprocess = open_clip.create_model_and_transforms(
        "ViT-B-32",
        pretrained="laion2b_s34b_b79k",
        device=device,
        cache_dir=str(Config.MODEL_FOLDER / "tyre_validation"),
    )
    model.eval()
    return model, preprocess, device


def _decode_image(image_path):
    path = Path(image_path)
    if not path.is_file():
        return None, "missing"
    size = path.stat().st_size
    if size <= 0:
        return None, "empty"
    if size > Config.MAX_CONTENT_LENGTH:
        return None, "oversized"

    try:
        with Image.open(path) as image:
            format_name = image.format
            dimensions = image.size
            if format_name not in ALLOWED_FORMATS:
                logger.info(
                    "Tyre validation rejected format=%s dimensions=%sx%s reason=unsupported",
                    format_name,
                    dimensions[0],
                    dimensions[1],
                )
                return None, "unsupported"
            if image.width * image.height > MAX_IMAGE_PIXELS:
                logger.warning(
                    "Tyre validation rejected dimensions=%sx%s reason=decoded_pixels_limit",
                    image.width,
                    image.height,
                )
                return None, "oversized"
            if min(image.size) < 8:
                return None, "corrupted"
            image.verify()
        with Image.open(path) as image:
            image.load()
            decoded = ImageOps.exif_transpose(image).convert("RGB")
            logger.info(
                "Tyre validation decoded format=%s dimensions=%sx%s size_bytes=%d",
                format_name,
                decoded.width,
                decoded.height,
                size,
            )
            return decoded, None
    except (OSError, ValueError, Image.DecompressionBombError, Image.DecompressionBombWarning):
        logger.warning("Tyre validation rejected reason=corrupted_or_bomb")
        return None, "corrupted"


def _hog_features(image):
    import cv2
    import numpy as np
    rgb = np.asarray(image.resize((128, 128)))
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    hog = cv2.HOGDescriptor(
        (128, 128),
        (16, 16),
        (8, 8),
        (8, 8),
        9,
    )
    return hog.compute(gray).reshape(1, -1)


def validate_tyre_image(image_path):
    """Validate a path against the trained binary tyre-tread classifier."""
    result = validate_tyre_upload(
        Path(image_path).read_bytes(),
        filename=Path(image_path).name,
        mime_type="",
    )
    return result.valid


def validate_tyre_upload(raw, filename="", mime_type=""):
    """Validate bytes without trusting a browser-provided image name or MIME type."""
    if not raw:
        logger.warning("Tyre validation rejected reason=empty_file")
        return ValidationResult(False, "Empty file. Please upload a valid image.")
    if len(raw) > Config.MAX_CONTENT_LENGTH:
        logger.warning("Tyre validation rejected size_bytes=%d reason=oversized", len(raw))
        return ValidationResult(False, OVERSIZED_IMAGE_MESSAGE)

    suffix = Path(filename or "").suffix.lower()
    if suffix not in Config.IMAGE_EXTENSIONS:
        logger.warning("Tyre validation rejected filename_extension=%s reason=unsupported", suffix)
        return ValidationResult(False, UNSUPPORTED_IMAGE_MESSAGE)
    if mime_type and mime_type.lower() not in ALLOWED_MIME_TYPES:
        logger.warning("Tyre validation rejected mime_type=%s reason=unsupported", mime_type)
        return ValidationResult(False, UNSUPPORTED_IMAGE_MESSAGE)

    temp_path = None
    try:
        fd, temp_path = tempfile.mkstemp(prefix="tyre_validation_", suffix=suffix)
        with os.fdopen(fd, "wb") as temp_file:
            temp_file.write(raw)

        image, error = _decode_image(temp_path)
        if error == "empty":
            logger.warning("Tyre validation rejected reason=empty_file")
            return ValidationResult(False, "Empty file. Please upload a valid image.")
        if error == "oversized":
            return ValidationResult(False, OVERSIZED_IMAGE_MESSAGE)
        if error == "unsupported":
            return ValidationResult(False, UNSUPPORTED_IMAGE_MESSAGE)
        if error:
            return ValidationResult(False, CORRUPTED_IMAGE_MESSAGE)

        try:
            payload = _get_validator()
            classifier = payload["classifier"]
            threshold = float(payload.get("threshold", CONFIDENCE_THRESHOLD))
            clip_model, clip_preprocess, device = _load_clip_gate()
        except Exception as exc:
            logger.error("Tyre validation model unavailable: %s", type(exc).__name__)
            return ValidationResult(False, INVALID_IMAGE_MESSAGE)

        try:
            import torch
            import open_clip
            features = _hog_features(image)
            hog_probability = float(classifier.predict_proba(features)[0, 1])

            positive_prompts = [
                "a real photograph of a complete automobile tyre",
                "a real close-up photograph of tyre tread and rubber",
                "a real photograph of a visible vehicle tyre",
            ]
            negative_prompts = [
                "an anime or cartoon character",
                "an illustrated human face or character",
                "a human face or portrait",
                "a dog, cat, or animal",
                "a building or indoor room",
                "food or a meal",
                "a document, certificate, or screenshot",
                "a random unrelated object",
                "a car without a visible tyre",
            ]
            text_prompts = positive_prompts + negative_prompts
            text_tokens = open_clip.tokenize(text_prompts).to(device)
            with torch.inference_mode():
                image_tensor = clip_preprocess(image).unsqueeze(0).to(device)
                image_features = clip_model.encode_image(image_tensor)
                text_features = clip_model.encode_text(text_tokens)
                image_features /= image_features.norm(dim=-1, keepdim=True)
                text_features /= text_features.norm(dim=-1, keepdim=True)
                similarity = (100.0 * image_features @ text_features.T).softmax(dim=-1)[0]

            tyre_score = float(similarity[:len(positive_prompts)].sum().item())
            negative_scores = similarity[len(positive_prompts):]
            negative_score = float(negative_scores.max().item())
            clip_confidence = tyre_score
            clip_accept = (
                tyre_score >= CLIP_TYRE_THRESHOLD
                and tyre_score >= negative_score + CLIP_NEGATIVE_MARGIN
            )
            predicted_class = "tyre" if clip_accept else "non-tyre"

            if hog_probability >= threshold and clip_accept:
                logger.info(
                    "Tyre validation predicted_class=%s hog_confidence=%.4f clip_confidence=%.4f negative_confidence=%.4f threshold=%.2f result=accepted",
                    predicted_class,
                    hog_probability,
                    clip_confidence,
                    negative_score,
                    threshold,
                )
                return ValidationResult(True, "Valid tyre image.", tyre_score)
            logger.info(
                "Tyre validation predicted_class=%s hog_confidence=%.4f clip_confidence=%.4f negative_confidence=%.4f threshold=%.2f reason=below_tyre_or_negative_margin",
                predicted_class,
                hog_probability,
                clip_confidence,
                negative_score,
                threshold,
            )
            return ValidationResult(False, INVALID_IMAGE_MESSAGE, tyre_score)
        except Exception as exc:
            logger.exception("Tyre validation prediction failed: %s", type(exc).__name__)
            return ValidationResult(False, INVALID_IMAGE_MESSAGE)
    finally:
        if temp_path:
            try:
                os.unlink(temp_path)
            except FileNotFoundError:
                pass
