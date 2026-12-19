from io import BytesIO
from pathlib import Path

import pytest
from PIL import Image
from flask import g

import modules.user as user_module
from app import app
from modules.tyre_validation import ValidationResult, validate_tyre_upload


PROJECT_ROOT = Path(__file__).resolve().parent.parent
TEST2 = PROJECT_ROOT / "tests" / "fixtures" / "test2.jpg"
TANJIRO = PROJECT_ROOT / "tests" / "fixtures" / "tanjiro_anime.jpeg"


def padded_tyre_bytes(size_bytes):
    source = next((PROJECT_ROOT / "Dataset" / "NEW").glob("*.jpg")).read_bytes()
    if len(source) > size_bytes:
        image = Image.open(BytesIO(source)).convert("RGB")
        output = BytesIO()
        quality = 95
        while quality > 10:
            output.seek(0)
            output.truncate(0)
            image.save(output, format="JPEG", quality=quality)
            if output.tell() <= size_bytes:
                break
            quality -= 5
        source = output.getvalue()
    return source + (b"\0" * max(0, size_bytes - len(source)))


def test_actual_test2_passes_size_decoding_and_tyre_validation():
    raw = TEST2.read_bytes()
    assert len(raw) == 9_257_008
    image = Image.open(BytesIO(raw))
    assert image.format == "JPEG"
    assert image.mode == "RGB"
    assert image.size == (8160, 6144)
    result = validate_tyre_upload(raw, "test2.jpg", "image/jpeg")
    assert result.valid is True
    assert result.confidence >= 0.58


def test_actual_tanjiro_anime_is_rejected():
    raw = TANJIRO.read_bytes()
    result = validate_tyre_upload(raw, "tanjiro_anime.jpeg", "image/jpeg")
    assert result.valid is False
    assert result.message == "Invalid image. Please upload a valid image."


@pytest.mark.parametrize("size_mb", [1, 5, 25, 50, 90, 99])
def test_upload_size_accepts_1_to_99_mb(size_mb):
    size_bytes = size_mb * 1024 * 1024
    raw = padded_tyre_bytes(size_bytes)
    result = validate_tyre_upload(raw, "tyre.jpg", "image/jpeg")
    assert result.message != "Image exceeds the 100 MB upload limit."


def test_upload_size_rejects_over_100_mb():
    result = validate_tyre_upload(
        b"x" * (100 * 1024 * 1024 + 1),
        "oversized.jpg",
        "image/jpeg",
    )
    assert result.valid is False
    assert result.message == "Image exceeds the 100 MB upload limit."


@pytest.mark.parametrize("color", [(255, 255, 255), (30, 80, 160), (180, 40, 40)])
def test_unrelated_solid_images_are_rejected(color):
    output = BytesIO()
    Image.new("RGB", (224, 224), color).save(output, format="JPEG")
    result = validate_tyre_upload(output.getvalue(), "unrelated.jpg", "image/jpeg")
    assert result.valid is False
    assert result.message == "Invalid image. Please upload a valid image."


def test_corrupted_image_is_rejected():
    result = validate_tyre_upload(b"not-a-real-image", "corrupt.jpg", "image/jpeg")
    assert result.valid is False
    assert result.message == "Corrupted image. Please upload a readable image."


def test_empty_file_is_rejected():
    result = validate_tyre_upload(b"", "empty.jpg", "image/jpeg")
    assert result.valid is False
    assert result.message.startswith("Empty file.")


def test_unsupported_image_format_is_rejected():
    result = validate_tyre_upload(b"<document>", "document.txt", "text/plain")
    assert result.valid is False
    assert result.message.startswith("Unsupported file.")


def test_missing_validation_model_fails_closed(monkeypatch):
    import modules.tyre_validation as tyre_validation

    raw = TEST2.read_bytes()
    monkeypatch.setattr(
        tyre_validation,
        "_get_validator",
        lambda: (_ for _ in ()).throw(FileNotFoundError("missing")),
    )
    result = validate_tyre_upload(raw, "test2.jpg", "image/jpeg")
    assert result.valid is False


def test_invalid_upload_never_reaches_prediction(monkeypatch):
    app.config.update(TESTING=True, WTF_CSRF_ENABLED=False)

    @app.before_request
    def set_test_account():
        g.account = {
            "id": "test-user",
            "role": "user",
            "full_name": "Test User",
            "designation": "Tyre Technician",
        }

    prediction_called = False

    def should_not_run(*args, **kwargs):
        nonlocal prediction_called
        prediction_called = True
        raise AssertionError("prediction must not run for invalid images")

    monkeypatch.setattr(
        user_module,
        "validate_tyre_upload",
        lambda *args, **kwargs: ValidationResult(
            False,
            "Invalid image. Please upload a valid image.",
        ),
    )
    monkeypatch.setattr(user_module, "predict_image", should_not_run)

    with app.test_client() as client:
        response = client.post(
            "/user/workspace/prediction",
            data={
                "vehicle_id": "TEST-1",
                "position": "Front Left",
                "model": "QDA",
                "image": (BytesIO(b"unrelated"), "face.jpg"),
            },
            content_type="multipart/form-data",
            follow_redirects=True,
        )

    assert prediction_called is False
    assert b"Invalid image. Please upload a valid image." in response.data
