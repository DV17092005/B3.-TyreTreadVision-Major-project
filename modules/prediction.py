"""Load the active learned SMT and classifiers; never train on uploaded images."""
from functools import lru_cache
from io import BytesIO
import uuid
from datetime import datetime, timezone
from PIL import Image, ImageOps
from modules.config import Config
from modules.dataset import read_stage, require_stage

GUIDANCE = {
    'NEW': ('Routine inspection', 'Check measured tread depth, pressure, sidewalls and any damage before use. Continue the normal fleet inspection schedule.'),
    'SERVICEABLE': ('Inspect and monitor', 'Measure tread depth and inspect for uneven wear, cuts, bulges and pressure issues. Have a qualified technician assess suitability and schedule follow-up.'),
    'UNUSABLE': ('Urgent physical inspection', 'Do not rely on the image result to continue service. Arrange qualified inspection before further use; replace the tyre if inspection confirms it is unsafe.')
}
DISCLAIMER = 'Research image classification only; not a roadworthiness certificate, tread-depth measurement, remaining-life estimate or safety clearance.'


def safe_path(root, relative):
    root = root.resolve()
    path = (root / relative).resolve()
    if not path.is_relative_to(root) or not path.is_file():
        raise ValueError('Required model or image artifact is unavailable.')
    return path


def active_training():
    data = read_stage('model-training')
    features = read_stage('feature-extraction')
    if not data or not features or data.get('feature_run_id') != features.get('run_id'):
        return None
    return data


def available_models():
    data = active_training()
    if not data:
        return []
    return models_for_run(data)


def models_for_run(data):
    try:
        if data.get('feature_policy') != Config.FEATURE_POLICY:
            return []
        safe_path(Config.MODEL_FOLDER, data['smt_checkpoint'])
    except (KeyError, ValueError):
        return []
    available = {}
    for model in data.get('models', []):
        if model.get('status') != 'completed' or model.get('name') not in Config.AVAILABLE_MODELS:
            continue
        if model.get('feature_method') != Config.MODEL_FEATURE_METHODS[model['name']]:
            continue
        try:
            safe_path(Config.MODEL_FOLDER, model['model_file'])
        except (KeyError, ValueError):
            continue
        available[model['name']] = model
    return [available[name] for name in Config.AVAILABLE_MODELS if name in available]


@lru_cache(maxsize=2)
def cached_smt(path, mtime):
    from modules.smt import load_smt_model
    return load_smt_model(path, device='cpu')


@lru_cache(maxsize=8)
def cached_classifier(path, mtime):
    # Load only locally generated, trusted joblib artifacts.
    import joblib
    return joblib.load(path)


def decode_upload(raw):
    if not raw or len(raw)>Config.MAX_CONTENT_LENGTH:
        raise ValueError('Select an image within the upload size limit.')
    try:
        with Image.open(BytesIO(raw)) as im:
            if im.format not in {'JPEG','PNG','BMP','WEBP','TIFF'} or im.width*im.height > 40_000_000 or min(im.size)<8:
                raise ValueError('Unsupported image format or dimensions.')
            im.load()
            return ImageOps.exif_transpose(im).convert('RGB')
    except (OSError, Image.DecompressionBombError) as exc:
        raise ValueError('The uploaded file is not a readable image.') from exc


def predict_image(raw, selected_model, vehicle_id, position):
    import numpy as np
    import torch
    from modules.preprocessing import preprocess_image
    from modules.smt import conventional_features
    from modules.ml_models import model_scores
    data = active_training()
    if not data:
        raise ValueError('Administrator must complete model training first.')
    models = models_for_run(data)
    if selected_model == 'all' and len(models) != len(Config.AVAILABLE_MODELS):
        raise ValueError('All four models must be trained before using All Models. Select an available model or ask the administrator to complete training.')
    selected = models if selected_model=='all' else [m for m in models if m['name']==selected_model]
    if not selected:
        raise ValueError('Select an available trained model.')
    image = decode_upload(raw)
    denoised, normalized = preprocess_image(image)
    methods = {entry['feature_method'] for entry in selected}
    features = {k: v.reshape(1, -1) for k, v in conventional_features(normalized, methods).items()}
    if 'SMT' in methods:
        checkpoint = safe_path(Config.MODEL_FOLDER, data['smt_checkpoint'])
        smt = cached_smt(str(checkpoint), checkpoint.stat().st_mtime_ns)
        tensor = torch.from_numpy(np.ascontiguousarray(normalized.transpose(2,0,1))).unsqueeze(0)
        with torch.inference_mode():
            features['SMT'] = smt.forward_features(tensor).cpu().numpy()
    results = []
    for entry in selected:
        try:
            path = safe_path(Config.MODEL_FOLDER, entry['model_file'])
            clf = cached_classifier(str(path), path.stat().st_mtime_ns)
            X = features[entry['feature_method']]
            label = int(clf.predict(X)[0])
            name = Config.REVERSE_CLASS_MAPPING[label]
            scores, kind = model_scores(clf, X)
        except Exception as exc:
            raise ValueError(f"{entry['name']} prediction failed: {exc}. Ask the administrator to verify the trained model.") from exc
        results.append(dict(model=entry['name'], feature_method=entry['feature_method'], condition=name, score_type=kind, scores={n:float(scores[0,i]) for i,n in enumerate(Config.TARGET_CLASSES)}, accuracy=entry['accuracy'], guidance_title=GUIDANCE[name][0], guidance=GUIDANCE[name][1]))
    # For multiple models, retain all outputs and display the most conservative category.
    condition = max((r['condition'] for r in results), key=Config.CLASS_MAPPING.get)
    record = dict(id=uuid.uuid4().hex, created_at=datetime.now(timezone.utc).isoformat(timespec='seconds'), vehicle_id=vehicle_id, position=position, selected_model=selected_model, condition=condition, results=results, model_run_id=data['run_id'], guidance_title=GUIDANCE[condition][0], guidance=GUIDANCE[condition][1])
    return record, image, Image.fromarray(denoised)
