import json
import hashlib
import os
import uuid
import time
from concurrent.futures import ThreadPoolExecutor

from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from PIL import Image, ImageOps

from modules.config import Config


# ==================================================
# PIPELINE CONFIGURATION
# ==================================================

STAGES = [
    "dataset",
    "preprocessing",
    "train-test-split",
    "feature-extraction",
    "model-training"
]

IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp",
    ".tif",
    ".tiff"
}


# ==================================================
# COMMON PIPELINE STORAGE
# ==================================================

def stage_path(stage):

    if stage not in STAGES:
        raise ValueError("Invalid pipeline stage.")

    Config.RESULT_FOLDER.mkdir(
        parents=True,
        exist_ok=True
    )

    return Config.RESULT_FOLDER / f"{stage}.json"


def read_stage(stage):
    path = stage_path(stage)
    if not path.exists():
        return None
    with path.open('r', encoding='utf-8') as file:
        data = json.load(file)
    # Do not reuse a run generated with the previous selection policy.
    if stage == 'dataset':
        return data if data.get('dataset_policy') == 'all_images_v1' else None
    if stage in {'feature-extraction', 'model-training'} and data.get('feature_policy') != Config.FEATURE_POLICY:
        return None
    parents = {
        'preprocessing': ('dataset', 'dataset_run_id'),
        'train-test-split': ('preprocessing', 'preprocessing_run_id'),
        'feature-extraction': ('train-test-split', 'split_run_id'),
        'model-training': ('feature-extraction', 'feature_run_id'),
    }
    parent_stage, key = parents[stage]
    parent = read_stage(parent_stage)
    return data if parent and data.get(key) == parent.get('run_id') else None


def require_stage(stage):

    result = read_stage(stage)

    if result is None:

        raise ValueError(
            f"Complete {stage.replace('-', ' ')} first."
        )

    return result


def save_stage(stage, data):

    path = stage_path(stage)

    temporary_path = path.with_name(
        f"{path.name}.{uuid.uuid4().hex}.tmp"
    )

    data["updated_at"] = datetime.now(
        timezone.utc
    ).isoformat(timespec="seconds")

    with temporary_path.open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            data,
            file,
            indent=4,
            ensure_ascii=False,
            allow_nan=False
        )

    os.replace(temporary_path, path)

    return data


# ==================================================
# INVALIDATE OUTDATED PIPELINE RESULTS
# ==================================================

def clear_from(stage):

    start_index = STAGES.index(stage)

    for item in STAGES[start_index:]:

        stage_path(item).unlink(missing_ok=True)


# ==================================================
# FILE CONTENT HASH
# ==================================================

def file_hash(path):

    digest = hashlib.sha256()

    with open(path, "rb") as file:

        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b""
        ):

            digest.update(chunk)

    return digest.hexdigest()


# ==================================================
# SAFE DATASET IMAGE PATH
# ==================================================

def source_path(relative_path):

    root = Config.DATASET_FOLDER.resolve()

    path = (
        root / relative_path
    ).resolve()

    if not path.is_relative_to(root):

        raise ValueError("Invalid dataset path.")

    return path


# ==================================================
# IMAGE LOADING
# ==================================================

def load_rgb_image(path):

    with Image.open(path) as image:

        image = ImageOps.exif_transpose(image)

        return image.convert("RGB")


# ==================================================
# DATASET SCANNING AND VALIDATION
# ==================================================

def scan_dataset():
    """Index every supported image file. No image is excluded by content or label."""
    start = time.perf_counter()
    root = Config.DATASET_FOLDER
    missing = [name for name in Config.TARGET_CLASSES if not (root / name).is_dir()]
    if missing:
        raise ValueError('Missing dataset folders: ' + ', '.join(missing))
    tasks = [(p.relative_to(root).as_posix(), name)
             for name in Config.TARGET_CLASSES
             for p in sorted((root / name).rglob('*'))
             if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS]
    if not tasks:
        raise ValueError('No supported images found. Copy the original Dataset folder into the project.')

    def inspect(task):
        relative, name = task
        path = source_path(relative)
        width = height = None
        # Read dimensions only; do not reject or fully decode images here.
        try:
            with Image.open(path) as image:
                width, height = image.size
                if image.getexif().get(274, 1) in (5, 6, 7, 8):
                    width, height = height, width
        except (OSError, ValueError, SyntaxError, Image.DecompressionBombError):
            pass
        return dict(id=hashlib.sha256(relative.encode('utf-8')).hexdigest(),
                    filename=path.name, relative_path=relative,
                    class_name=name, label=Config.CLASS_MAPPING[name],
                    width=width, height=height,
                    size_bytes=path.stat().st_size, extension=path.suffix.lower())

    workers = min(4, os.cpu_count() or 1)
    records = []
    print(f'Indexing {len(tasks)} dataset images...', flush=True)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i, record in enumerate(pool.map(inspect, tasks), 1):
            records.append(record)
            if i % 100 == 0 or i == len(tasks):
                print(f'Dataset: {i}/{len(tasks)}', flush=True)
    counts = Counter(r['class_name'] for r in records)
    samples = {}
    for r in records:
        if r['width'] is not None:
            samples.setdefault(r['class_name'], r['id'])
    total_bytes = sum(r['size_bytes'] for r in records)
    result = dict(run_id=uuid.uuid4().hex, dataset_policy='all_images_v1',
                  target_column=Config.TARGET_COLUMN, class_mapping=Config.CLASS_MAPPING,
                  discovered_count=len(records), total_count=len(records),
                  class_counts={name:counts[name] for name in Config.TARGET_CLASSES},
                  format_counts=dict(Counter(r['extension'] for r in records)),
                  total_size_mb=round(total_bytes / 1048576, 2),
                  elapsed_seconds=round(time.perf_counter()-start, 3), parallel_workers=workers,
                  samples=samples, records=records, charts=[], chart_errors=[])
    save_stage('dataset', result)
    clear_from('preprocessing')
    print(f'Dataset indexed: {len(records)} images. All records retained.', flush=True)
    return result


def get_image_record(image_id):

    dataset = require_stage("dataset")

    for record in dataset["records"]:

        if record["id"] == image_id:

            return record

    return None