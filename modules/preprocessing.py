import uuid
import hashlib
import shutil
import time
import os
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from PIL import Image
from modules.config import Config
from modules.dataset import require_stage, save_stage, clear_from, source_path, load_rgb_image


def preprocess_image(image):
    import numpy as np
    import cv2
    rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
    interpolation = cv2.INTER_AREA if rgb.shape[1] >= Config.IMAGE_WIDTH and rgb.shape[0] >= Config.IMAGE_HEIGHT else cv2.INTER_LINEAR
    resized = cv2.resize(rgb, (Config.IMAGE_WIDTH, Config.IMAGE_HEIGHT), interpolation=interpolation)
    denoised = cv2.GaussianBlur(resized, Config.GAUSSIAN_KERNEL, sigmaX=Config.GAUSSIAN_SIGMA)
    normalized = denoised.astype(np.float32) / Config.NORMALIZATION_FACTOR
    return denoised, normalized


def processed_path(record):
    root = Config.PROCESSED_FOLDER.resolve()
    path = (root / record["processed_file"]).resolve()
    if not path.is_relative_to(root):
        raise ValueError("Invalid processed path.")
    return path


def load_normalized(record):
    import numpy as np
    with Image.open(processed_path(record)) as image:
        array = np.asarray(image.convert("RGB"), dtype=np.float32)
    if array.shape != (Config.IMAGE_HEIGHT, Config.IMAGE_WIDTH, 3):
        raise ValueError("Unexpected processed image dimensions.")
    return array / Config.NORMALIZATION_FACTOR


def relative_histogram(array):
    import numpy as np
    counts, edges = np.histogram(array, bins=64, range=(0,1))
    return ((edges[:-1]+edges[1:])/2).tolist(), (counts/max(1, counts.sum())).tolist()


def preprocess_dataset():
    import numpy as np
    import cv2
    dataset = require_stage("dataset")
    originals = dataset["records"]
    if not originals:
        raise ValueError("No dataset records available.")
    if not all(source_path(r['relative_path']).is_file() for r in originals):
        raise ValueError("Original Dataset files are missing. Copy the original Dataset folder here and analyze it first. Existing saved results remain available.")
    start = time.perf_counter()
    run_id = uuid.uuid4().hex
    folder = Config.PROCESSED_FOLDER / run_id
    folder.mkdir(parents=True, exist_ok=True)
    workers = min(4, os.cpu_count() or 1)
    cv2.setNumThreads(1)
    def process(record):
        try:
            image = load_rgb_image(source_path(record['relative_path']))
            denoised, normalized = preprocess_image(image)
        except (OSError, ValueError, SyntaxError, Image.DecompressionBombError) as exc:
            raise ValueError(f"Cannot decode {record['relative_path']}. Repair or replace this file and retry; no image has been silently skipped.") from exc
        path = folder / (record['id'] + '.png')
        Image.fromarray(denoised).save(path, format='PNG', compress_level=1, optimize=False)
        return dict(record, width=image.width, height=image.height, pixel_hash=hashlib.sha256(denoised.tobytes()).hexdigest(), processed_file=path.relative_to(Config.PROCESSED_FOLDER).as_posix(), processed_width=Config.IMAGE_WIDTH, processed_height=Config.IMAGE_HEIGHT, normalized_min=float(normalized.min()), normalized_max=float(normalized.max()))
    records = []
    try:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for i, record in enumerate(pool.map(process, originals), 1):
                records.append(record)
                if i % 50 == 0 or i == len(originals):
                    print(f"Preprocessing {i}/{len(originals)} ({i/len(originals):.1%})", flush=True)
    except Exception:
        shutil.rmtree(folder, ignore_errors=True)
        raise
    counts = Counter(r['class_name'] for r in records)
    samples = {}
    for record in records:
        samples.setdefault(record['class_name'], record['id'])
    sample = records[0]
    original = np.asarray(load_rgb_image(source_path(sample['relative_path'])), dtype=np.float32)/255
    bins, before = relative_histogram(original)
    _, after = relative_histogram(load_normalized(sample))
    result = dict(run_id=run_id, dataset_run_id=dataset['run_id'], input_count=len(originals), processed_count=len(records), image_width=Config.IMAGE_WIDTH, image_height=Config.IMAGE_HEIGHT, channels=3, normalization='Pixel intensity / 255.0', noise_reduction='Gaussian Blur (3 x 3)', class_counts={n:counts[n] for n in Config.TARGET_CLASSES}, samples=samples, histogram=dict(image_id=sample['id'],class_name=sample['class_name'],bins=bins,original=before,processed=after), records=records, elapsed_seconds=round(time.perf_counter()-start,3), parallel_workers=workers, charts=[], chart_errors=[])
    save_stage('preprocessing', result)
    clear_from('train-test-split')
    return result


def get_processed_record(image_id):
    data = require_stage('preprocessing')
    return next((r for r in data['records'] if r['id']==image_id), None)
