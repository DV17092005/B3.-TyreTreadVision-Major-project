import uuid
from collections import Counter
import numpy as np
from sklearn.model_selection import GroupShuffleSplit
from modules.config import Config
from modules.dataset import require_stage, save_stage, clear_from


def split_dataset():
    processed = require_stage('preprocessing')
    records = processed['records']
    if not 0 < Config.TEST_SIZE < 1:
        raise ValueError('TEST_SIZE must be between 0 and 1.')
    labels = np.array([r['label'] for r in records])
    groups = np.array([r['pixel_hash'] for r in records])
    expected = set(Config.CLASS_MAPPING.values())
    if set(labels) != expected:
        raise ValueError('Each target class must contain images.')
    if any(len(set(groups[labels == label])) < 2 for label in expected):
        raise ValueError('Every class requires at least two independent image groups for reliable train/test evaluation.')
    # Keep every record, but place identical processed content on one side only.
    # Choose a reproducible candidate close to the requested per-class ratio.
    splitter = GroupShuffleSplit(n_splits=256, test_size=Config.TEST_SIZE,
                                 random_state=Config.RANDOM_STATE)
    best = None
    target = Config.TEST_SIZE
    for train, test in splitter.split(labels, labels, groups):
        if set(labels[train]) != expected or set(labels[test]) != expected:
            continue
        score = abs(len(test)/len(records)-target) + sum(
            abs(np.sum(labels[test]==label)/np.sum(labels==label)-target)
            for label in expected) / len(expected)
        if best is None or score < best[0]:
            best = (score, train, test)
    if best is None:
        raise ValueError('Cannot create independent training and testing subsets containing every class. Add more independent tyre images.')
    _, train, test = best
    rng = np.random.default_rng(Config.RANDOM_STATE)
    rng.shuffle(train); rng.shuffle(test)
    train_records = [records[int(i)] for i in train]
    test_records = [records[int(i)] for i in test]
    assert not set(groups[train]).intersection(groups[test])
    assert len(train)+len(test)==len(records)
    tr = Counter(r['class_name'] for r in train_records)
    te = Counter(r['class_name'] for r in test_records)
    counts = {name:dict(total=tr[name]+te[name], train=tr[name], test=te[name])
              for name in Config.TARGET_CLASSES}
    result = dict(run_id=uuid.uuid4().hex, preprocessing_run_id=processed['run_id'],
                  total_count=len(records), train_count=len(train), test_count=len(test),
                  train_percentage=100*len(train)/len(records), test_percentage=100*len(test)/len(records),
                  random_state=Config.RANDOM_STATE, class_counts=counts,
                  train_records=train_records, test_records=test_records)
    save_stage('train-test-split',result)
    clear_from('feature-extraction')
    return result
