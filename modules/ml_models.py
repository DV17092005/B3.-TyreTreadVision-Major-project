"""Train end-to-end HOG/QDA, LBP/NC, HOG/GP and SMT/SparseMixELM pipelines."""
import time
import uuid
import warnings
import joblib
import numpy as np
from scipy.spatial.distance import cdist
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import QuadraticDiscriminantAnalysis
from sklearn.neighbors import NearestCentroid
from sklearn.gaussian_process import GaussianProcessClassifier
from sklearn.gaussian_process.kernels import RBF
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             confusion_matrix, classification_report, roc_curve, auc)
from modules.config import Config
from modules.dataset import require_stage, save_stage, clear_from
from modules.sparse_mix_elm import SparseMixELM


def get_models(hog_components=64, shared_smt=False):
    classifiers = {
        "QDA": QuadraticDiscriminantAnalysis(reg_param=Config.QDA_REG_PARAM),
        "NC": NearestCentroid(metric="euclidean"),
        "GP": GaussianProcessClassifier(kernel=1.0 * RBF(length_scale=Config.GP_LENGTH_SCALE),
                   optimizer=None, max_iter_predict=Config.GP_MAX_ITER_PREDICT,
                   random_state=Config.RANDOM_STATE),
        "SparseMixELM": SparseMixELM(hidden_neurons=Config.ELM_HIDDEN_NEURONS,
                   regularization=Config.ELM_REGULARIZATION, random_state=Config.RANDOM_STATE)
    }
    models = {}
    for name, classifier in classifiers.items():
        steps = [("scaler", StandardScaler())]
        if not shared_smt and Config.MODEL_FEATURE_METHODS[name] == "HOG":
            # Reduce covariance/kernel cost. Fitted only on training rows.
            steps.extend([("pca", PCA(n_components=hog_components, svd_solver="randomized",
                        random_state=Config.RANDOM_STATE)), ("pca_scaler", StandardScaler())])
        steps.append(("classifier", classifier))
        models[name] = Pipeline(steps)
    return models


def load_feature_dataset():
    metadata = require_stage("feature-extraction")
    split = require_stage("train-test-split")
    root = Config.FEATURE_FOLDER.resolve()
    path = (root / metadata["feature_file"]).resolve()
    if not path.is_relative_to(root) or not path.is_file():
        raise ValueError("Feature dataset unavailable. Re-run Feature Extraction.")
    with np.load(path, allow_pickle=False) as dataset:
        y_train, y_test = dataset["y_train"], dataset["y_test"]
        features = {"SMT": (dataset["X_train"], dataset["X_test"]),
                    "HOG": (dataset["hog_train"], dataset["hog_test"]),
                    "LBP": (dataset["lbp_train"], dataset["lbp_test"])}
        for part, labels in (("train", y_train), ("test", y_test)):
            records = split[f"{part}_records"]
            if not np.array_equal(dataset[f"{part}_ids"], [r["id"] for r in records]) or not np.array_equal(labels, [r["label"] for r in records]):
                raise ValueError("Feature rows do not match the saved partition. Re-run Feature Extraction.")
    expected = set(Config.CLASS_MAPPING.values())
    if y_train.ndim != 1 or y_test.ndim != 1 or set(y_train) != expected or set(y_test) != expected:
        raise ValueError("All target classes must occur in both partitions.")
    for method, (train, test) in features.items():
        if (train.ndim != 2 or test.ndim != 2 or train.shape[1] != test.shape[1]
                or len(train) != len(y_train) or len(test) != len(y_test)
                or not np.isfinite(train).all() or not np.isfinite(test).all()):
            raise ValueError(f"Invalid {method} feature arrays.")
    return features, y_train, y_test, metadata


def evaluate_model(y_true, y_pred):

    labels = [

        Config.CLASS_MAPPING[name]

        for name in Config.TARGET_CLASSES

    ]


    # Accuracy

    accuracy = accuracy_score(
        y_true,
        y_pred
    )


    # Macro Precision

    precision = precision_score(

        y_true,

        y_pred,

        labels=labels,

        average="macro",

        zero_division=0

    )


    # Macro Recall

    recall = recall_score(

        y_true,

        y_pred,

        labels=labels,

        average="macro",

        zero_division=0

    )


    # Macro F1-Score

    f1 = f1_score(

        y_true,

        y_pred,

        labels=labels,

        average="macro",

        zero_division=0

    )


    # Confusion Matrix

    matrix = confusion_matrix(

        y_true,

        y_pred,

        labels=labels

    )


    # Individual Classification Report

    report = classification_report(

        y_true,

        y_pred,

        labels=labels,

        target_names=Config.TARGET_CLASSES,

        output_dict=True,

        zero_division=0

    )


    return {

        "accuracy": float(accuracy),

        "precision": float(precision),

        "recall": float(recall),

        "f1": float(f1),

        "confusion_matrix": matrix.tolist(),

        "classification_report": report

    }


# ==================================================
# GENERATE MODEL CLASS SCORES
# ==================================================

def model_scores(model, X):

    classifier = model.named_steps[
        "classifier"
    ]




    # Apply trained feature normalization

    scaled_features = model[:-1].transform(X)


    # ==============================================
    # NEAREST CENTROID SCORES
    # ==============================================

    if isinstance(classifier, NearestCentroid):

        scores = -cdist(

            scaled_features,

            classifier.centroids_,

            metric="euclidean"

        )

        score_type = (
            "Negative centroid distance"
        )


    # ==============================================
    # QDA AND GP PROBABILITY ESTIMATES
    # ==============================================

    elif hasattr(classifier, "predict_proba"):

        scores = classifier.predict_proba(
            scaled_features
        )

        score_type = (
            "Model probability estimate "
            "(not independently calibrated)"
        )


    # ==============================================
    # SPARSEMIXELM DECISION SCORES
    # ==============================================

    elif hasattr(classifier, "decision_function"):

        scores = classifier.decision_function(
            scaled_features
        )

        score_type = (
            "ELM decision score "
            "(not a probability)"
        )

    else:

        raise ValueError(
            "Continuous model scores are unavailable."
        )


    # Arrange scores in the configured target order

    class_order = [

        list(classifier.classes_).index(

            Config.CLASS_MAPPING[name]

        )

        for name in Config.TARGET_CLASSES

    ]

    scores = np.asarray(
        scores,
        dtype=float
    )


    if scores.ndim != 2:

        raise ValueError(
            "Invalid model score dimensions."
        )


    scores = scores[:, class_order]


    if not np.isfinite(scores).all():

        raise ValueError(
            "Model returned non-finite class scores."
        )


    return scores, score_type


# ==================================================
# MULTICLASS ROC CURVE CALCULATION
# ==================================================

def roc_results(model, X, y):

    scores, score_type = model_scores(
        model,
        X
    )

    curves = {}

    auc_values = []


    # Calculate one-vs-rest ROC for each class

    for index, class_name in enumerate(
        Config.TARGET_CLASSES
    ):

        target_label = Config.CLASS_MAPPING[
            class_name
        ]

        binary_truth = (

            y == target_label

        ).astype(int)


        # False-positive and true-positive rates

        fpr, tpr, _ = roc_curve(

            binary_truth,

            scores[:, index]

        )


        # Area under the ROC curve

        auc_score = float(

            auc(fpr, tpr)

        )


        curves[class_name] = {

            "fpr": fpr.tolist(),

            "tpr": tpr.tolist(),

            "auc": auc_score

        }

        auc_values.append(
            auc_score
        )


    macro_auc = float(
        np.mean(auc_values)
    )


    return {

        "roc": curves,

        "macro_auc": macro_auc,

        "score_type": score_type

    }




def train_models():
    features, y_train, y_test, metadata = load_feature_dataset()
    # Keep QDA covariance dimension below the smallest class size; same HOG
    # projection size for GP. This is a sample-size/computation rule, not a score target.
    hog_components = min(Config.HOG_PCA_COMPONENTS, features["HOG"][0].shape[1],
                         min(np.count_nonzero(y_train == c) for c in np.unique(y_train)) - 1)
    if hog_components < 1:
        raise ValueError("Insufficient training examples for HOG covariance estimation.")
    models = get_models(hog_components)
    start = time.perf_counter()
    run_id = uuid.uuid4().hex
    directory = Config.MODEL_FOLDER / run_id
    directory.mkdir(parents=True, exist_ok=True)
    rows = []
    for name, model in models.items():
        method = Config.MODEL_FEATURE_METHODS[name]
        train, test = features[method]
        row = {"name": name, "full_name": Config.MODEL_NAMES[name],
               "feature_method": method, "feature_dim": int(train.shape[1]),
               "train_samples": len(train), "test_samples": len(test)}
        if method == "HOG":
            row["classifier_feature_dim"] = int(hog_components)
        else:
            row["classifier_feature_dim"] = int(train.shape[1])
        captured = []
        print(f"\nTraining {name} model...", flush=True)
        try:
            with warnings.catch_warnings(record=True) as captured:
                warnings.simplefilter("always")
                t = time.perf_counter()
                model.fit(train, y_train)
                row["training_seconds"] = round(time.perf_counter()-t, 4)
                t = time.perf_counter()
                predicted = model.predict(test)
                row["prediction_seconds"] = round(time.perf_counter()-t, 4)
                row.update(evaluate_model(y_test, predicted))
                row.update(roc_results(model, test, y_test))
            path = directory / f"{name}.joblib"
            joblib.dump(model, path)
            row.update(status="completed", model_file=path.relative_to(Config.MODEL_FOLDER).as_posix(),
                       predictions=predicted.astype(int).tolist())
            print(f"{name} Accuracy: {row['accuracy'] * 100:.2f}%", flush=True)
            print(f"Precision: {row['precision'] * 100:.2f}% | Recall: {row['recall'] * 100:.2f}% | F1: {row['f1'] * 100:.2f}% | Macro ROC-AUC: {row['macro_auc']:.4f}")
            print("Confusion Matrix:")
            print(np.asarray(row["confusion_matrix"]), flush=True)
        except Exception as exc:
            row.update(status="failed", error=f"{type(exc).__name__}: {exc}"[:500])
            print(f"{name} training failed: {exc}", flush=True)
        row["warnings"] = [str(item.message)[:250] for item in captured]
        rows.append(row)
    successful = [r for r in rows if r["status"] == "completed"]
    best = max((r["accuracy"] for r in successful), default=None)
    winners = [r["name"] for r in successful if r["accuracy"] == best]
    # Optional shared-SMT classifier comparison, separate from deployed pipelines.
    shared = {"status": "disabled"}
    if Config.ENABLE_SHARED_SMT_COMPARISON:
        shared = {"status": "completed", "feature_method": "SMT", "models": []}
        train, test = features["SMT"]
        for name, model in get_models(shared_smt=True).items():
            try:
                model.fit(train, y_train)
                row = {"name": name, "status": "completed"}
                row.update(evaluate_model(y_test, model.predict(test)))
                row.update(roc_results(model, test, y_test))
            except Exception as exc:
                row = {"name": name, "status": "failed", "error": str(exc)[:500]}
            shared["models"].append(row)
    result = {"run_id": run_id, "feature_policy": Config.FEATURE_POLICY,
              "feature_run_id": metadata["run_id"], "smt_checkpoint": metadata["checkpoint"],
              "feature_file": metadata["feature_file"], "train_count": len(y_train),
              "test_count": len(y_test), "feature_dim": features["SMT"][0].shape[1],
              "target_classes": Config.TARGET_CLASSES, "class_mapping": Config.CLASS_MAPPING,
              "true_labels": y_test.astype(int).tolist(), "models": rows,
              "completed_models": len(successful), "failed_models": len(rows)-len(successful),
              "best_model": winners[0] if winners else None, "best_models": winners,
              "best_accuracy": best, "model_feature_methods": Config.MODEL_FEATURE_METHODS,
              "comparison_type": "end-to-end feature extraction and classifier pipelines",
              "shared_smt_comparison": shared,
              "comparison_table": [{"model": r["name"], **{k: r[k] for k in
                    ("feature_method", "accuracy", "precision", "recall", "f1", "macro_auc", "training_seconds")}} for r in successful],
              "total_seconds": round(time.perf_counter()-start, 3)}
    print("\nHighest accuracy model(s): " + (", ".join(winners) or "None"), flush=True)
    clear_from("model-training")
    return save_stage("model-training", result)
