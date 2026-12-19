from threading import Lock
import time

from modules.dataset import (
    read_stage,
    require_stage,
    save_stage,
    scan_dataset
)

from modules.preprocessing import (
    preprocess_dataset
)

from modules.visualization import (
    export_stage_charts
)


# ==================================================
# RESEARCH STAGE CONFIGURATION
# ==================================================

RESEARCH_STAGES = {

    "dataset": {

        "title": "Dataset Overview",

        "action": "Analyze Dataset",

        "template": "admin/dataset.html",

        "prerequisite": None

    },


    "preprocessing": {

        "title": "Image Preprocessing",

        "action": "Start Preprocessing",

        "template": "admin/preprocessing.html",

        "prerequisite": "dataset"

    },


    "train-test-split": {

        "title": "Train-Test Split",

        "action": "Prepare / View Train-Test Split",

        "template": "admin/train_test_split.html",

        "prerequisite": "preprocessing"

    },


    "feature-extraction": {

        "title": "Feature Extraction",

        "action": "Extract Features",

        "template": "admin/feature_extraction.html",

        "prerequisite": "preprocessing"

    },


    "model-training": {

        "title": "Model Training",

        "action": "Train Classification Models",

        "template": "admin/model_training.html",

        "prerequisite": "feature-extraction"

    }

}


# ==================================================
# RESEARCH EXECUTION LOCK
# ==================================================

# Prevent multiple processing operations from
# running simultaneously in the Flask process.

research_lock = Lock()


# ==================================================
# LOAD RESEARCH PAGE CONTEXT
# ==================================================

def get_research_context(stage):

    if stage not in RESEARCH_STAGES:

        raise ValueError(
            "Invalid research module."
        )


    # Retrieve stage configuration

    info = RESEARCH_STAGES[stage]


    # Load previously saved processing results

    data = read_stage(stage)


    # Identify prerequisite module

    prerequisite = info["prerequisite"]


    # Check whether processing can be executed

    ready = (

        prerequisite is None

        or read_stage(prerequisite) is not None

    )


    # Retrieve generated Plotly charts

    charts = (

        data.get("charts", [])

        if data

        else []

    )


    # Retrieve chart export errors

    chart_errors = (

        data.get("chart_errors", [])

        if data

        else []

    )


    # Prepare template context

    from modules.config import Config
    original_available = bool(data and data.get("records") and all((Config.DATASET_FOLDER / r["relative_path"]).is_file() for r in data["records"])) if stage in {"dataset", "preprocessing"} else True
    return {
        "original_available": original_available,
        "stage": stage,

        "stage_info": info,

        "data": data,

        "ready": ready,

        "prerequisite": prerequisite,

        "charts": charts,

        "chart_errors": chart_errors

    }


# ==================================================
# GENERATE PLOTLY ANALYTICS
# ==================================================

def generate_research_charts(stage, result):

    start_time = time.perf_counter()

    print("\n" + "=" * 55)

    print("PLOTLY ANALYTICAL VISUALIZATION")

    print("=" * 55)

    print(

        f"Research Stage: {stage}",

        flush=True

    )


    # Generate charts using the visualization module

    charts, errors = export_stage_charts(

        stage,

        result

    )


    # Store chart information

    result["charts"] = charts

    result["chart_errors"] = errors


    # Calculate chart generation duration

    chart_seconds = round(

        time.perf_counter() - start_time,

        3

    )

    result["chart_generation_seconds"] = chart_seconds


    # Display chart generation summary

    print(

        f"Generated Charts : {len(charts)}",

        flush=True

    )

    print(

        f"Chart Errors     : {len(errors)}",

        flush=True

    )

    print(

        f"Generation Time  : {chart_seconds} seconds",

        flush=True

    )


    if errors:

        print("\nCHART EXPORT ERRORS")

        for error in errors:

            print(error, flush=True)

    print("=" * 55, flush=True)


    # Save generated chart metadata

    return save_stage(

        stage,

        result

    )


# ==================================================
# EXECUTE RESEARCH OPERATIONS
# ==================================================

def execute_research(stage, action="run"):

    # Validate the requested research module

    if stage not in RESEARCH_STAGES:

        raise ValueError(
            "Invalid research module."
        )


    # Validate requested action

    if action not in {"run", "charts"}:

        raise ValueError(
            "Invalid research processing action."
        )


    # Prevent simultaneous research execution

    if not research_lock.acquire(
        blocking=False
    ):

        raise ValueError(

            "Another research operation is already "

            "running. Complete that operation first."

        )


    try:

        # ==========================================
        # GENERATE CHARTS FROM SAVED RESULTS
        # ==========================================

        if action == "charts":

            result = require_stage(stage)

            return generate_research_charts(

                stage,

                result

            )


        # ==========================================
        # VALIDATE PREREQUISITE STAGE
        # ==========================================

        prerequisite = RESEARCH_STAGES[stage][
            "prerequisite"
        ]

        if prerequisite:

            require_stage(prerequisite)


        # ==========================================
        # STEP 1: DATASET ANALYSIS
        # ==========================================

        if stage == "dataset":

            result = scan_dataset()


            # Dataset metadata has already been saved.
            # Return immediately without generating
            # expensive Plotly charts.

            print(

                "Dataset results are ready.",

                flush=True

            )

            print(

                "Generate Plotly charts separately "

                "from the Dataset Overview page.",

                flush=True

            )

            return result


        # ==========================================
        # STEP 2: IMAGE PREPROCESSING
        # ==========================================

        elif stage == "preprocessing":

            print(

                "\nStarting image preprocessing...",

                flush=True

            )

            result = preprocess_dataset()


        # ==========================================
        # STEP 3: TRAIN-TEST SPLIT
        # ==========================================

        elif stage == "train-test-split":

            from modules.train_test_split import (
                split_dataset
            )

            print(

                "\nGenerating train-test split...",

                flush=True

            )

            result = read_stage("train-test-split") or split_dataset()


        # ==========================================
        # STEP 4: SMT FEATURE EXTRACTION
        # ==========================================

        elif stage == "feature-extraction":

            from modules.smt import (
                extract_features
            )

            print(

                "\nStarting Sparse Mixer Transformer...",

                flush=True

            )

            if read_stage('train-test-split') is None:
                from modules.train_test_split import split_dataset
                split_dataset()
            result = extract_features()


        # ==========================================
        # STEP 5: CLASSIFICATION MODEL TRAINING
        # ==========================================

        elif stage == "model-training":

            from modules.ml_models import (
                train_models
            )

            print(

                "\nStarting classification model training...",

                flush=True

            )

            result = train_models()


        else:

            raise ValueError(
                "Unsupported research stage."
            )


        # ==========================================
        # GENERATE CHARTS FOR OTHER RESEARCH STAGES
        # ==========================================

        if stage == "preprocessing":
            return result
        return generate_research_charts(stage, result)

    finally:

        # Release the execution lock even if
        # processing or chart generation fails.

        research_lock.release()