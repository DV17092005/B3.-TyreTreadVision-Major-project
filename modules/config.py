import os
from pathlib import Path


class Config:

    # ==================================================
    # PROJECT INFORMATION
    # ==================================================

    PROJECT_NAME = "TyreTreadVision"

    PROJECT_TITLE = (
        "Vehicle Fleet Tyre Tread Condition "
        "Monitoring and Wear Inferences"
    )


    # ==================================================
    # PROJECT ROOT DIRECTORY
    # ==================================================

    BASE_DIR = Path(__file__).resolve().parent.parent

    ROOT_DIR = BASE_DIR


    # ==================================================
    # APPLICATION DIRECTORIES
    # ==================================================

    MODULE_FOLDER = BASE_DIR / "modules"

    TEMPLATE_FOLDER = BASE_DIR / "templates"

    STATIC_FOLDER = BASE_DIR / "static"

    DATASET_FOLDER = BASE_DIR / "Dataset"

    _configured_data_dir = os.environ.get("DATA_DIR")
    DATABASE_FOLDER = BASE_DIR / "database"
    if _configured_data_dir:
        _data_dir_candidate = Path(_configured_data_dir)
        try:
            _data_dir_candidate.mkdir(parents=True, exist_ok=True)
            DATABASE_FOLDER = _data_dir_candidate
        except (OSError, PermissionError):
            DATABASE_FOLDER = BASE_DIR / "database"

    MODEL_FOLDER = BASE_DIR / "models"

    UPLOAD_FOLDER = BASE_DIR / "uploads"

    PROCESSED_FOLDER = BASE_DIR / "processed"

    FEATURE_FOLDER = BASE_DIR / "features"

    RESULT_FOLDER = BASE_DIR / "results"


    # ==================================================
    # MULTIMEDIA DIRECTORIES
    # ==================================================

    IMAGE_FOLDER = STATIC_FOLDER / "images"

    VIDEO_FOLDER = STATIC_FOLDER / "videos"

    GIF_FOLDER = STATIC_FOLDER / "gifs"

    CSS_FOLDER = STATIC_FOLDER / "css"

    PLOT_FOLDER = STATIC_FOLDER / "plots"


    # ==================================================
    # LMDB DATABASE CONFIGURATION
    # ==================================================

    LMDB_PATH = DATABASE_FOLDER / "tyre_database"

    # Maximum LMDB map size: 1 GB

    LMDB_MAP_SIZE = 1024 * 1024 * 1024


    # ==================================================
    # FLASK APPLICATION CONFIGURATION
    # ==================================================

    DEBUG = True

    TESTING = False

    HOST = "127.0.0.1"

    PORT = 5000


    # Secret key is loaded from LMDB in app.py

    SECRET_KEY = None


    # Maximum upload size: exactly 100 MB

    MAX_CONTENT_LENGTH = 100 * 1024 * 1024


    # ==================================================
    # SESSION SECURITY CONFIGURATION
    # ==================================================

    SESSION_COOKIE_NAME = "tyretreadvision_session"

    SESSION_COOKIE_HTTPONLY = True

    SESSION_COOKIE_SAMESITE = "Lax"

    SESSION_COOKIE_SECURE = False


    # ==================================================
    # CSRF SECURITY CONFIGURATION
    # ==================================================

    WTF_CSRF_ENABLED = True

    WTF_CSRF_TIME_LIMIT = 3600


    # ==================================================
    # SUPPORTED IMAGE FORMATS
    # ==================================================

    ALLOWED_EXTENSIONS = {

        "jpg",

        "jpeg",

        "png",

        "bmp",

        "webp",

        "tif",

        "tiff"

    }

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
    # DATASET TARGET CONFIGURATION
    # ==================================================

    TARGET_COLUMN = "Tyre_Condition"

    TARGET_CLASSES = [

        "NEW",

        "SERVICEABLE",

        "UNUSABLE"

    ]

    NUM_CLASSES = 3


    # ==================================================
    # TARGET CLASS LABEL ENCODING
    # ==================================================

    CLASS_MAPPING = {

        "NEW": 0,

        "SERVICEABLE": 1,

        "UNUSABLE": 2

    }


    # Reverse label mapping for prediction

    REVERSE_CLASS_MAPPING = {

        0: "NEW",

        1: "SERVICEABLE",

        2: "UNUSABLE"

    }


    # ==================================================
    # TARGET CLASS COLOUR CONFIGURATION
    # ==================================================

    CLASS_COLORS = {

        "NEW": "#4678B8",

        "SERVICEABLE": "#C48A36",

        "UNUSABLE": "#C65B61"

    }


    # ==================================================
    # TARGET CLASS DESCRIPTION
    # ==================================================

    CLASS_DESCRIPTIONS = {

        "NEW": (

            "Represents the new tyre condition "
            "category of the image dataset."

        ),

        "SERVICEABLE": (

            "Represents tyre images associated "
            "with the serviceable condition category."

        ),

        "UNUSABLE": (

            "Represents tyre images associated "
            "with severe deterioration or the "
            "unusable condition category."

        )

    }


    # ==================================================
    # IMAGE PREPROCESSING CONFIGURATION
    # ==================================================

    IMAGE_WIDTH = 224

    IMAGE_HEIGHT = 224

    IMAGE_CHANNELS = 3

    IMAGE_SIZE = (

        IMAGE_HEIGHT,

        IMAGE_WIDTH

    )


    # Gaussian noise reduction

    GAUSSIAN_KERNEL = (3, 3)

    GAUSSIAN_SIGMA = 0.5


    # Pixel intensity normalization

    NORMALIZATION_FACTOR = 255.0


    # ==================================================
    # TRAIN-TEST SPLIT CONFIGURATION
    # ==================================================

    TRAIN_SIZE = 0.80

    TEST_SIZE = 0.20

    RANDOM_STATE = 42


    # ==================================================
    # SPARSE MIXER TRANSFORMER CONFIGURATION
    # ==================================================

    PATCH_SIZE = 16

    EMBEDDING_DIM = 128

    NUM_HEADS = 4

    NUM_LAYERS = 2

    SPARSE_TOP_K = 32

    FEATURE_DIM = 64

    DROPOUT_RATE = 0.1


    # Number of visual patches

    NUM_PATCHES = (

        (IMAGE_HEIGHT // PATCH_SIZE)

        * (IMAGE_WIDTH // PATCH_SIZE)

    )


    # ==================================================
    # SMT TRAINING CONFIGURATION
    # ==================================================

    SMT_EPOCHS = 5

    SMT_BATCH_SIZE = 16

    SMT_LEARNING_RATE = 0.0003

    SMT_WEIGHT_DECAY = 0.0001

    SMT_GRADIENT_CLIP = 1.0


    # ==================================================
    # EXISTING CLASSIFICATION MODELS
    # ==================================================

    EXISTING_MODELS = [

        "QDA",

        "NC",

        "GP"

    ]


    # ==================================================
    # PROPOSED CLASSIFICATION MODEL
    # ==================================================

    PROPOSED_MODEL = "SparseMixELM"


    # ==================================================
    # ALL CLASSIFICATION MODELS
    # ==================================================

    AVAILABLE_MODELS = [

        "QDA",

        "NC",

        "GP",

        "SparseMixELM"

    ]

    MODEL_NAMES = {

        "QDA": (

            "Quadratic Discriminant Analysis"

        ),

        "NC": (

            "Nearest Centroid"

        ),

        "GP": (

            "Gaussian Process"

        ),

        "SparseMixELM": (

            "Sparse Mixer Extreme Learning Machine"

        )

    }


    # ==================================================
    # CLASSIFICATION MODEL COLOURS
    # ==================================================

    MODEL_COLORS = {

        "QDA": "#547DB7",

        "NC": "#B77A32",

        "GP": "#8795AD",

        "SparseMixELM": "#7964AF"

    }


    # ==================================================
    # QUADRATIC DISCRIMINANT ANALYSIS CONFIGURATION
    # ==================================================

    QDA_REG_PARAM = 0.2


    # ==================================================
    # NEAREST CENTROID CONFIGURATION
    # ==================================================

    NC_METRIC = "euclidean"


    # ==================================================
    # GAUSSIAN PROCESS CONFIGURATION
    # ==================================================

    GP_LENGTH_SCALE = 1.0

    GP_MAX_ITER_PREDICT = 100

    GP_MAX_PER_CLASS = 200  # Legacy setting; main training uses all records.

    # Feature policy is versioned to prevent old SMT-only artifacts being reused.
    FEATURE_POLICY = "hog_lbp_smt_v1"
    MODEL_FEATURE_METHODS = {"QDA": "HOG", "NC": "LBP", "GP": "HOG", "SparseMixELM": "SMT"}
    HOG_PCA_COMPONENTS = 64
    # Optional classifier-only experiment; its results are stored separately.
    ENABLE_SHARED_SMT_COMPARISON = False


    # ==================================================
    # EXTREME LEARNING MACHINE CONFIGURATION
    # ==================================================

    ELM_HIDDEN_NEURONS = 256

    ELM_REGULARIZATION = 0.001

    ELM_ACTIVATION = "tanh"


    # ==================================================
    # PLOTLY VISUALIZATION CONFIGURATION
    # ==================================================

    PLOT_TEMPLATE = "plotly_white"
    PLOTLY_TEMPLATE = PLOT_TEMPLATE

    PLOT_WIDTH = 1050

    PLOT_HEIGHT = 550

    PLOT_SCALE = 1.5

    PLOT_FORMAT = "png"

    PLOT_BACKGROUND = "#F8F5EF"

    CHART_BACKGROUND = "#FFFFFF"

    CHART_FONT_COLOR = "#343A43"


    # ==================================================
    # APPLICATION COLOUR CONFIGURATION
    # ==================================================

    PRIMARY_COLOR = "#A4512D"

    SECONDARY_COLOR = "#DBA77D"

    BACKGROUND_COLOR = "#E3E7ED"

    SURFACE_COLOR = "#F1EBE2"

    GRAPHITE_COLOR = "#343A43"

    VIOLET_COLOR = "#7964AF"

    BLUE_COLOR = "#547DB7"

    AMBER_COLOR = "#B77A32"

    CORAL_COLOR = "#BE535B"


    # ==================================================
    # PIPELINE STAGE CONFIGURATION
    # ==================================================

    RESEARCH_STAGES = [

        "dataset",

        "preprocessing",

        "train-test-split",

        "feature-extraction",

        "model-training",

        "model-comparison"

    ]


    # ==================================================
    # CREATE REQUIRED APPLICATION DIRECTORIES
    # ==================================================

    @classmethod
    def create_directories(cls):

        directories = [

            cls.MODULE_FOLDER,

            cls.TEMPLATE_FOLDER,

            cls.STATIC_FOLDER,

            cls.DATASET_FOLDER,

            cls.DATABASE_FOLDER,

            cls.LMDB_PATH,

            cls.MODEL_FOLDER,

            cls.UPLOAD_FOLDER,

            cls.PROCESSED_FOLDER,

            cls.FEATURE_FOLDER,

            cls.RESULT_FOLDER,

            cls.IMAGE_FOLDER,

            cls.VIDEO_FOLDER,

            cls.GIF_FOLDER,

            cls.CSS_FOLDER,

            cls.PLOT_FOLDER

        ]


        for directory in directories:

            directory.mkdir(

                parents=True,

                exist_ok=True

            )