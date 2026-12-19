from flask import (
    Flask,
    render_template,
    send_file,
    abort,
    redirect,
    url_for,
    flash
)

from datetime import datetime
from modules.config import Config
from flask_wtf.csrf import CSRFProtect
from flask import request
import os

from modules.database import (
    init_db,
    get_secret_key
)

from modules.auth import (
    auth_bp,
    register_commands
)

from modules.admin import admin_bp
from modules.user import user_bp

# Initialize Flask

app = Flask(__name__)

app.config.from_object(Config)
app.config["MAX_CONTENT_LENGTH"] = 100 * 1024 * 1024

Config.create_directories()


# Initialize LMDB

init_db()


# Session configuration

app.secret_key = get_secret_key()

app.config.update(

    SESSION_COOKIE_HTTPONLY=True,

    SESSION_COOKIE_SAMESITE="Lax",

    SESSION_COOKIE_SECURE=False

)

csrf = CSRFProtect(app)


@app.errorhandler(413)
def upload_too_large(_error):
    if request.path.startswith("/user/workspace/prediction"):
        flash("Image exceeds the 100 MB upload limit.", "danger")
        return redirect(url_for("user.inspection_module", section="prediction"))
    return "Image exceeds the 100 MB upload limit.", 413



app.register_blueprint(auth_bp)

app.register_blueprint(admin_bp)

app.register_blueprint(user_bp)



app.add_url_rule(
    "/login",
    endpoint="login",
    build_only=True
)

app.add_url_rule(
    "/register",
    endpoint="register",
    build_only=True
)


# Register administrator creation command

register_commands(app)


# ==================================================
# TARGET CLASS INFORMATION
# ==================================================

CLASS_INFORMATION = [

    {
        "name": "NEW",
        "number": "01",
        "label": "New Tyre Condition",
        "description": (
            "Represents new tyre images characterized by "
            "visible tread patterns and comparatively "
            "unworn surface structures."
        ),
        "color": "#4678B8",
        "style": "new"
    },

    {
        "name": "SERVICEABLE",
        "number": "02",
        "label": "Serviceable Tyre Condition",
        "description": (
            "Represents tyre images exhibiting surface "
            "wear within the serviceable category "
            "of the image dataset."
        ),
        "color": "#C48A36",
        "style": "serviceable"
    },

    {
        "name": "UNUSABLE",
        "number": "03",
        "label": "Unusable Tyre Condition",
        "description": (
            "Represents tyre images associated with "
            "severe tread deterioration or unusable "
            "condition labels."
        ),
        "color": "#C65B61",
        "style": "unusable"
    }

]


# ==================================================
# MACHINE LEARNING MODEL INFORMATION
# ==================================================

MODEL_INFORMATION = [

    {
        "short_name": "QDA",

        "full_name": (
            "Quadratic Discriminant Analysis"
        ),

        "description": (
            "A statistical classification model that "
            "identifies tyre condition categories using "
            "class-specific covariance structures and "
            "quadratic decision boundaries."
        ),

        "type": "Existing Model"
    },

    {
        "short_name": "NC",

        "full_name": "Nearest Centroid",

        "description": (
            "A distance-based classification model that "
            "compares extracted tyre image features "
            "with representative class centroids."
        ),

        "type": "Existing Model"
    },

    {
        "short_name": "GP",

        "full_name": "Gaussian Process",

        "description": (
            "A kernel-based probabilistic classification "
            "model that identifies relationships between "
            "numerical tyre tread feature representations."
        ),

        "type": "Existing Model"
    },

    {
        "short_name": "SparseMixELM",

        "full_name": (
            "Sparse Mixer Extreme Learning Machine"
        ),

        "description": (
            "The proposed classification framework combines "
            "Sparse Mixer Transformer visual feature "
            "extraction with an Extreme Learning Machine "
            "classification architecture."
        ),

        "type": "Proposed Model"
    }

]


# ==================================================
# RESEARCH METHODOLOGY INFORMATION
# ==================================================

METHODOLOGY_INFORMATION = [

    {
        "number": "01",
        "title": "Image Dataset",
        "description": (
            "Load tyre tread images from NEW, "
            "SERVICEABLE and UNUSABLE directories."
        )
    },

    {
        "number": "02",
        "title": "Image Preprocessing",
        "description": (
            "Perform image resizing, noise reduction "
            "and pixel intensity normalization."
        )
    },

    {
        "number": "03",
        "title": "Train-Test Split",
        "description": (
            "Partition the dataset into training and "
            "testing subsets for reliable model evaluation."
        )
    },

    {
        "number": "04",
        "title": "SMT Feature Extraction",
        "description": (
            "Extract numerical representations from "
            "image patches through sparse visual mixing."
        )
    },

    {
        "number": "05",
        "title": "Model Classification",
        "description": (
            "Train and evaluate QDA, NC, GP "
            "and SparseMixELM classification models."
        )
    },

    {
        "number": "06",
        "title": "Wear Inferences",
        "description": (
            "Identify tyre condition categories and "
            "provide condition-based maintenance guidance."
        )
    }

]


# ==================================================
# DATASET IMAGE RETRIEVAL
# ==================================================

def get_dataset_sample(class_name):

    if class_name not in Config.TARGET_CLASSES:

        return None

    class_folder = Config.DATASET_FOLDER / class_name

    if not class_folder.is_dir():

        return None

    supported_formats = {

        ".jpg",
        ".jpeg",
        ".png",
        ".webp",
        ".bmp"

    }

    for image_path in sorted(class_folder.rglob("*")):

        if (

            image_path.is_file()

            and image_path.suffix.lower()
            in supported_formats

            and not image_path.name.startswith(".")

            and image_path.resolve().is_relative_to(
                class_folder.resolve()
            )

        ):

            return image_path

    # The delivered archive retains processed images but not raw originals.
    from modules.dataset import read_stage
    from modules.preprocessing import processed_path
    saved = read_stage('preprocessing')
    if saved:
        for record in saved['records']:
            if record['class_name'] == class_name:
                candidate = processed_path(record)
                if candidate.is_file():
                    return candidate
    return None


# ==================================================
# STATIC MEDIA VALIDATION
# ==================================================

def media_exists(relative_path):

    file_path = Config.STATIC_FOLDER / relative_path

    return (
        file_path.is_file()
        and file_path.stat().st_size > 0
    )


# ==================================================
# GLOBAL TEMPLATE VARIABLES
# ==================================================

@app.context_processor
def inject_global_variables():

    return {

        "project_name": Config.PROJECT_NAME,

        "project_title": Config.PROJECT_TITLE,

        "current_year": datetime.now().year

    }


# ==================================================
# HOME PAGE
# ==================================================

@app.route("/")
def index():

    classes = []

    for class_info in CLASS_INFORMATION:

        item = class_info.copy()

        sample_image = get_dataset_sample(
            item["name"]
        )

        item["has_image"] = sample_image is not None

        classes.append(item)


    # Homepage multimedia configuration

    media = {

        "hero_image": media_exists(
            "images/tyre_hero.jpg"
        ),

        "hero_video": media_exists(
            "videos/tyre_hero.mp4"
        ),

        "maintenance_video": media_exists(
            "videos/tyre_service.mp4"
        ),

        "maintenance_gif": media_exists(
            "gifs/tyre_surface.gif"
        ),

        "new_image": (
            get_dataset_sample("NEW") is not None
        )

    }


    return render_template(

        "index.html",

        classes=classes,

        models=MODEL_INFORMATION,

        methodology=METHODOLOGY_INFORMATION,

        media=media,

        image_width=Config.IMAGE_WIDTH,

        image_height=Config.IMAGE_HEIGHT,

        patch_size=Config.PATCH_SIZE,

        feature_dim=Config.FEATURE_DIM,

        patch_count=(
            (Config.IMAGE_WIDTH // Config.PATCH_SIZE)
            * (Config.IMAGE_HEIGHT // Config.PATCH_SIZE)
        )

    )


# ==================================================
# DATASET IMAGE PREVIEW
# ==================================================

@app.route("/dataset-preview/<class_name>")
def dataset_preview(class_name):

    if class_name not in Config.TARGET_CLASSES:

        abort(404)

    image_path = get_dataset_sample(class_name)

    if image_path is None:

        abort(404)

    return send_file(image_path)



# ==================================================
# RUN FLASK APPLICATION
# ==================================================

if __name__ == "__main__":

    app.run(

        host="0.0.0.0",

        port=int(os.environ.get("PORT", "5000")),

        debug=os.environ.get("FLASK_DEBUG", "0") == "1"

    )