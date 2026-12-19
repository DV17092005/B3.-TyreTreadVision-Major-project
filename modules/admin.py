from io import BytesIO

from flask import (
    Blueprint,
    render_template,
    redirect,
    url_for,
    request,
    flash,
    abort,
    send_file,
    current_app
)

from modules.auth import role_required

from modules.database import (
    get_all_users,
    get_user_statistics,
    update_user_status,
    delete_user
)

from modules.research import (
    RESEARCH_STAGES,
    get_research_context,
    execute_research
)

from modules.dataset import (
    read_stage,
    get_image_record,
    source_path,
    load_rgb_image
)

from modules.preprocessing import (
    get_processed_record,
    processed_path
)


# ==================================================
# ADMIN BLUEPRINT
# ==================================================

admin_bp = Blueprint(
    "admin",
    __name__,
    url_prefix="/admin"
)


# ==================================================
# ADMIN RESEARCH MODULES
# ==================================================

RESEARCH_MODULES = {

    "dataset": {
        "title": "Dataset Overview",
        "description": (
            "Load the complete tyre image dataset "
            "and analyze target class distribution."
        )
    },

    "preprocessing": {
        "title": "Image Preprocessing",
        "description": (
            "Perform image resizing, noise reduction "
            "and normalization."
        )
    },

    "feature-extraction": {
        "title": "Feature Extraction",
        "description": (
            "Extract visual representations for "
            "the classification pipelines."
        )
    },

    "train-test-split": {
        "title": "Train-Test Split",
        "description": (
            "Display training and testing dataset "
            "partitions for classification evaluation."
        )
    },

    "model-training": {
        "title": "Model Training",
        "description": (
            "Train QDA, NC, GP and the proposed "
            "SparseMixELM classification models."
        )
    },

    "model-comparison": {
        "title": "Model Comparison",
        "description": (
            "Compare classification metrics, confusion "
            "matrices, ROC curves and identify the "
            "highest accuracy model."
        )
    }

}


# ==================================================
# ADMIN NAVIGATION
# ==================================================

@admin_bp.context_processor
def admin_navigation():

    nav_items = [

        {
            "label": "Dashboard",
            "number": "00",
            "url": url_for("admin.dashboard")
        },

        {
            "label": "Manage Users",
            "number": "01",
            "url": url_for("admin.manage_users")
        }

    ]

    for index, (key, module) in enumerate(
        RESEARCH_MODULES.items(),
        start=2
    ):

        nav_items.append({

            "label": module["title"],

            "number": f"{index:02d}",

            "url": url_for(
                "admin.research_module",
                section=key
            )

        })

    return {

        "nav_items": nav_items,

        "portal_role": "admin",

        "portal_name": "Research Administration",

        "dashboard_template": "admin/base.html"

    }


# ==================================================
# ADMIN DASHBOARD
# ==================================================

@admin_bp.route("/dashboard")
@role_required("admin")
def dashboard():

    statistics = get_user_statistics()

    return render_template(

        "admin/dashboard.html",

        statistics=statistics,

        research_modules=RESEARCH_MODULES

    )


# ==================================================
# MANAGE REGISTERED USERS
# ==================================================

@admin_bp.route("/manage-users")
@role_required("admin")
def manage_users():

    users = get_all_users()

    selected_status = request.args.get(
        "status",
        "all"
    )

    allowed_statuses = {

        "all",
        "pending",
        "approved",
        "rejected",
        "revoked"

    }

    if selected_status not in allowed_statuses:

        selected_status = "all"

    if selected_status != "all":

        users = [

            user for user in users

            if user.get("status") == selected_status

        ]

    return render_template(

        "admin/manage_users.html",

        users=users,

        selected_status=selected_status,

        statistics=get_user_statistics()

    )


# ==================================================
# APPROVE / REJECT / REVOKE / DELETE USERS
# ==================================================

@admin_bp.route(
    "/manage-users/action",
    methods=["POST"]
)
@role_required("admin")
def user_action():

    email = request.form.get(
        "email",
        ""
    ).strip().lower()

    action = request.form.get(
        "action",
        ""
    )

    status_mapping = {

        "approve": "approved",

        "reject": "rejected",

        "revoke": "revoked",

        "pending": "pending"

    }

    if (
        not email
        or not email.isascii()
        or len(email) > 254
    ):

        flash(
            "A valid user email is required.",
            "danger"
        )

    elif action in status_mapping:

        success, message = update_user_status(

            email,

            status_mapping[action]

        )

        flash(

            message,

            "success" if success else "danger"

        )

    elif action == "delete":

        if request.form.get(
            "confirm_delete"
        ) != "yes":

            flash(
                "Please confirm user deletion.",
                "warning"
            )

        else:

            success, message = delete_user(email)

            flash(

                message,

                "success" if success else "danger"

            )

    else:

        flash(
            "Invalid user management operation.",
            "danger"
        )

    return redirect(
        url_for("admin.manage_users")
    )


# ==================================================
# RESEARCH ERROR HANDLING
# ==================================================

def display_research_error(section, error):

    module = RESEARCH_MODULES.get(
        section,
        {}
    )

    title = module.get(
        "title",
        section
    )

    error_type = type(error).__name__

    error_message = str(error)


    # Print complete traceback in CMD

    current_app.logger.exception(

        "%s processing failed: %s: %s",

        title,

        error_type,

        error_message

    )


    # Display detailed error during local development

    if current_app.debug:

        flash(

            f"{title} failed: "
            f"{error_type}: {error_message}",

            "danger"

        )

    elif isinstance(error, ValueError):

        flash(

            f"{title}: {error_message}",

            "danger"

        )

    else:

        flash(

            f"{title} processing failed. "
            "Check the CMD terminal for details.",

            "danger"

        )


# ==================================================
# MODEL COMPARISON
# ==================================================

def model_comparison():

    # Regenerate analytical charts

    if request.method == "POST":

        try:

            result = execute_research(

                "model-training",

                "charts"

            )

            if result.get("chart_errors"):

                flash(

                    "Some Plotly charts could not "
                    "be exported.",

                    "warning"

                )

            else:

                flash(

                    "Model comparison charts "
                    "generated successfully.",

                    "success"

                )

        except Exception as error:

            display_research_error(

                "model-comparison",

                error

            )

        return redirect(

            url_for(

                "admin.research_module",

                section="model-comparison"

            )

        )


    # Load existing model training results

    data = read_stage("model-training")

    models = []

    charts = []

    best = None

    winners = []


    # Identify successfully trained models

    if data:

        models = [

            model

            for model in data.get("models", [])

            if (

                model.get("status") == "completed"

                and model.get("accuracy") is not None

            )

        ]


        # Identify the highest accuracy model

        if models:

            best = max(

                model["accuracy"]

                for model in models

            )

            winners = [

                model["name"]

                for model in models

                if model["accuracy"] == best

            ]


        # Retrieve the model comparison graph

        charts = [

            chart

            for chart in data.get("charts", [])

            if "training_metrics" in chart.get(
                "path", ""
            )

        ]


    return render_template(

        "admin/model_comparison.html",

        data=data,

        models=models,

        best=best,

        winners=winners,

        charts=charts

    )


# ==================================================
# ADMIN RESEARCH WORKSPACE
# ==================================================

@admin_bp.route(
    "/workspace/<section>",
    methods=["GET", "POST"]
)
@role_required("admin")
def research_module(section):

    # ==============================================
    # MODEL COMPARISON WORKSPACE
    # ==============================================

    if section == "model-comparison":

        return model_comparison()


    # ==============================================
    # VALIDATE RESEARCH MODULE
    # ==============================================

    if section not in RESEARCH_STAGES:

        abort(404)


    # ==============================================
    # EXECUTE RESEARCH PROCESSING
    # ==============================================

    if request.method == "POST":

        action = request.form.get(
            "action",
            "run"
        )

        try:

            print("\n" + "=" * 60)

            print(
                "TYRETREADVISION RESEARCH PROCESSING"
            )

            print("=" * 60)

            print(f"Research Module : {section}")

            print(f"Requested Action: {action}")

            print("=" * 60, flush=True)


            # Execute selected research operation

            result = execute_research(

                section,

                action

            )


            # ======================================
            # MODEL TRAINING STATUS
            # ======================================

            if section == "model-training":

                models = result.get(
                    "models",
                    []
                )

                completed_models = [

                    model

                    for model in models

                    if model.get("status") == "completed"

                ]

                failed_models = [

                    model

                    for model in models

                    if model.get("status") == "failed"

                ]

                if not completed_models:

                    flash(

                        "No classification models trained "
                        "successfully. Review the errors "
                        "on the Model Training page.",

                        "danger"

                    )

                elif failed_models:

                    flash(

                        f"{len(completed_models)} models "
                        f"completed successfully and "
                        f"{len(failed_models)} models failed.",

                        "warning"

                    )

                elif result.get("chart_errors"):

                    flash(

                        "Model training completed, but "
                        "some analytical charts could "
                        "not be generated.",

                        "warning"

                    )

                else:

                    flash(

                        "All classification models "
                        "trained successfully."

                        if action == "run"

                        else "Model charts generated successfully.",

                        "success"

                    )


            # ======================================
            # PLOTLY CHART GENERATION STATUS
            # ======================================

            elif result.get("chart_errors"):

                flash(

                    "Processing completed, but some "
                    "Plotly charts could not be exported.",

                    "warning"

                )


            # ======================================
            # DATASET PROCESSING STATUS
            # ======================================

            elif section == "dataset" and action == "run":

                total_images = result.get(

                    "total_count",

                    result.get(
                        "discovered_count",
                        0
                    )

                )

                flash(

                    f"Dataset loaded successfully. "
                    f"Total images: {total_images}.",

                    "success"

                )


            # ======================================
            # PREPROCESSING STATUS
            # ======================================

            elif (
                section == "preprocessing"
                and action == "run"
            ):

                processed_count = result.get(
                    "processed_count",
                    0
                )

                flash(

                    f"Image preprocessing completed "
                    f"successfully for "
                    f"{processed_count} images.",

                    "success"

                )


            # ======================================
            # SMT FEATURE EXTRACTION STATUS
            # ======================================

            elif (
                section == "feature-extraction"
                and action == "run"
            ):

                flash(

                    "Feature extraction completed successfully.",

                    "success"

                )


            # ======================================
            # TRAIN-TEST SPLIT STATUS
            # ======================================

            elif (
                section == "train-test-split"
                and action == "run"
            ):

                flash(

                    "Train-test split prepared "
                    "successfully.",

                    "success"

                )


            # ======================================
            # CHART GENERATION SUCCESS
            # ======================================

            elif action == "charts":

                flash(

                    "Plotly analytical charts "
                    "generated successfully.",

                    "success"

                )


            # ======================================
            # GENERAL PROCESSING SUCCESS
            # ======================================

            else:

                flash(

                    "Research operation completed "
                    "successfully.",

                    "success"

                )


            print(

                f"{section} operation completed.",

                flush=True

            )


        # ==========================================
        # DETAILED ERROR HANDLING
        # ==========================================

        except Exception as error:

            display_research_error(

                section,

                error

            )


        return redirect(

            url_for(

                "admin.research_module",

                section=section

            )

        )


    # ==============================================
    # LOAD SAVED RESEARCH RESULTS
    # ==============================================

    context = get_research_context(section)

    template = RESEARCH_STAGES[section][
        "template"
    ]

    return render_template(

        template,

        **context

    )


# ==================================================
# DISPLAY ORIGINAL AND PREPROCESSED IMAGES
# ==================================================

@admin_bp.route(
    "/research-image/<image_type>/<image_id>"
)
@role_required("admin")
def research_image(image_type, image_id):

    # Validate image type

    if image_type not in {
        "original",
        "processed"
    }:

        abort(404)

    try:

        # ==========================================
        # ORIGINAL DATASET IMAGE
        # ==========================================

        if image_type == "original":

            record = get_image_record(
                image_id
            )

            if record is None:

                abort(404)

            path = source_path(

                record["relative_path"]

            )


        # ==========================================
        # PREPROCESSED IMAGE
        # ==========================================

        else:

            record = get_processed_record(
                image_id
            )

            if record is None:

                abort(404)

            path = processed_path(record)


        # Verify image file availability

        if not path.is_file():

            abort(404)


        # Load RGB image

        image = load_rgb_image(path)


        # Resize only the browser preview
        # Original image files remain unchanged

        image.thumbnail(
            (900, 900)
        )


        # Generate browser-compatible PNG image

        buffer = BytesIO()

        image.save(

            buffer,

            format="PNG",

            compress_level=1

        )

        buffer.seek(0)


    except (ValueError, OSError, SyntaxError):

        current_app.logger.exception(

            "Unable to display research image: %s",

            image_id

        )

        abort(404)


    return send_file(

        buffer,

        mimetype="image/png",

        max_age=0

    )