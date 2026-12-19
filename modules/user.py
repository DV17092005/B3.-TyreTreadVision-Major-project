from flask import (
    Blueprint,
    render_template,
    url_for,
    g,
    abort
)

from modules.auth import (
    role_required,
    REGISTRATION_FIELDS
)


# ==================================================
# USER BLUEPRINT
# ==================================================

user_bp = Blueprint(
    "user",
    __name__,
    url_prefix="/user"
)


# ==================================================
# USER MODULES
# ==================================================

USER_MODULES = {

    "prediction": {

        "title": "Tyre Condition Prediction",

        "description": (
            "Upload tyre images and classify "
            "their visual condition using "
            "trained machine learning models."
        )

    },

    "prediction-history": {

        "title": "Prediction History",

        "description": (
            "Review previous tyre inspections, "
            "condition predictions and vehicle records."
        )

    },

    "maintenance": {

        "title": "Maintenance Inferences",

        "description": (
            "Review condition-based maintenance "
            "guidance and inspection recommendations."
        )

    }

}


# ==================================================
# USER NAVIGATION
# ==================================================

@user_bp.context_processor
def user_navigation():

    nav_items = [

        {

            "label": "Dashboard",

            "number": "00",

            "url": url_for("user.dashboard")

        }

    ]

    for index, (key, module) in enumerate(
        USER_MODULES.items(),
        start=1
    ):

        nav_items.append({

            "label": module["title"],

            "number": f"{index:02d}",

            "url": url_for(
                "user.inspection_module",
                section=key
            )

        })

    nav_items.append({

        "label": "User Profile",

        "number": "04",

        "url": url_for("user.profile")

    })

    return {

        "nav_items": nav_items,

        "portal_role": "user",

        "portal_name": "Fleet Inspection Workspace",

        "dashboard_template": "user/base.html"

    }


# ==================================================
# USER DASHBOARD
# ==================================================

@user_bp.route("/dashboard")
@role_required("user")
def dashboard():

    return render_template(

        "user/dashboard.html",

        account=g.account,

        user_modules=USER_MODULES

    )


# ==================================================
# USER PROFILE
# ==================================================

@user_bp.route("/profile")
@role_required("user")
def profile():

    return render_template(

        "user/profile.html",

        account=g.account,

        fields=REGISTRATION_FIELDS

    )


# Complete user inspection workflow.
from flask import request, redirect, flash, send_file, current_app
from werkzeug.utils import secure_filename
import shutil
from modules.config import Config
from modules.database import save_prediction, get_predictions, get_prediction
from modules.prediction import predict_image, available_models, safe_path, DISCLAIMER
from modules.tyre_validation import validate_tyre_upload

@user_bp.route('/workspace/<section>', methods=['GET','POST'])
@role_required('user')
def inspection_module(section):
    if section not in USER_MODULES:
        abort(404)
    account_id = g.account['id']
    if section == 'prediction':
        if request.method == 'POST':
            try:
                upload = request.files.get('image')
                vehicle_id = request.form.get('vehicle_id','').strip()
                position = request.form.get('position','').strip()
                if not upload or not vehicle_id or len(vehicle_id)>100 or position not in {'Front Left','Front Right','Rear Left','Rear Right','Other'}:
                    raise ValueError('Enter a vehicle identifier, tyre position and image.')
                safe_filename = secure_filename(upload.filename or "")
                if not safe_filename:
                    raise ValueError("Unsupported file. Please upload JPG, PNG, BMP, TIFF or WebP.")
                upload.stream.seek(0)
                raw = upload.stream.read(Config.MAX_CONTENT_LENGTH+1)
                actual_size_mb = len(raw) / (1024 * 1024)
                current_app.logger.info(
                    "Upload filename=%s size_bytes=%d size_mb=%.3f max_bytes=%d request_content_length=%s",
                    safe_filename,
                    len(raw),
                    actual_size_mb,
                    Config.MAX_CONTENT_LENGTH,
                    request.content_length,
                )
                if len(raw) > Config.MAX_CONTENT_LENGTH:
                    current_app.logger.warning(
                        "Upload rejected filename=%s size_bytes=%d reason=exceeds_100_mb",
                        safe_filename,
                        len(raw),
                    )
                    raise ValueError("Image exceeds the 100 MB upload limit.")
                validation = validate_tyre_upload(
                    raw,
                    filename=safe_filename,
                    mime_type=upload.mimetype,
                )
                if not validation.valid:
                    raise ValueError(validation.message)
                record, original, processed = predict_image(raw, request.form.get('model',''), vehicle_id, position)
                folder = Config.UPLOAD_FOLDER / account_id / record['id']
                folder.mkdir(parents=True, exist_ok=False)
                try:
                    original.thumbnail((1200,1200))
                    original.save(folder/'original.png', compress_level=1)
                    processed.save(folder/'processed.png', compress_level=1)
                    save_prediction(account_id, record)
                except Exception:
                    shutil.rmtree(folder, ignore_errors=True)
                    raise
                flash('Prediction saved successfully.', 'success')
                return redirect(url_for('user.inspection_module',section='prediction',result=record['id']))
            except ValueError as exc:
                flash(str(exc), 'danger')
            except Exception:
                current_app.logger.exception('Prediction failed')
                flash('Prediction failed. Check the terminal and trained model artifacts.', 'danger')
            return redirect(url_for('user.inspection_module',section='prediction'))
        result_id = request.args.get('result')
        result = get_prediction(account_id, result_id) if result_id else None
        if result_id and result is None:
            abort(404)
        models = available_models()
        return render_template('user/prediction.html', models=models,
                               model_names=Config.MODEL_NAMES,
                               expected_models=Config.AVAILABLE_MODELS,
                               result=result, disclaimer=DISCLAIMER)
    if request.method == 'POST':
        abort(405)
    history = get_predictions(account_id)
    template = 'user/prediction_history.html' if section == 'prediction-history' else 'user/maintenance.html'
    return render_template(template, history=history, disclaimer=DISCLAIMER)


@user_bp.route('/inspection-image/<prediction_id>/<kind>')
@role_required('user')
def inspection_image(prediction_id, kind):
    if kind not in {'original','processed'} or not get_prediction(g.account['id'], prediction_id):
        abort(404)
    try:
        path = safe_path(Config.UPLOAD_FOLDER, f"{g.account['id']}/{prediction_id}/{kind}.png")
    except ValueError:
        abort(404)
    return send_file(path, mimetype='image/png', max_age=0)
