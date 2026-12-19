import re
import click

from functools import wraps

from flask import (
    Blueprint,
    render_template,
    request,
    redirect,
    url_for,
    session,
    flash,
    g,
    abort
)

from modules.database import (
    register_user,
    verify_user,
    get_user_by_email,
    create_admin
)


# ==================================================
# AUTHENTICATION BLUEPRINT
# ==================================================

auth_bp = Blueprint("auth", __name__)


# ==================================================
# FLEET USER REGISTRATION FIELDS
# ==================================================

REGISTRATION_FIELDS = [

    {
        "name": "full_name",
        "label": "Full Name",
        "type": "text",
        "placeholder": "Enter your full name"
    },

    {
        "name": "email",
        "label": "Email Address",
        "type": "email",
        "placeholder": "Enter your email address"
    },

    {
        "name": "mobile",
        "label": "Mobile Number",
        "type": "tel",
        "placeholder": "Enter your mobile number"
    },

    {
        "name": "organization",
        "label": "Organization / Fleet Company",
        "type": "text",
        "placeholder": "Enter organization name"
    },

    {
        "name": "designation",
        "label": "Designation",
        "type": "select",
        "options": [
            "Fleet Manager",
            "Vehicle Inspector",
            "Maintenance Engineer",
            "Transport Operator",
            "Tyre Technician",
            "Researcher",
            "Other"
        ]
    },

    {
        "name": "employee_id",
        "label": "Employee / Operator ID",
        "type": "text",
        "placeholder": "Enter employee or operator ID"
    },

    {
        "name": "fleet_size",
        "label": "Fleet Size",
        "type": "number",
        "min": 0,
        "max": 100000,
        "placeholder": "Enter number of vehicles"
    },

    {
        "name": "vehicle_type",
        "label": "Primary Vehicle Type",
        "type": "select",
        "options": [
            "Passenger Car",
            "Light Commercial Vehicle",
            "Heavy Commercial Vehicle",
            "Truck",
            "Bus",
            "Mixed Fleet",
            "Other"
        ]
    },

    {
        "name": "region",
        "label": "Operating Region",
        "type": "text",
        "placeholder": "Enter operating region"
    },

    {
        "name": "experience",
        "label": "Fleet Management Experience (Years)",
        "type": "number",
        "min": 0,
        "max": 70,
        "placeholder": "Enter years of experience"
    },

    {
        "name": "inspection_frequency",
        "label": "Tyre Inspection Frequency",
        "type": "select",
        "options": [
            "Daily",
            "Weekly",
            "Monthly",
            "Quarterly",
            "Before Every Trip",
            "As Required"
        ]
    },

    {
        "name": "tyre_brand",
        "label": "Primary Tyre Brand",
        "type": "text",
        "placeholder": "Enter primary tyre brand"
    },

    {
        "name": "address",
        "label": "Company Address",
        "type": "textarea",
        "placeholder": "Enter complete company address"
    }

]


# ==================================================
# EMAIL VALIDATION
# ==================================================

def valid_email(email):

    return bool(

        email.isascii()

        and len(email) <= 254

        and re.fullmatch(
            r"[^@\s]+@[^@\s]+\.[^@\s]+",
            email
        )

    )


# ==================================================
# PASSWORD VALIDATION
# ==================================================

def valid_password(password):

    return 10 <= len(password) <= 128


# ==================================================
# MOBILE NUMBER VALIDATION
# ==================================================

def valid_mobile(mobile):

    normalized_mobile = re.sub(
        r"[\s()+-]",
        "",
        mobile
    )

    return bool(
        re.fullmatch(
            r"[0-9]{10,15}",
            normalized_mobile
        )
    )


# ==================================================
# LOAD AUTHENTICATED USER
# ==================================================

@auth_bp.before_app_request
def load_logged_in_user():

    g.account = None

    email = session.get("email")

    if not email:

        return

    account = get_user_by_email(email)

    # Validate account existence and access status

    if (

        account is None

        or account.get("status") != "approved"

        or account.get("id") != session.get("user_id")

        or account.get("role") != session.get("role")

    ):

        session.clear()

        return

    g.account = account


# ==================================================
# ROLE-BASED ACCESS CONTROL
# ==================================================

def role_required(required_role):

    def decorator(function):

        @wraps(function)
        def wrapper(*args, **kwargs):

            if g.account is None:

                flash(
                    "Please login to access the application.",
                    "warning"
                )

                return redirect(
                    url_for(
                        "auth.login",
                        role=required_role
                    )
                )

            if g.account.get("role") != required_role:

                abort(403)

            return function(*args, **kwargs)

        return wrapper

    return decorator


# ==================================================
# ROLE-BASED DASHBOARD REDIRECTION
# ==================================================

def dashboard_redirect(account):

    if account["role"] == "admin":

        return redirect(
            url_for("admin.dashboard")
        )

    return redirect(
        url_for("user.dashboard")
    )


# ==================================================
# USER REGISTRATION
# ==================================================

@auth_bp.route(
    "/register",
    methods=["GET", "POST"]
)
def register():

    # Redirect already authenticated users

    if g.account is not None:

        return dashboard_redirect(g.account)

    values = {}

    errors = []

    if request.method == "POST":

        # ==========================================
        # VALIDATE PERSONAL AND FLEET INFORMATION
        # ==========================================

        for field in REGISTRATION_FIELDS:

            name = field["name"]

            label = field["label"]

            value = request.form.get(
                name,
                ""
            ).strip()

            values[name] = value

            # Required field validation

            if not value:

                errors.append(
                    f"{label} is required."
                )

                continue


            # Dropdown field validation

            if field["type"] == "select":

                if value not in field["options"]:

                    errors.append(
                        f"Invalid selection for {label}."
                    )


            # Numerical field validation

            elif field["type"] == "number":

                try:

                    number = int(value)

                    if not (
                        field["min"]
                        <= number
                        <= field["max"]
                    ):

                        errors.append(
                            f"{label} must be between "
                            f"{field['min']} and "
                            f"{field['max']}."
                        )

                except ValueError:

                    errors.append(
                        f"{label} must be a valid number."
                    )


            # Text field validation

            else:

                max_length = (

                    500

                    if field["type"] == "textarea"

                    else 254

                )

                if len(value) > max_length:

                    errors.append(
                        f"{label} exceeds the allowed length."
                    )


        # ==========================================
        # EMAIL VALIDATION
        # ==========================================

        email = values.get(
            "email",
            ""
        ).lower()

        values["email"] = email

        if not valid_email(email):

            errors.append(
                "Please enter a valid email address."
            )


        # ==========================================
        # MOBILE VALIDATION
        # ==========================================

        mobile = values.get(
            "mobile",
            ""
        )

        if not valid_mobile(mobile):

            errors.append(
                "Please enter a valid mobile number "
                "containing 10 to 15 digits."
            )

        else:

            values["mobile"] = re.sub(
                r"[\s()+-]",
                "",
                mobile
            )


        # ==========================================
        # PASSWORD VALIDATION
        # ==========================================

        password = request.form.get(
            "password",
            ""
        )

        confirm_password = request.form.get(
            "confirm_password",
            ""
        )

        if not valid_password(password):

            errors.append(
                "Password must contain between "
                "10 and 128 characters."
            )

        if password != confirm_password:

            errors.append(
                "Password and Confirm Password "
                "do not match."
            )


        # ==========================================
        # STORE USER RECORD IN LMDB
        # ==========================================

        if not errors:

            success, message = register_user(
                values,
                password
            )

            if success:

                flash(
                    "Registration completed successfully. "
                    "Your account is awaiting administrator "
                    "approval.",
                    "success"
                )

                return redirect(
                    url_for(
                        "auth.login",
                        role="user"
                    )
                )

            errors.append(message)


    return render_template(

        "register.html",

        fields=REGISTRATION_FIELDS,

        values=values,

        errors=errors

    )


# ==================================================
# ADMIN AND USER LOGIN
# ==================================================

@auth_bp.route(
    "/login",
    methods=["GET", "POST"]
)
def login():

    # Redirect authenticated accounts

    if g.account is not None:

        return dashboard_redirect(g.account)


    # Determine role from homepage login button

    selected_role = request.args.get(
        "role",
        "user"
    )

    if selected_role not in {"admin", "user"}:

        selected_role = "user"

    email = ""


    if request.method == "POST":

        email = request.form.get(
            "email",
            ""
        ).strip().lower()

        password = request.form.get(
            "password",
            ""
        )

        submitted_role = request.form.get(
            "role",
            ""
        )

        # ==========================================
        # VALIDATE LOGIN INPUTS
        # ==========================================

        if (

            not valid_email(email)

            or not password

            or len(password) > 128

            or submitted_role not in {"admin", "user"}

        ):

            flash(
                "Please enter valid login credentials "
                "and select an account role.",
                "danger"
            )

            return render_template(

                "login.html",

                selected_role=selected_role,

                email=email

            )

        selected_role = submitted_role


        # ==========================================
        # VERIFY LMDB CREDENTIALS
        # ==========================================

        account = verify_user(
            email,
            password
        )

        if (

            account is None

            or account.get("role") != selected_role

        ):

            flash(
                "Invalid email address, password "
                "or account role.",
                "danger"
            )


        # ==========================================
        # ACCOUNT STATUS VERIFICATION
        # ==========================================

        elif account.get("status") != "approved":

            status_messages = {

                "pending": (
                    "Your account is awaiting "
                    "administrator approval."
                ),

                "rejected": (
                    "Your registration has been "
                    "rejected by the administrator."
                ),

                "revoked": (
                    "Your account access has been "
                    "revoked by the administrator."
                )

            }

            flash(

                status_messages.get(

                    account.get("status"),

                    "Your account is currently unavailable."

                ),

                "warning"

            )


        # ==========================================
        # CREATE AUTHENTICATED SESSION
        # ==========================================

        else:

            session.clear()

            session["email"] = account["email"]

            session["user_id"] = account["id"]

            session["role"] = account["role"]

            flash(

                f"Welcome, {account['full_name']}. "
                "Login successful.",

                "success"

            )

            return dashboard_redirect(account)


    return render_template(

        "login.html",

        selected_role=selected_role,

        email=email

    )


# ==================================================
# USER AND ADMIN LOGOUT
# ==================================================

@auth_bp.route(
    "/logout",
    methods=["POST"]
)
def logout():

    session.clear()

    flash(

        "You have been logged out successfully.",

        "info"

    )

    return redirect(
        url_for("index")
    )


# ==================================================
# ADMINISTRATOR CREATION THROUGH CMD
# ==================================================

def register_commands(app):

    @app.cli.command("create-admin")
    def create_admin_command():

        click.echo(
            "\nTyreTreadVision Administrator Setup\n"
        )

        full_name = click.prompt(
            "Administrator full name"
        ).strip()

        email = click.prompt(
            "Administrator email"
        ).strip().lower()

        password = click.prompt(

            "Administrator password",

            hide_input=True,

            confirmation_prompt=True

        )


        # Validate administrator name

        if not full_name or len(full_name) > 254:

            raise click.ClickException(
                "Enter a valid administrator name."
            )


        # Validate administrator email

        if not valid_email(email):

            raise click.ClickException(
                "Invalid administrator email address."
            )


        # Validate administrator password

        if not valid_password(password):

            raise click.ClickException(
                "Password must contain "
                "10 to 128 characters."
            )


        # Create administrator in LMDB

        success, message = create_admin(

            full_name,

            email,

            password

        )

        if not success:

            raise click.ClickException(message)


        click.echo(

            "\nAdministrator account "
            "created successfully.\n"

        )