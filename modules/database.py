import json
import lmdb
import secrets
import uuid

from datetime import datetime, timezone

from werkzeug.security import (
    generate_password_hash,
    check_password_hash
)

from modules.config import Config


# ==================================================
# LMDB DATABASE INITIALIZATION
# ==================================================

_environment = None


def init_db():

    global _environment

    if _environment is None:

        Config.DATABASE_FOLDER.mkdir(
            parents=True,
            exist_ok=True
        )

        Config.LMDB_PATH.mkdir(
            parents=True,
            exist_ok=True
        )

        _environment = lmdb.open(
            str(Config.LMDB_PATH),
            map_size=Config.LMDB_MAP_SIZE,
            subdir=True,
            create=True,
            lock=True,
            max_readers=126
        )

        print(
            "LMDB database initialized successfully.",
            flush=True
        )

    return _environment


# ==================================================
# GET DATABASE CONNECTION
# ==================================================

def get_db():

    return init_db()


# ==================================================
# TIMESTAMP GENERATION
# ==================================================

def current_timestamp():

    return datetime.now(
        timezone.utc
    ).isoformat(timespec="seconds")


# ==================================================
# JSON ENCODING
# ==================================================

def encode_record(record):

    return json.dumps(
        record,
        ensure_ascii=False
    ).encode("utf-8")


# ==================================================
# JSON DECODING
# ==================================================

def decode_record(value):

    if value is None:

        return None

    return json.loads(
        value.decode("utf-8")
    )


# ==================================================
# USER DATABASE KEY
# ==================================================

def user_key(email):

    normalized_email = email.strip().lower()

    return f"user:{normalized_email}".encode("utf-8")


# ==================================================
# REMOVE SENSITIVE PASSWORD INFORMATION
# ==================================================

def public_user(user):

    if user is None:

        return None

    record = user.copy()

    record.pop("password_hash", None)

    record.pop("password", None)

    record.pop("confirm_password", None)

    return record


# ==================================================
# PERSISTENT FLASK SECRET KEY
# ==================================================

def get_secret_key():

    environment = get_db()

    key = b"settings:secret_key"

    with environment.begin(write=True) as txn:

        value = txn.get(key)

        if value is None:

            value = secrets.token_hex(
                32
            ).encode("utf-8")

            txn.put(key, value)

    return value.decode("utf-8")


# ==================================================
# CREATE ACCOUNT
# ==================================================

def create_account(profile, password, role="user"):

    if role not in {"admin", "user"}:

        return False, "Invalid account role."

    email = profile.get(
        "email", ""
    ).strip().lower()

    if not email or not email.isascii() or len(email) > 254:

        return False, "Invalid email address."

    if not 10 <= len(password) <= 128:

        return False, (
            "Password must contain "
            "10 to 128 characters."
        )

    record = profile.copy()

    record.update({

        "id": uuid.uuid4().hex,

        "email": email,

        "password_hash": generate_password_hash(
            password
        ),

        "role": role,

        "status": (
            "approved"
            if role == "admin"
            else "pending"
        ),

        "created_at": current_timestamp(),

        "updated_at": current_timestamp()

    })

    record.pop("password", None)

    record.pop("confirm_password", None)

    environment = get_db()

    with environment.begin(write=True) as txn:

        created = txn.put(

            user_key(email),

            encode_record(record),

            overwrite=False

        )

        if not created:

            return False, (
                "An account with this email "
                "already exists."
            )

    return True, "Account created successfully."


# ==================================================
# CREATE ADMINISTRATOR
# ==================================================

def create_admin(full_name, email, password):

    profile = {

        "full_name": full_name,

        "email": email,

        "designation": "System Administrator"

    }

    return create_account(

        profile,

        password,

        role="admin"

    )


# ==================================================
# REGISTER FLEET USER
# ==================================================

def register_user(profile, password):

    return create_account(

        profile,

        password,

        role="user"

    )


# ==================================================
# GET USER BY EMAIL
# ==================================================

def get_user_by_email(email):

    if not email:

        return None

    environment = get_db()

    with environment.begin() as txn:

        value = txn.get(
            user_key(email)
        )

        record = decode_record(value)

    return public_user(record)


# ==================================================
# VERIFY LOGIN CREDENTIALS
# ==================================================

def verify_user(email, password):

    environment = get_db()

    with environment.begin() as txn:

        value = txn.get(
            user_key(email)
        )

        record = decode_record(value)

    if record is None:

        return None

    password_hash = record.get(
        "password_hash"
    )

    if not password_hash:

        return None

    if not check_password_hash(
        password_hash,
        password
    ):

        return None

    return public_user(record)


# ==================================================
# RETRIEVE ALL REGISTERED USERS
# ==================================================

def get_all_users():

    environment = get_db()

    users = []

    with environment.begin() as txn:

        cursor = txn.cursor()

        for key, value in cursor:

            if not key.startswith(b"user:"):

                continue

            record = decode_record(value)

            if record.get("role") == "user":

                users.append(
                    public_user(record)
                )

    users.sort(

        key=lambda item: item.get(
            "created_at", ""
        ),

        reverse=True

    )

    return users


# ==================================================
# APPROVE / REJECT / REVOKE USER ACCOUNT
# ==================================================

def update_user_status(email, status):

    valid_statuses = {

        "pending",

        "approved",

        "rejected",

        "revoked"

    }

    if status not in valid_statuses:

        return False, "Invalid account status."

    if not email:

        return False, "Email address is required."

    environment = get_db()

    key = user_key(email)

    with environment.begin(write=True) as txn:

        value = txn.get(key)

        record = decode_record(value)

        if record is None:

            return False, "User account not found."

        if record.get("role") != "user":

            return False, (
                "Administrator accounts "
                "cannot be modified."
            )

        record["status"] = status

        record["updated_at"] = current_timestamp()

        txn.put(

            key,

            encode_record(record)

        )

    return True, (
        f"User account {status} successfully."
    )


# ==================================================
# DELETE USER ACCOUNT
# ==================================================

def delete_user(email):

    if not email:

        return False, "Email address is required."

    environment = get_db()

    key = user_key(email)

    with environment.begin(write=True) as txn:

        record = decode_record(
            txn.get(key)
        )

        if record is None:

            return False, "User account not found."

        if record.get("role") != "user":

            return False, (
                "Administrator accounts "
                "cannot be deleted."
            )

        txn.delete(key)

    return True, (
        "User account deleted successfully."
    )


# ==================================================
# ADMIN DASHBOARD USER STATISTICS
# ==================================================

def get_user_statistics():

    users = get_all_users()

    statistics = {

        "total": len(users),

        "approved": 0,

        "pending": 0,

        "rejected": 0,

        "revoked": 0

    }

    for user in users:

        status = user.get("status")

        if status in {
            "approved",
            "pending",
            "rejected",
            "revoked"
        }:

            statistics[status] += 1

    return statistics

# Prediction records are scoped by immutable account ID, not email.
def save_prediction(account_id, record):
    key = f"prediction:{account_id}:{record['id']}".encode('utf-8')
    with get_db().begin(write=True) as txn:
        if not txn.put(key, encode_record(record), overwrite=False):
            raise ValueError('Prediction ID already exists.')


def get_predictions(account_id):
    prefix = f'prediction:{account_id}:'.encode('utf-8')
    records = []
    with get_db().begin() as txn:
        cursor = txn.cursor()
        if cursor.set_range(prefix):
            for key, value in cursor:
                if not key.startswith(prefix):
                    break
                records.append(decode_record(value))
    return sorted(records, key=lambda r: (r['created_at'], r['id']), reverse=True)


def get_prediction(account_id, prediction_id):
    key = f'prediction:{account_id}:{prediction_id}'.encode('utf-8')
    with get_db().begin() as txn:
        return decode_record(txn.get(key))
