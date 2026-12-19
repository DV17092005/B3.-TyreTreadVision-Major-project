
from getpass import getpass
from werkzeug.security import (
    generate_password_hash,
    check_password_hash
)

from modules.database import (
    get_db,
    user_key,
    decode_record,
    encode_record,
    current_timestamp
)

email = "digvjgoud@gmail.com"

print("\nTyreTreadVision Admin Password Reset")

password = getpass("New password: ")
confirm = getpass("Confirm password: ")

if password != confirm:
    raise SystemExit("ERROR: Passwords do not match.")

if not 10 <= len(password) <= 128:
    raise SystemExit("ERROR: Password must be 10-128 characters.")

db = get_db()
key = user_key(email)

with db.begin(write=True) as txn:
    raw = txn.get(key)

    if raw is None:
        raise SystemExit("ERROR: Admin account not found.")

    account = decode_record(raw)

    if account.get("role") != "admin":
        raise SystemExit("ERROR: Account is not an admin.")

    new_hash = generate_password_hash(password)

    if not check_password_hash(new_hash, password):
        raise SystemExit("ERROR: Password verification failed.")

    account["password_hash"] = new_hash
    account["updated_at"] = current_timestamp()

    txn.put(key, encode_record(account))

print("\nSUCCESS: Password updated and verified.")
print("Admin email:", email)
print("Account role:", account["role"])
