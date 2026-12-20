"""Password-hash helpers for the single-account Streamlit login."""

import base64
import hashlib
import hmac
import secrets
from getpass import getpass

HASH_ALGORITHM = "pbkdf2_sha256"
HASH_ITERATIONS = 600_000
SALT_LENGTH = 16
HASH_LENGTH = 32
MAX_USERNAME_LENGTH = 128
MIN_PASSWORD_LENGTH = 12
MAX_PASSWORD_LENGTH = 1024
MIN_HASH_ITERATIONS = 100_000
MAX_HASH_ITERATIONS = 2_000_000


def hash_password(password: str) -> str:
    if not isinstance(password, str) or not (
        MIN_PASSWORD_LENGTH <= len(password) <= MAX_PASSWORD_LENGTH
    ):
        raise ValueError(
            f"Password must be at least {MIN_PASSWORD_LENGTH} characters and no "
            f"more than {MAX_PASSWORD_LENGTH} characters."
        )

    salt = secrets.token_bytes(SALT_LENGTH)
    digest = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        salt,
        HASH_ITERATIONS,
        dklen=HASH_LENGTH,
    )
    return "$".join(
        (
            HASH_ALGORITHM,
            str(HASH_ITERATIONS),
            _encode(salt),
            _encode(digest),
        )
    )


def validate_password_hash(encoded_hash: str) -> None:
    _parse_password_hash(encoded_hash)


def verify_password(password: str, encoded_hash: str) -> bool:
    if not isinstance(password, str) or len(password) > MAX_PASSWORD_LENGTH:
        return False

    iterations, salt, expected_digest = _parse_password_hash(encoded_hash)
    actual_digest = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        salt,
        iterations,
        dklen=len(expected_digest),
    )
    return hmac.compare_digest(actual_digest, expected_digest)


def authenticate_user(
    username: str,
    password: str,
    configured_username: str,
    encoded_hash: str,
) -> bool:
    username_matches = (
        isinstance(username, str)
        and len(username) <= MAX_USERNAME_LENGTH
        and hmac.compare_digest(
            username.encode("utf-8"),
            configured_username.encode("utf-8"),
        )
    )
    password_matches = verify_password(password, encoded_hash)
    return username_matches and password_matches


def _encode(value: bytes) -> str:
    return base64.urlsafe_b64encode(value).decode("ascii").rstrip("=")


def _decode(value: str) -> bytes:
    try:
        encoded = value.encode("ascii")
        padded = encoded + b"=" * (-len(encoded) % 4)
        return base64.b64decode(padded, altchars=b"-_", validate=True)
    except (UnicodeEncodeError, ValueError) as exc:
        raise ValueError("Invalid password-hash encoding.") from exc


def _parse_password_hash(encoded_hash: str) -> tuple[int, bytes, bytes]:
    if not isinstance(encoded_hash, str):
        raise ValueError("Invalid password-hash configuration.")

    parts = encoded_hash.split("$")
    if len(parts) != 4 or parts[0] != HASH_ALGORITHM:
        raise ValueError("Invalid password-hash configuration.")
    try:
        iterations = int(parts[1])
    except ValueError as exc:
        raise ValueError("Invalid password-hash configuration.") from exc
    if not MIN_HASH_ITERATIONS <= iterations <= MAX_HASH_ITERATIONS:
        raise ValueError("Invalid password-hash configuration.")

    salt = _decode(parts[2])
    expected_digest = _decode(parts[3])
    if len(salt) != SALT_LENGTH or len(expected_digest) != HASH_LENGTH:
        raise ValueError("Invalid password-hash configuration.")
    return iterations, salt, expected_digest


def main() -> None:
    password = getpass("New DocuMind login password (at least 12 characters): ")
    confirmation = getpass("Confirm password: ")
    if not hmac.compare_digest(password, confirmation):
        raise SystemExit("Passwords do not match.")
    try:
        print(hash_password(password))
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc


if __name__ == "__main__":
    main()
