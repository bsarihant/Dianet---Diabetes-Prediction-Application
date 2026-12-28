import base64
import hashlib
import hmac
import json
import os
import time
from typing import Dict, Optional, Tuple

SESSION_COOKIE_NAME = "dianet_session"
SESSION_TTL_SECONDS = 60 * 60 * 24 * 7  # 7 days
PBKDF2_ITERATIONS = 120_000


def _get_signing_secret() -> bytes:
    """Return HMAC signing key from env, or stable demo fallback for stateless Vercel cold starts."""
    configured = os.getenv("DIANET_SESSION_SECRET", "").strip()
    if configured:
        return configured.encode("utf-8")
    # Stable across serverless invocations within the same deployment/project when no secret env is set.
    project_hint = os.getenv("VERCEL_PROJECT_ID", "dianet-local-demo")
    return hashlib.sha256(f"dianet-demo-signing-v1:{project_hint}".encode("utf-8")).digest()


def _hash_password(password: str, salt_hex: str) -> str:
    salt = bytes.fromhex(salt_hex)
    dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, PBKDF2_ITERATIONS)
    return dk.hex()


def verify_password(password: str, salt_hex: str, expected_hash_hex: str) -> bool:
    actual = _hash_password(password, salt_hex)
    return hmac.compare_digest(actual, expected_hash_hex)


def is_custom_secret_configured() -> bool:
    return bool(os.getenv("DIANET_SESSION_SECRET", "").strip())


# Salted PBKDF2-HMAC-SHA256 demo accounts (no plaintext passwords stored in the registry)
DEMO_ACCOUNTS: Dict[str, Dict[str, str]] = {
    "patient@dianet.ai": {
        "name": "Alex Rivera",
        "role": "Patient",
        "salt": "4f8a2b1c9d3e7f0a6b5c4d3e2f1a0b9c",
        "password_hash": _hash_password("DiaNet#2026", "4f8a2b1c9d3e7f0a6b5c4d3e2f1a0b9c"),
    },
    "doctor@dianet.ai": {
        "name": "Dr. Maya Lin",
        "role": "Clinician",
        "salt": "9a1b2c3d4e5f60718293a4b5c6d7e8f0",
        "password_hash": _hash_password("Clinic#2026", "9a1b2c3d4e5f60718293a4b5c6d7e8f0"),
    },
}


def _b64url_encode(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


def _b64url_decode(encoded: str) -> bytes:
    padding = "=" * (-len(encoded) % 4)
    return base64.urlsafe_b64decode(encoded + padding)


def create_session_token(
    email: str,
    name: str,
    role: str,
    session_type: str = "demo_account",
) -> Tuple[str, int]:
    """Create an HMAC-SHA256 signed stateless session token."""
    now = int(time.time())
    expires_at = now + SESSION_TTL_SECONDS
    payload = {
        "sub": email.strip().lower(),
        "name": name.strip(),
        "role": role,
        "iat": now,
        "exp": expires_at,
        "typ": session_type,
    }
    payload_bytes = json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8")
    payload_b64 = _b64url_encode(payload_bytes)
    sig = hmac.new(_get_signing_secret(), payload_b64.encode("ascii"), hashlib.sha256).digest()
    sig_b64 = _b64url_encode(sig)
    return f"{payload_b64}.{sig_b64}", expires_at


def verify_session_token(token: Optional[str]) -> Optional[Dict[str, object]]:
    """Verify signature and expiration of a session token; returns payload dict or None."""
    if not token or "." not in token or len(token) > 2048:
        return None
    parts = token.split(".")
    if len(parts) != 2:
        return None
    payload_b64, sig_b64 = parts
    expected_sig = hmac.new(
        _get_signing_secret(), payload_b64.encode("ascii"), hashlib.sha256
    ).digest()
    expected_sig_b64 = _b64url_encode(expected_sig)
    if not hmac.compare_digest(sig_b64, expected_sig_b64):
        return None
    try:
        payload = json.loads(_b64url_decode(payload_b64).decode("utf-8"))
        if not isinstance(payload, dict):
            return None
        exp = int(payload.get("exp", 0))
        if exp <= int(time.time()):
            return None
        return payload
    except Exception:
        return None


def authenticate_demo_user(email: str, password: str) -> Optional[Dict[str, str]]:
    normalized = email.strip().lower()
    record = DEMO_ACCOUNTS.get(normalized)
    if not record:
        return None
    if not verify_password(password, record["salt"], record["password_hash"]):
        return None
    return {
        "email": normalized,
        "name": record["name"],
        "role": record["role"],
    }


def make_initials(name: str) -> str:
    tokens = [part[0].upper() for part in name.strip().split() if part]
    if not tokens:
        return "U"
    return "".join(tokens[:2])
