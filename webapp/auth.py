"""EpiNexus accounts: Gmail address + an EpiNexus password, with a role chosen at sign-in.

Passwords are hashed (werkzeug scrypt/pbkdf2) and stored in users.json. This is the app's own
password, never the user's Google password. Optional real Google sign-in is enabled by setting
GOOGLE_CLIENT_ID; the ID token is verified with Google before an account is created or used.
"""
from __future__ import annotations

from datetime import datetime, timezone
from functools import wraps
import json
import os
import re
import threading
import urllib.parse
import urllib.request

from flask import Blueprint, jsonify, request, session
from werkzeug.security import check_password_hash, generate_password_hash

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)

USERS_PATH = os.environ.get("EPINEXUS_USERS", os.path.join(HERE, "users.json"))
ADMIN_CODE = os.environ.get("EPINEXUS_ADMIN_CODE", "PCCOE-2026")
GMAIL_ONLY = os.environ.get("EPINEXUS_GMAIL_ONLY", "1") != "0"
# PBKDF2 instead of scrypt: hashlib.scrypt is missing from macOS system Python (LibreSSL builds).
GOOGLE_CLIENT_ID = os.environ.get("GOOGLE_CLIENT_ID", "").strip()
ROLES = ("user", "admin")

EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}$")
GMAIL_DOMAINS = ("gmail.com", "googlemail.com")

bp = Blueprint("auth", __name__, url_prefix="/api/auth")
_lock = threading.RLock()


# ------------------------------------------------------------------ storage
def _load():
    try:
        with open(USERS_PATH, encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def _save(users):
    tmp = USERS_PATH + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(users, f, indent=2)
    os.replace(tmp, USERS_PATH)


def normalise_email(email):
    return str(email or "").strip().lower()


def email_problem(email):
    if not EMAIL_RE.match(email):
        return "Enter a valid email address, like name@gmail.com."
    if GMAIL_ONLY and email.split("@")[1] not in GMAIL_DOMAINS:
        return "Use a Gmail address (ending in @gmail.com)."
    return None


def public(user, role):
    return {"email": user["email"], "name": user.get("name") or user["email"].split("@")[0],
            "role": role, "roles": user.get("roles", ["user"]), "provider": user.get("provider", "password")}


def _start_session(user, role):
    session.clear()
    session["user"] = {"email": user["email"], "name": user.get("name"), "role": role}
    session.permanent = True


# ------------------------------------------------------------------ decorators
def current_user():
    return session.get("user")


def login_required(fn):
    @wraps(fn)
    def wrapper(*a, **kw):
        if not current_user():
            return jsonify(error="Sign in to continue."), 401
        return fn(*a, **kw)
    return wrapper


def admin_required(fn):
    @wraps(fn)
    def wrapper(*a, **kw):
        u = current_user()
        if not u:
            return jsonify(error="Sign in to continue."), 401
        if u.get("role") != "admin":
            return jsonify(error="This page is for admins only."), 403
        return fn(*a, **kw)
    return wrapper


# ------------------------------------------------------------------ routes
@bp.get("/config")
def config():
    return jsonify(google_client_id=GOOGLE_CLIENT_ID or None, gmail_only=GMAIL_ONLY)


@bp.get("/me")
def me():
    return jsonify(user=current_user())


@bp.post("/register")
def register():
    body = request.get_json(silent=True) or {}
    email = normalise_email(body.get("email"))
    password = str(body.get("password") or "")
    name = str(body.get("name") or "").strip()[:80]
    role = body.get("role") if body.get("role") in ROLES else "user"

    problem = email_problem(email)
    if problem:
        return jsonify(error=problem, field="email"), 400
    if len(password) < 8:
        return jsonify(error="Use at least 8 characters for your EpiNexus password.", field="password"), 400
    if role == "admin" and str(body.get("admin_code") or "").strip() != ADMIN_CODE:
        return jsonify(error="That admin access code isn't right. Ask your team lead for it.", field="admin_code"), 403

    with _lock:
        users = _load()
        if email in users:
            return jsonify(error="An account with this email already exists. Sign in instead.", field="email"), 409
        roles = ["user", "admin"] if role == "admin" else ["user"]
        users[email] = {"email": email, "name": name or None, "password_hash": generate_password_hash(password, method="pbkdf2:sha256", salt_length=16),
                        "roles": roles, "provider": "password", "created_at": datetime.now(timezone.utc).isoformat()}
        _save(users)
        user = users[email]
    _start_session(user, role)
    return jsonify(user=public(user, role)), 201


@bp.post("/login")
def login():
    body = request.get_json(silent=True) or {}
    email = normalise_email(body.get("email"))
    password = str(body.get("password") or "")
    role = body.get("role") if body.get("role") in ROLES else "user"
    with _lock:
        user = _load().get(email)
    if not user or not user.get("password_hash") or not check_password_hash(user["password_hash"], password):
        if user and user.get("provider") == "google" and not user.get("password_hash"):
            return jsonify(error="This account uses Google sign-in. Use the Google button instead."), 401
        return jsonify(error="That email and password don't match an EpiNexus account."), 401
    if role not in user.get("roles", ["user"]):
        return jsonify(error="This account isn't an admin. Sign in as a customer, or create an admin account with the access code.", field="role"), 403
    _start_session(user, role)
    return jsonify(user=public(user, role))


@bp.post("/google")
def google():
    """Verify a Google Identity Services ID token, then sign in (creating the account if new)."""
    if not GOOGLE_CLIENT_ID:
        return jsonify(error="Google sign-in isn't set up on this server."), 400
    body = request.get_json(silent=True) or {}
    role = body.get("role") if body.get("role") in ROLES else "user"
    token = str(body.get("credential") or "")
    try:
        url = "https://oauth2.googleapis.com/tokeninfo?" + urllib.parse.urlencode({"id_token": token})
        with urllib.request.urlopen(url, timeout=8) as r:
            info = json.load(r)
    except Exception:
        return jsonify(error="Google couldn't confirm that sign-in. Try again."), 401
    if info.get("aud") != GOOGLE_CLIENT_ID or str(info.get("email_verified")).lower() != "true":
        return jsonify(error="Google couldn't confirm that sign-in. Try again."), 401
    email = normalise_email(info.get("email"))
    with _lock:
        users = _load()
        user = users.get(email)
        if user is None:
            if role == "admin" and str(body.get("admin_code") or "").strip() != ADMIN_CODE:
                return jsonify(error="New admin accounts need the admin access code.", field="admin_code"), 403
            user = {"email": email, "name": info.get("name"), "password_hash": None,
                    "roles": ["user", "admin"] if role == "admin" else ["user"], "provider": "google",
                    "created_at": datetime.now(timezone.utc).isoformat()}
            users[email] = user
            _save(users)
        elif role == "admin" and "admin" not in user.get("roles", []):
            if str(body.get("admin_code") or "").strip() != ADMIN_CODE:
                return jsonify(error="This account isn't an admin. Enter the admin access code to upgrade it.", field="admin_code"), 403
            user["roles"] = ["user", "admin"]
            _save(users)
    _start_session(user, role)
    return jsonify(user=public(user, role))


@bp.post("/logout")
def logout():
    session.clear()
    return jsonify(ok=True)
