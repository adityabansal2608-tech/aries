"""Core infrastructure: config, SQLite access, password hashing, JWT auth, RBAC, audit log.

Production note: db/schema_postgres.sql contains the equivalent PostgreSQL + PostGIS schema.
SQLite is used here so the whole system runs with zero external services.
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import secrets
import sqlite3
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import jwt

# Load project-root .env without a third-party dependency. Explicit process
# environment variables always win over file values.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
_ENV_PATH = PROJECT_ROOT / ".env"
if _ENV_PATH.is_file():
    try:
        for _line in _ENV_PATH.read_text(encoding="utf-8").splitlines():
            _line = _line.strip()
            if not _line or _line.startswith("#") or "=" not in _line:
                continue
            _key, _value = _line.split("=", 1)
            _key, _value = _key.strip(), _value.strip().strip('"').strip("'")
            if _key:
                os.environ.setdefault(_key, _value)
    except OSError:
        pass

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.getenv("VAYU_DATA_DIR", BASE_DIR / "data"))
UPLOAD_DIR = DATA_DIR / "uploads"
DATA_DIR.mkdir(parents=True, exist_ok=True)
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

DB_PATH = Path(os.getenv("VAYU_DB_PATH", DATA_DIR / "vayu.db"))
def _jwt_secret() -> str:
    """Use VAYU_JWT_SECRET if set to a real value, else generate once and persist so restarts do not log everyone out."""
    v = os.getenv("VAYU_JWT_SECRET", "")
    if v and v != "change-me":
        return v
    f = DATA_DIR / "jwt.secret"
    try:
        if f.exists() and f.read_text().strip():
            return f.read_text().strip()
        f.write_text(secrets.token_hex(32))
        return f.read_text().strip()
    except OSError:
        return secrets.token_hex(32)


JWT_SECRET = _jwt_secret()
JWT_TTL_S = int(os.getenv("VAYU_JWT_TTL_S", "28800"))
INGEST_API_KEY = os.getenv("VAYU_INGEST_API_KEY", "dev-ingest-key-change-me")
DEFAULT_PASSWORD = os.getenv("VAYU_DEMO_PASSWORD", "vayu@demo")
MAX_UPLOAD_BYTES = int(os.getenv("VAYU_MAX_UPLOAD_BYTES", str(2_500_000)))

ROLES = ("admin", "officer", "inspector", "citizen")

_lock = threading.RLock()


class ApiError(Exception):
    def __init__(self, status: int, message: str, code: str = "error"):
        super().__init__(message)
        self.status, self.message, self.code = status, message, code


# --------------------------------------------------------------------------- db
def connect() -> sqlite3.Connection:
    con = sqlite3.connect(DB_PATH, check_same_thread=False, timeout=30)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA journal_mode=WAL")
    con.execute("PRAGMA foreign_keys=ON")
    return con


def q(sql: str, args: Iterable = ()) -> list[dict]:
    with _lock:
        con = connect()
        try:
            return [dict(r) for r in con.execute(sql, tuple(args)).fetchall()]
        finally:
            con.close()


def q1(sql: str, args: Iterable = ()) -> dict | None:
    rows = q(sql, args)
    return rows[0] if rows else None


def ex(sql: str, args: Iterable = ()) -> int:
    with _lock:
        con = connect()
        try:
            cur = con.execute(sql, tuple(args))
            con.commit()
            return cur.lastrowid
        finally:
            con.close()


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


# --------------------------------------------------------------------------- schema
SCHEMA = """
CREATE TABLE IF NOT EXISTS users(
  id INTEGER PRIMARY KEY AUTOINCREMENT, username TEXT UNIQUE NOT NULL, full_name TEXT NOT NULL,
  role TEXT NOT NULL CHECK(role IN ('admin','officer','inspector','citizen')),
  password_hash TEXT NOT NULL, phone TEXT, language TEXT DEFAULT 'en', active INTEGER DEFAULT 1);

CREATE TABLE IF NOT EXISTS kv(k TEXT PRIMARY KEY, v TEXT NOT NULL);

CREATE TABLE IF NOT EXISTS audit_log(
  id INTEGER PRIMARY KEY AUTOINCREMENT, ts_real TEXT NOT NULL, clock_h REAL, actor TEXT, role TEXT,
  action TEXT NOT NULL, entity TEXT, entity_id TEXT, details TEXT);

CREATE TABLE IF NOT EXISTS plans(
  id INTEGER PRIMARY KEY AUTOINCREMENT, zone_id TEXT NOT NULL, created_clock REAL, crossing_clock REAL,
  status TEXT NOT NULL DEFAULT 'draft', summary TEXT, forecast_json TEXT, sources_json TEXT,
  created_by TEXT, approved_by TEXT, approved_clock REAL, data_class TEXT DEFAULT 'simulated');

CREATE TABLE IF NOT EXISTS tasks(
  id INTEGER PRIMARY KEY AUTOINCREMENT, plan_id INTEGER, zone_id TEXT NOT NULL, category TEXT NOT NULL,
  title TEXT NOT NULL, description TEXT, offset_h REAL, due_clock REAL, priority TEXT DEFAULT 'medium',
  priority_reason TEXT, assignee_role TEXT, assignee TEXT, status TEXT NOT NULL DEFAULT 'unassigned',
  accepted_clock REAL, started_clock REAL, submitted_clock REAL, verified_clock REAL, on_time INTEGER,
  evidence_before TEXT, evidence_after TEXT, gps_lat REAL, gps_lon REAL, gps_ok INTEGER,
  finding TEXT, rejection_reason TEXT, created_clock REAL, created_real TEXT,
  FOREIGN KEY(plan_id) REFERENCES plans(id));

CREATE TABLE IF NOT EXISTS reports(
  id INTEGER PRIMARY KEY AUTOINCREMENT, code TEXT UNIQUE NOT NULL, kind TEXT NOT NULL, description TEXT,
  lat REAL, lon REAL, zone_id TEXT, photo TEXT, status TEXT NOT NULL DEFAULT 'reported',
  reporter_id INTEGER, reporter_contact TEXT, created_clock REAL, created_real TEXT,
  resolution_note TEXT, linked_task_id INTEGER, is_demo INTEGER DEFAULT 1);

CREATE TABLE IF NOT EXISTS report_events(
  id INTEGER PRIMARY KEY AUTOINCREMENT, report_id INTEGER NOT NULL, ts_real TEXT, clock_h REAL,
  actor TEXT, status TEXT, note TEXT, FOREIGN KEY(report_id) REFERENCES reports(id));

CREATE TABLE IF NOT EXISTS notifications(
  id INTEGER PRIMARY KEY AUTOINCREMENT, channel TEXT NOT NULL, audience TEXT, language TEXT,
  subject TEXT, body TEXT, related TEXT, actor TEXT, status TEXT NOT NULL, detail TEXT,
  clock_h REAL, created_real TEXT);

CREATE TABLE IF NOT EXISTS ingested_readings(
  id INTEGER PRIMARY KEY AUTOINCREMENT, node_id TEXT, zone_id TEXT, pm25 REAL, pm10 REAL,
  lat REAL, lon REAL, ts_real TEXT, clock_h REAL, source TEXT DEFAULT 'ingested', valid INTEGER DEFAULT 1);

CREATE TABLE IF NOT EXISTS alerts(
  id INTEGER PRIMARY KEY AUTOINCREMENT, zone_id TEXT NOT NULL, level TEXT, peak REAL, lead_h REAL,
  created_clock REAL, created_real TEXT, acknowledged INTEGER DEFAULT 0);

CREATE TABLE IF NOT EXISTS aeris_events(
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  ts TEXT NOT NULL,
  actor TEXT NOT NULL,
  role TEXT NOT NULL,
  action TEXT NOT NULL,
  details TEXT NOT NULL,
  prev_hash TEXT NOT NULL,
  hash TEXT NOT NULL
);
"""


def init_db():
    con = connect()
    try:
        con.executescript(SCHEMA)
        con.commit()
        # Forward-compatible migration for columns added after a DB file already exists on disk
        # (CREATE TABLE IF NOT EXISTS above only helps brand-new databases).
        for column, decl in (("priority_reason", "TEXT"),):
            try:
                con.execute(f"ALTER TABLE tasks ADD COLUMN {column} {decl}")
                con.commit()
            except sqlite3.OperationalError:
                pass  # column already exists on this DB file
    finally:
        con.close()


# --------------------------------------------------------------------------- kv store
def kv_get(key: str, default: Any = None) -> Any:
    r = q1("SELECT v FROM kv WHERE k=?", (key,))
    if not r:
        return default
    try:
        return json.loads(r["v"])
    except Exception:
        return default


def kv_set(key: str, value: Any):
    v = json.dumps(value)
    ex("INSERT INTO kv(k,v) VALUES(?,?) ON CONFLICT(k) DO UPDATE SET v=excluded.v", (key, v))


# --------------------------------------------------------------------------- audit
def audit(actor: str, role: str, action: str, entity: str = "", entity_id: str = "", details: dict | None = None,
          clock_h: float | None = None):
    ex("INSERT INTO audit_log(ts_real,clock_h,actor,role,action,entity,entity_id,details) VALUES(?,?,?,?,?,?,?,?)",
       (now_iso(), clock_h, actor, role, action, entity, str(entity_id), json.dumps(details or {})))


# --------------------------------------------------------------------------- passwords
def hash_password(password: str, salt: bytes | None = None) -> str:
    salt = salt or secrets.token_bytes(16)
    dk = hashlib.pbkdf2_hmac("sha256", password.encode(), salt, 200_000)
    return base64.b64encode(salt).decode() + "$" + base64.b64encode(dk).decode()


def verify_password(password: str, stored: str) -> bool:
    try:
        salt_b64, dk_b64 = stored.split("$")
        salt = base64.b64decode(salt_b64)
        dk = base64.b64decode(dk_b64)
    except Exception:
        return False
    test = hashlib.pbkdf2_hmac("sha256", password.encode(), salt, 200_000)
    return hmac.compare_digest(test, dk)


# --------------------------------------------------------------------------- jwt / rbac
def issue_token(user: dict, extra_claims: dict | None = None) -> str:
    payload = dict(sub=user["username"], role=user["role"], uid=user["id"],
                   iat=int(time.time()), exp=int(time.time()) + JWT_TTL_S, jti=uuid.uuid4().hex)
    # Additional claims are used only for constrained public-demo context (for
    # example the selected read-only portal profile), never to elevate RBAC role.
    if extra_claims:
        payload.update(extra_claims)
    return jwt.encode(payload, JWT_SECRET, algorithm="HS256")


def decode_token(token: str) -> dict:
    try:
        return jwt.decode(token, JWT_SECRET, algorithms=["HS256"])
    except jwt.ExpiredSignatureError:
        raise ApiError(401, "Session expired, please sign in again", "token_expired")
    except Exception:
        raise ApiError(401, "Invalid session", "token_invalid")


def get_user_by_username(username: str) -> dict | None:
    return q1("SELECT * FROM users WHERE username=?", (username,))


def authenticate(username: str, password: str) -> dict:
    u = get_user_by_username(username)
    if not u or not u["active"] or not verify_password(password, u["password_hash"]):
        raise ApiError(401, "Invalid username or password", "bad_credentials")
    return u


def require_role(user: dict, *roles: str):
    if user["role"] not in roles:
        raise ApiError(403, f"Requires role: {', '.join(roles)}", "forbidden")


def create_user(username: str, full_name: str, role: str, password: str | None = None, phone: str = None,
                 language: str = "en") -> dict:
    if role not in ROLES:
        raise ApiError(422, f"role must be one of {ROLES}")
    pw = hash_password(password or DEFAULT_PASSWORD)
    try:
        uid = ex("INSERT INTO users(username,full_name,role,password_hash,phone,language) VALUES(?,?,?,?,?,?)",
                  (username, full_name, role, pw, phone, language))
    except sqlite3.IntegrityError:
        raise ApiError(409, "Username already exists", "duplicate_user")
    return get_user_by_username(username) or {"id": uid, "username": username}


def public_user(u: dict) -> dict:
    out = dict(id=u["id"], username=u["username"], full_name=u["full_name"], role=u["role"],
               language=u.get("language", "en"))
    # Only non-sensitive display metadata is returned for public demo sessions.
    for key in ("workspace_role", "demo_profile", "access"):
        if u.get(key) is not None:
            out[key] = u[key]
    return out
