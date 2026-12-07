"""Server-side, idempotent sync from local AERIS SQLite to Supabase.

The publishable key is used only for the reachability check. Writes and private
Storage uploads require a server-only SUPABASE_SECRET_KEY (or legacy service-role
key) and never expose it to browser code.
"""
from __future__ import annotations

import json
import os
import sqlite3
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import quote

import requests

from .core import DATA_DIR, DB_PATH as CORE_DB_PATH, UPLOAD_DIR, q

DB_PATH = Path(os.getenv("VAYU_DB_PATH", CORE_DB_PATH))
# No baked-in project or key: each installation must identify its own Supabase project.
DEFAULT_URL = ""
DEFAULT_PUBLISHABLE = ""
BUCKET = os.getenv("SUPABASE_PHOTO_BUCKET", "aeris-complaint-photos")
TIMEOUT = max(3.0, min(float(os.getenv("SUPABASE_TIMEOUT_SECONDS", "12") or 12), 30.0))
_INTERVAL = max(60, min(int(os.getenv("SUPABASE_SYNC_INTERVAL_SECONDS", "300") or 300), 3600))
_stop = threading.Event()
_worker: threading.Thread | None = None
_lock = threading.RLock()


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _url() -> str:
    return (os.getenv("SUPABASE_URL") or os.getenv("NEXT_PUBLIC_SUPABASE_URL") or DEFAULT_URL).strip().rstrip("/")


def _is_placeholder(value: str) -> bool:
    value = (value or "").strip().lower()
    return (not value or value.startswith(("paste_", "your_", "replace_", "change_me"))
            or value in {"your-key", "your-project-url", "changeme", "placeholder"})


def _raw_publishable_key() -> str:
    return (os.getenv("SUPABASE_PUBLISHABLE_KEY") or os.getenv("NEXT_PUBLIC_SUPABASE_PUBLISHABLE_KEY")
            or os.getenv("BASE_PUBLISHABLE_KEY") or "").strip()


def _publishable_key() -> str:
    value = _raw_publishable_key()
    return "" if _is_placeholder(value) else value


def _secret_key() -> str:
    value = (os.getenv("SUPABASE_SECRET_KEY") or os.getenv("SUPABASE_SERVICE_ROLE_KEY") or "").strip()
    return "" if _is_placeholder(value) else value


def _raw_secret_placeholder() -> bool:
    raw = (os.getenv("SUPABASE_SECRET_KEY") or os.getenv("SUPABASE_SERVICE_ROLE_KEY") or "").strip()
    return bool(raw) and _is_placeholder(raw)


def _service_role_jwt() -> str:
    """Return a real legacy service_role JWT for Storage's Authorization header.

    New sb_secret_* API keys are opaque and belong in `apikey`, not in Bearer.
    Managed Storage also validates Authorization as a JWT for server-side writes.
    Keep this JWT server-side and never return it from health/status endpoints.
    """
    candidates = (
        os.getenv("SUPABASE_SERVICE_ROLE_JWT", ""),
        os.getenv("SUPABASE_SERVICE_ROLE_KEY", ""),
        os.getenv("SUPABASE_LEGACY_SERVICE_ROLE_KEY", ""),
        os.getenv("SUPABASE_SECRET_KEY", ""),
    )
    for candidate in candidates:
        value = (candidate or "").strip()
        if value.startswith("eyJ") and not _is_placeholder(value):
            return value
    return ""


def _valid_publishable_key(value: str) -> bool:
    # New publishable API key, or legacy anon JWT during migration.
    return value.startswith("sb_publishable_") or value.startswith("eyJ")


def _enabled() -> bool:
    return os.getenv("SUPABASE_SYNC_ENABLED", "false").strip().lower() in {"1", "true", "yes", "on"}


def initialize() -> None:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(DB_PATH, timeout=20) as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS supabase_sync_runs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                started_at_utc TEXT NOT NULL,
                finished_at_utc TEXT,
                status TEXT NOT NULL,
                reports_synced INTEGER DEFAULT 0,
                events_synced INTEGER DEFAULT 0,
                assessments_synced INTEGER DEFAULT 0,
                labels_synced INTEGER DEFAULT 0,
                photos_synced INTEGER DEFAULT 0,
                error TEXT
            )
        """)
        conn.commit()


def _last_run() -> dict | None:
    initialize()
    with sqlite3.connect(DB_PATH, timeout=10) as conn:
        conn.row_factory = sqlite3.Row
        row = conn.execute("SELECT * FROM supabase_sync_runs ORDER BY id DESC LIMIT 1").fetchone()
        return dict(row) if row else None


def connection_status() -> dict:
    """Check public project reachability without attempting any writes."""
    url = _url()
    pub = _publishable_key()
    secret = _secret_key()
    storage_jwt_configured = bool(_service_role_jwt())
    base = {
        "project_url": url,
        "publishable_key_configured": bool(pub),
        "server_secret_configured": bool(secret),
        "storage_authorization_configured": storage_jwt_configured,
        "sync_enabled": _enabled(),
        "write_sync_ready": bool(secret and _enabled()),
        "storage_write_ready": bool(secret and storage_jwt_configured and _enabled()),
        "bucket": BUCKET,
        "last_sync": _last_run(),
    }
    if not url or not pub:
        return {**base, "status": "not_configured", "reachable": False,
                "message": ("Set SUPABASE_URL and a real SUPABASE_PUBLISHABLE_KEY in the project-root .env. "
                            "Do not leave PASTE_* placeholder values in place.")}
    if not _valid_publishable_key(pub):
        return {**base, "status": "publishable_key_format_invalid", "reachable": False,
                "message": ("SUPABASE_PUBLISHABLE_KEY must be a real sb_publishable_... key, or a legacy anon JWT "
                            "starting with eyJ. The value was not sent to Supabase.")}
    headers = {"apikey": pub, "Accept": "application/openapi+json, application/json"}
    try:
        response = requests.get(f"{url}/rest/v1/", headers=headers, timeout=TIMEOUT, verify=True)
        rest_code = response.status_code
        if rest_code == 200:
            reachable = True
            detail = "Supabase REST endpoint responded successfully to the publishable key."
        else:
            # New-style sb_publishable_* keys are NOT allowed to read the REST root (OpenAPI schema):
            # Supabase answers 401/403 there even when the key is perfectly valid. Auth health accepts
            # the publishable key, so it is the correct reachability + key-validity probe.
            health = requests.get(f"{url}/auth/v1/health", headers={"apikey": pub}, timeout=TIMEOUT, verify=True)
            if health.ok:
                reachable = True
                detail = (f"Supabase project is reachable and the publishable key is accepted (Auth health HTTP {health.status_code}; "
                          f"REST root HTTP {rest_code} is expected for sb_publishable keys).")
            elif health.status_code in (401, 403):
                reachable = False
                detail = f"Supabase endpoint is reachable but rejected the publishable key (HTTP {health.status_code}). Check SUPABASE_PUBLISHABLE_KEY / SUPABASE_URL."
            else:
                reachable = False
                detail = f"REST HTTP {rest_code}; Auth health HTTP {health.status_code}."
        secret_check = None
        if not reachable:
            status = "reachable_auth_error" if "rejected" in detail else "connection_error"
        elif not secret:
            status = "secret_placeholder" if _raw_secret_placeholder() else "reachable_secret_required"
        elif not _enabled():
            status = "reachable_sync_disabled"
        else:
            # Verify the server secret AND the migration with a harmless read of one synced table.
            secret_check = _probe_secret_and_schema(url, secret)
            status = "ready" if secret_check["ok"] else secret_check["status"]
            detail += " " + secret_check["message"]
        if reachable and not secret:
            if _raw_secret_placeholder():
                detail += (" SUPABASE_SECRET_KEY in .env is still a PASTE_... placeholder. Replace it with the real sb_secret_... key "
                           "of this project (Supabase > Project Settings > API Keys), then restart.")
            else:
                detail += " Add SUPABASE_SECRET_KEY on the server to enable database and Storage writes."
        elif reachable and secret and not _enabled():
            detail += " Set SUPABASE_SYNC_ENABLED=true to enable sync."
        last = base.get("last_sync") or {}
        if last.get("error"):
            detail += f" Last sync error: {str(last['error'])[:300]}"
        out = {**base, "status": status, "reachable": reachable, "message": detail, "checked_at_utc": _now()}
        if secret_check is not None:
            out["write_sync_ready"] = bool(secret_check["ok"])
            out["secret_check"] = {k: v for k, v in secret_check.items() if k != "ok"}
            if secret_check["ok"] and not storage_jwt_configured and not secret.startswith("eyJ"):
                out["status"] = "reachable_storage_authorization_required"
                out["storage_write_ready"] = False
                out["message"] = (detail + " Photo upload needs SUPABASE_SERVICE_ROLE_JWT: a legacy service_role JWT. "
                                  "The sb_secret_* API key must stay in the apikey header, not Bearer.")
        return out
    except requests.RequestException as exc:
        return {**base, "status": "connection_error", "reachable": False,
                "message": f"Could not reach Supabase: {type(exc).__name__}: {str(exc)[:180]}",
                "checked_at_utc": _now()}


def _secret_kind(secret: str) -> str:
    if secret.startswith("sb_secret_"):
        return "new_secret"
    if secret.startswith("eyJ"):
        return "legacy_jwt"
    if secret.startswith("sb_publishable_"):
        return "publishable"
    return "unknown"


def _probe_secret_and_schema(url: str, secret: str) -> dict:
    """Read one row from aeris_reports with the server secret: validates the key and the applied migration."""
    kind = _secret_kind(secret)
    if kind == "publishable":
        return {"ok": False, "status": "secret_is_publishable", "http": None,
                "message": ("SUPABASE_SECRET_KEY contains the PUBLISHABLE key (sb_publishable_...). Paste the secret key "
                            "(sb_secret_...) from Supabase > Project Settings > API Keys instead.")}
    if kind == "unknown":
        return {"ok": False, "status": "secret_format_invalid", "http": None,
                "message": ("SUPABASE_SECRET_KEY does not look like a Supabase server key (expected sb_secret_... or a legacy "
                            "service_role JWT starting with eyJ). Re-copy it without quotes or spaces.")}
    try:
        r = requests.get(f"{url}/rest/v1/aeris_reports", params={"select": "report_code", "limit": "1"},
                         headers=_headers(secret), timeout=TIMEOUT, verify=True)
    except requests.RequestException as exc:
        return {"ok": False, "status": "connection_error", "http": None,
                "message": f"Server-secret check could not run: {type(exc).__name__}."}
    if r.status_code == 200:
        return {"ok": True, "status": "ok", "http": 200, "message": "Server secret accepted and aeris_* tables exist."}
    if r.status_code in (401, 403):
        return {"ok": False, "status": "secret_rejected", "http": r.status_code,
                "message": (f"SUPABASE_SECRET_KEY was rejected (HTTP {r.status_code}: {r.text[:140]}). Re-copy the sb_secret_... key, or use the "
                            "legacy service_role key from Project Settings > API Keys > Legacy.")}
    if r.status_code == 404 or "PGRST205" in r.text or "does not exist" in r.text:
        return {"ok": False, "status": "migration_missing", "http": r.status_code,
                "message": "Tables not found. Run supabase/migrations/20261207_aeris_sync.sql in the Supabase SQL Editor."}
    return {"ok": False, "status": "secret_check_error", "http": r.status_code, "message": f"Unexpected response HTTP {r.status_code}: {r.text[:160]}"}


def _headers(secret: str, *, require_storage_jwt: bool = False) -> dict:
    # sb_secret_* is an opaque API key: send it in `apikey`, never as a JWT.
    # Storage's managed API additionally validates Authorization as a JWT.
    # The legacy service_role JWT is a separate, server-only credential.
    headers = {
        "apikey": secret,
        "Content-Type": "application/json",
        "Accept": "application/json",
    }
    bearer = _service_role_jwt()
    if secret.startswith("eyJ"):
        bearer = secret
    if bearer:
        headers["Authorization"] = f"Bearer {bearer}"
    elif require_storage_jwt:
        raise RuntimeError(
            "Supabase Storage requires a real legacy service_role JWT in "
            "SUPABASE_SERVICE_ROLE_JWT (or SUPABASE_SERVICE_ROLE_KEY). "
            "Keep it server-side; never use sb_secret_* as a Bearer token."
        )
    return headers


def _upsert(table: str, rows: list[dict], conflict: str) -> int:
    if not rows:
        return 0
    url = f"{_url()}/rest/v1/{table}"
    response = requests.post(
        url, params={"on_conflict": conflict}, headers={**_headers(_secret_key()), "Prefer": "resolution=merge-duplicates,return=minimal"},
        json=rows, timeout=TIMEOUT, verify=True,
    )
    if response.status_code >= 400:
        raise RuntimeError(f"{table} upsert failed (HTTP {response.status_code}): {response.text[:300]}")
    return len(rows)


_BUCKET_READY = False


def _ensure_bucket() -> None:
    """Create the private photo bucket when it does not exist yet (idempotent)."""
    global _BUCKET_READY
    if _BUCKET_READY:
        return
    response = requests.post(
        f"{_url()}/storage/v1/bucket", headers=_headers(_secret_key()), timeout=TIMEOUT, verify=True,
        json={"id": BUCKET, "name": BUCKET, "public": False, "file_size_limit": 10485760,
              "allowed_mime_types": ["image/jpeg", "image/png", "image/webp", "image/heic"]},
    )
    already = response.status_code in (400, 409) and ("already exists" in response.text.lower() or "duplicate" in response.text.lower())
    if response.status_code >= 400 and not already:
        raise RuntimeError(f"Could not create Storage bucket {BUCKET} (HTTP {response.status_code}): {response.text[:200]}")
    _BUCKET_READY = True


def _upload_photo(report_code: str, filename: str) -> str | None:
    path = UPLOAD_DIR / Path(filename).name
    if not path.is_file():
        return None
    object_name = f"reports/{quote(report_code, safe='')}/{quote(path.name, safe='')}"
    url = f"{_url()}/storage/v1/object/{quote(BUCKET, safe='')}/{object_name}"
    content_type = "image/jpeg"
    suffix = path.suffix.lower()
    if suffix == ".png":
        content_type = "image/png"
    elif suffix == ".webp":
        content_type = "image/webp"
    elif suffix in {".heic", ".heif"}:
        content_type = "image/heic"
    headers = _headers(_secret_key(), require_storage_jwt=True)
    headers.update({"Content-Type": content_type, "x-upsert": "true"})
    body = path.read_bytes()
    response = requests.post(url, headers=headers, data=body, timeout=max(TIMEOUT, 20), verify=True)
    if response.status_code in (400, 404) and "bucket not found" in response.text.lower():
        _ensure_bucket()
        response = requests.post(url, headers=headers, data=body, timeout=max(TIMEOUT, 20), verify=True)
    # New sb_secret_* API keys are opaque API keys, NOT JWTs. Never retry them as
    # Authorization: Bearer; Supabase rejects that with "Invalid Compact JWS".
    # _headers adds Authorization only for legacy JWT service_role keys.
    if response.status_code >= 400:
        raise RuntimeError(f"Storage upload failed for {path.name} (HTTP {response.status_code}): {response.text[:240]}")
    return f"{BUCKET}/{object_name}"


def _read_local_rows() -> tuple[list[dict], list[dict], list[dict], list[dict]]:
    with sqlite3.connect(DB_PATH, timeout=20) as conn:
        conn.row_factory = sqlite3.Row
        reports = [dict(x) for x in conn.execute(
            "SELECT * FROM reports WHERE COALESCE(is_demo,0)=0 ORDER BY id"
        ).fetchall()]
        events = [dict(x) for x in conn.execute("""
            SELECT e.id,e.report_id,r.code AS report_code,e.ts_real,e.clock_h,e.actor,e.status,e.note
            FROM report_events e JOIN reports r ON r.id=e.report_id
            WHERE COALESCE(r.is_demo,0)=0 ORDER BY e.id
        """).fetchall()]
        assessments = [dict(x) for x in conn.execute("""
            SELECT a.id,a.report_code,a.created_at_utc,a.engine_version,a.result_json
            FROM report_ai_assessments a
            JOIN reports r ON r.code=a.report_code
            WHERE COALESCE(r.is_demo,0)=0 ORDER BY a.id
        """).fetchall()]
        labels = [dict(x) for x in conn.execute("""
            SELECT l.id,l.report_code,l.verified_source,l.notes,l.actor,l.created_at_utc,l.photo_sha256
            FROM report_source_labels l
            JOIN reports r ON r.code=l.report_code
            WHERE COALESCE(r.is_demo,0)=0 ORDER BY l.id
        """).fetchall()]
    return reports, events, assessments, labels


def sync_all() -> dict:
    """Idempotently upsert complaints, events, AI assessments, labels and photos."""
    initialize()
    with _lock:
        started = _now()
        counts = {"reports": 0, "events": 0, "assessments": 0, "labels": 0, "photos": 0}
        secret = _secret_key()
        if not _enabled() or not secret:
            status = connection_status()
            return {"status": "not_ready", "message": status.get("message"),
                    "connection": status, "counts": counts}
        with sqlite3.connect(DB_PATH, timeout=20) as conn:
            cur = conn.execute("INSERT INTO supabase_sync_runs(started_at_utc,status) VALUES(?,?)", (started, "running"))
            run_id = cur.lastrowid
            conn.commit()
        errors = []
        try:
            reports, events, assessments, labels = _read_local_rows()
            remote_reports = []
            photo_errors: list[str] = []
            for report in reports:
                code = str(report.get("code") or "")
                if not code:
                    continue
                photo_path = None
                if report.get("photo"):
                    try:
                        photo_path = _upload_photo(code, str(report.get("photo")))
                        if photo_path:
                            counts["photos"] += 1
                    except Exception as photo_exc:
                        # A missing Storage JWT must not block the non-photo report,
                        # event, assessment and verification-label sync.
                        photo_errors.append(
                            f"Photo {Path(str(report.get('photo'))).name}: "
                            f"{type(photo_exc).__name__}: {str(photo_exc)[:220]}"
                        )
                remote_row = {
                    "report_code": code, "local_report_id": report.get("id"),
                    "kind": report.get("kind"), "description": report.get("description"),
                    "latitude": report.get("lat"), "longitude": report.get("lon"),
                    "zone_id": report.get("zone_id"),
                    "status": report.get("status"), "created_at": report.get("created_real"),
                    "resolution_note": report.get("resolution_note"),
                    "linked_task_id": report.get("linked_task_id"),
                    "is_demo": bool(report.get("is_demo")),
                }
                # Omit this column on an unsuccessful/missing local photo so an
                # earlier remote upload is not cleared by a retry.
                if photo_path:
                    remote_row["photo_storage_path"] = photo_path
                remote_reports.append(remote_row)
            counts["reports"] = _upsert("aeris_reports", remote_reports, "report_code")
            counts["events"] = _upsert("aeris_report_events", [
                {"local_event_id": row.get("id"), "report_code": row.get("report_code"),
                 "occurred_at": row.get("ts_real"), "clock_hour": row.get("clock_h"),
                 "actor": row.get("actor"), "status": row.get("status"), "note": row.get("note")}
                for row in events
            ], "local_event_id")
            assessment_rows = []
            latest_by_code: dict[str, dict] = {}
            for row in assessments:  # rows are ordered by id ascending, so the last one per report wins
                latest_by_code[str(row.get("report_code"))] = row
            for row in latest_by_code.values():
                try:
                    result = json.loads(row.get("result_json") or "{}")
                except Exception:
                    result = {"parse_error": True}
                assessment_rows.append({
                    "report_code": row.get("report_code"), "assessed_at": row.get("created_at_utc"),
                    "engine_version": row.get("engine_version"), "assessment": result,
                })
            counts["assessments"] = _upsert("aeris_report_assessments", assessment_rows, "report_code")
            counts["labels"] = _upsert("aeris_verified_source_labels", [
                {"local_label_id": row.get("id"), "report_code": row.get("report_code"),
                 "verified_source": row.get("verified_source"), "notes": row.get("notes"),
                 "actor": row.get("actor"), "verified_at": row.get("created_at_utc"),
                 "photo_sha256": row.get("photo_sha256")}
                for row in labels
            ], "local_label_id")
            errors.extend(photo_errors)
            status = "partial_error" if errors else "success"
        except Exception as exc:
            status = "partial_error" if any(counts.values()) else "error"
            errors.append(f"{type(exc).__name__}: {str(exc)[:500]}")
        finished = _now()
        with sqlite3.connect(DB_PATH, timeout=20) as conn:
            conn.execute("""
                UPDATE supabase_sync_runs
                SET finished_at_utc=?,status=?,reports_synced=?,events_synced=?,
                    assessments_synced=?,labels_synced=?,photos_synced=?,error=?
                WHERE id=?
            """, (finished, status, counts["reports"], counts["events"], counts["assessments"],
                  counts["labels"], counts["photos"], "; ".join(errors) or None, run_id))
            conn.commit()
        return {
            "status": status, "started_at_utc": started, "finished_at_utc": finished,
            "counts": counts, "errors": errors,
            "message": ("Supabase sync completed."
                        if status == "success" else
                        "Database rows synced, but one or more photos could not be uploaded."
                        if status == "partial_error" and any(counts[k] for k in ("reports", "events", "assessments", "labels"))
                        else "Supabase sync did not complete. Check the migration, server key and Storage configuration.")
        }


def _sync_worker() -> None:
    while not _stop.wait(_INTERVAL):
        try:
            sync_all()
        except Exception:
            # Keep the API process alive; last sync status exposes failures.
            continue


def start_scheduler() -> dict:
    global _worker
    if not _enabled() or not _secret_key():
        return {"status": "not_started", "message": "Supabase background sync is disabled or server secret is not configured."}
    if _worker and _worker.is_alive():
        return {"status": "running", "message": "Supabase background sync scheduler is already running."}
    _stop.clear()
    _worker = threading.Thread(target=_sync_worker, name="supabase-sync", daemon=True)
    _worker.start()
    return {"status": "running", "interval_seconds": _INTERVAL, "message": "Supabase background sync started."}


def stop_scheduler() -> None:
    _stop.set()
