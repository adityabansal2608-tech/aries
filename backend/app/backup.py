"""Free-hosting persistence: back up / restore the local SQLite DB and complaint photos to Supabase.

Free hosts (Render free, Hugging Face Spaces, ...) have an ephemeral disk. This module stores gzip'd,
base64 chunks in a private Postgres table (`aeris_backup_chunks`, see supabase/migrations) using the
server-only SUPABASE_SECRET_KEY. On every cold start the DB is restored *before* init_db(); while the
app runs, a daemon thread uploads a consistent snapshot whenever the DB changed, and once more on shutdown.

Safety rule: if the restore fails with an error (not "no backup yet"), uploads stay disabled for this
process so an empty fresh DB can never overwrite a good remote backup.
"""
from __future__ import annotations

import base64
import gzip
import hashlib
import os
import sqlite3
import tempfile
import threading
import time
from pathlib import Path
from typing import Any
from urllib.parse import quote

import requests

from . import supabase_sync as SB
from .core import DB_PATH, UPLOAD_DIR

TABLE = os.getenv("VAYU_BACKUP_TABLE", "aeris_backup_chunks")
CHUNK_BYTES = 600_000  # raw bytes per row (~800 KB base64)
DB_NAME = "vayu.db.gz"
INTERVAL = max(30, int(os.getenv("VAYU_BACKUP_INTERVAL_SECONDS", "120") or 120))
_lock = threading.RLock()
_stop = threading.Event()
_thread: threading.Thread | None = None
_state: dict[str, Any] = {"enabled": False, "restore": "not_run", "last_backup": None, "last_error": None,
                          "uploaded_photos": 0, "restore_ok": False}
_last_db_sha = ""
_photos_done: set[str] = set()


def enabled() -> bool:
    flag = os.getenv("VAYU_BACKUP_ENABLED", "true").strip().lower() in {"1", "true", "yes", "on"}
    return flag and bool(SB._url()) and bool(SB._secret_key())


def _hdr(extra: dict | None = None) -> dict:
    h = SB._headers(SB._secret_key())
    h.update(extra or {})
    return h


def _endpoint() -> str:
    return f"{SB._url()}/rest/v1/{TABLE}"


def _put(name: str, payload: bytes) -> None:
    sha = hashlib.sha256(payload).hexdigest()
    parts = [payload[i:i + CHUNK_BYTES] for i in range(0, len(payload), CHUNK_BYTES)] or [b""]
    rows = [{"name": name, "part": i, "total": len(parts), "sha256": sha,
             "data": base64.b64encode(p).decode("ascii")} for i, p in enumerate(parts)]
    r = requests.post(_endpoint() + "?on_conflict=name,part", json=rows, timeout=max(SB.TIMEOUT, 30),
                      headers=_hdr({"Prefer": "resolution=merge-duplicates,return=minimal"}))
    if r.status_code >= 400:
        raise RuntimeError(f"backup upload failed for {name} (HTTP {r.status_code}): {r.text[:200]}")
    # Drop leftover chunks of an older, longer version.
    d = requests.delete(f"{_endpoint()}?name=eq.{quote(name, safe='')}&part=gte.{len(parts)}",
                        timeout=SB.TIMEOUT, headers=_hdr({"Prefer": "return=minimal"}))
    if d.status_code >= 400:
        raise RuntimeError(f"backup cleanup failed for {name} (HTTP {d.status_code}): {d.text[:200]}")


def _get(name: str) -> bytes | None:
    """Return payload, None when no backup exists. Raises on error or integrity mismatch."""
    r = requests.get(f"{_endpoint()}?select=part,total,sha256,data&name=eq.{quote(name, safe='')}&order=part",
                     timeout=max(SB.TIMEOUT, 30), headers=_hdr())
    if r.status_code >= 400:
        raise RuntimeError(f"backup download failed for {name} (HTTP {r.status_code}): {r.text[:200]}")
    rows = r.json()
    if not rows:
        return None
    total = rows[0]["total"]
    if [x["part"] for x in rows] != list(range(total)):
        raise RuntimeError(f"backup {name} is incomplete (upload in progress?)")
    payload = b"".join(base64.b64decode(x["data"]) for x in rows)
    if hashlib.sha256(payload).hexdigest() != rows[0]["sha256"]:
        raise RuntimeError(f"backup {name} failed its checksum")
    return payload


def _list(prefix: str) -> list[str]:
    r = requests.get(f"{_endpoint()}?select=name&part=eq.0&name=like.{quote(prefix, safe='')}*",
                     timeout=SB.TIMEOUT, headers=_hdr())
    if r.status_code >= 400:
        raise RuntimeError(f"backup list failed (HTTP {r.status_code}): {r.text[:200]}")
    return [x["name"] for x in r.json()]


def restore() -> dict:
    """Call once at startup, before init_db(). Never raises."""
    global _last_db_sha
    with _lock:
        _state["enabled"] = enabled()
        if not _state["enabled"]:
            _state["restore"] = "disabled"
            return dict(_state)
        try:
            if DB_PATH.exists() and DB_PATH.stat().st_size > 0:
                _state.update(restore="skipped_local_db_present", restore_ok=True)
                return dict(_state)
            blob = _get(DB_NAME)
            if blob is None:
                _state.update(restore="no_backup_yet", restore_ok=True)
                return dict(_state)
            raw = gzip.decompress(blob)
            DB_PATH.parent.mkdir(parents=True, exist_ok=True)
            tmp = DB_PATH.with_suffix(".restore.tmp")
            tmp.write_bytes(raw)
            for suffix in ("-wal", "-shm"):
                Path(str(DB_PATH) + suffix).unlink(missing_ok=True)
            os.replace(tmp, DB_PATH)
            _last_db_sha = hashlib.sha256(raw).hexdigest()
            UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
            photos = 0
            for name in _list("uploads/"):
                target = UPLOAD_DIR / Path(name).name
                if not target.exists():
                    data = _get(name)
                    if data is not None:
                        target.write_bytes(gzip.decompress(data))
                        photos += 1
                _photos_done.add(Path(name).name)
            _state.update(restore="restored", restore_ok=True, restored_photos=photos, last_error=None)
        except Exception as exc:  # keep booting; uploads stay disabled (see module docstring)
            _state.update(restore="error", restore_ok=False, last_error=f"{type(exc).__name__}: {str(exc)[:300]}")
            print("WARNING: backup restore failed; uploads disabled this run:", _state["last_error"])
        return dict(_state)


def _snapshot_db() -> bytes | None:
    if not DB_PATH.exists():
        return None
    with tempfile.TemporaryDirectory() as td:
        dst = Path(td) / "snap.db"
        src = sqlite3.connect(DB_PATH, timeout=30)
        out = sqlite3.connect(dst)
        try:
            src.backup(out)
        finally:
            out.close()
            src.close()
        return dst.read_bytes()


def backup_now() -> dict:
    """Upload the DB (if changed) and any new photos. Never raises."""
    global _last_db_sha
    with _lock:
        if not (enabled() and _state.get("restore_ok")):
            return dict(_state)
        try:
            raw = _snapshot_db()
            if raw is not None:
                sha = hashlib.sha256(raw).hexdigest()
                if sha != _last_db_sha:
                    _put(DB_NAME, gzip.compress(raw, 6))
                    _last_db_sha = sha
                    _state["last_backup"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
            if UPLOAD_DIR.is_dir():
                for p in sorted(UPLOAD_DIR.iterdir()):
                    if p.is_file() and p.name not in _photos_done and p.stat().st_size <= 6_000_000:
                        _put(f"uploads/{p.name}", gzip.compress(p.read_bytes(), 3))
                        _photos_done.add(p.name)
                        _state["uploaded_photos"] += 1
            _state["last_error"] = None
        except Exception as exc:
            _state["last_error"] = f"{type(exc).__name__}: {str(exc)[:300]}"
        return dict(_state)


def _loop() -> None:
    while not _stop.wait(INTERVAL):
        backup_now()


def start() -> dict:
    global _thread
    with _lock:
        if not (enabled() and _state.get("restore_ok")):
            return dict(_state)
        if not (_thread and _thread.is_alive()):
            _stop.clear()
            _thread = threading.Thread(target=_loop, name="vayu-backup", daemon=True)
            _thread.start()
        return dict(_state)


def stop_and_flush() -> dict:
    _stop.set()
    return backup_now()


def status() -> dict:
    with _lock:
        return {**_state, "interval_seconds": INTERVAL, "table": TABLE, "configured": enabled()}
