"""VayuCommand NCR backend. Loads an optional .env (project root or backend/) before any config is read."""
from pathlib import Path as _Path


def _load_env():
    import os
    here = _Path(__file__).resolve().parent.parent
    for f in (here / ".env", here.parent / ".env"):
        if not f.is_file():
            continue
        for line in f.read_text(encoding="utf-8-sig").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            k, v = k.strip(), v.strip().strip('"').strip("'")
            if k and v and k not in os.environ:     # real environment variables win; blanks are ignored
                os.environ[k] = v


_load_env()
