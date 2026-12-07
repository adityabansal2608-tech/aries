#!/bin/sh
# Persistent-disk bootstrap. Set VAYU_DATA_DIR to the mounted disk (e.g. /data).
# Everything that must survive a redeploy (SQLite DBs, uploads, JWT secret, AAI history + trained models)
# is kept there. Packaged reference data is copied in once and never overwritten.
set -e
SRC=/srv/backend
if [ -n "$VAYU_DATA_DIR" ]; then
  mkdir -p "$VAYU_DATA_DIR/uploads" "$VAYU_DATA_DIR/aai_models"
  export VAYU_SERVERLESS_DATA_DIR="$VAYU_DATA_DIR"   # makes AAI / wind / CPCB cache use the same disk
  for f in "$SRC"/data/*; do
    n=$(basename "$f")
    case "$n" in vayu.db*|uploads|jwt.secret) continue;; esac
    [ -e "$VAYU_DATA_DIR/$n" ] || cp -r "$f" "$VAYU_DATA_DIR/$n"
  done
  for f in "$SRC"/ml/models/aai/*; do
    n=$(basename "$f")
    [ -e "$VAYU_DATA_DIR/aai_models/$n" ] || cp -r "$f" "$VAYU_DATA_DIR/aai_models/$n"
  done
else
  echo "WARNING: VAYU_DATA_DIR is not set - data will be lost on every redeploy. Mount a persistent disk and set VAYU_DATA_DIR=/data." >&2
fi
if [ -z "$VAYU_JWT_SECRET" ] && [ -z "$VAYU_DATA_DIR" ]; then
  echo "WARNING: no VAYU_JWT_SECRET and no persistent disk: everyone is logged out on restart." >&2
fi
# One worker only: SQLite + in-memory live streams are not multi-process safe.
exec uvicorn app.api:app --host 0.0.0.0 --port "${PORT:-8000}" --workers 1
