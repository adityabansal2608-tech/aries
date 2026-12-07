"""Optional Sentinel-5P/TROPOMI connector via Google Earth Engine.

Requires a registered Google Cloud project, Earth Engine API access, and local
Earth Engine authentication (or a service account). Outputs are atmospheric
column / aerosol-index context, never treated as surface PM2.5 or AQI.
"""
from __future__ import annotations

import os
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from . import pilot_scope as PILOT

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONNECTOR_BUILD_ID = "vayu-s5p-l3-preflight-offl-fallback-2026-12-05-r4"
_CACHE: dict[str, Any] = {"at": 0.0, "payload": None}
_LOCK = threading.RLock()
_CACHE_SECONDS = 6 * 60 * 60
_ERROR_CACHE_SECONDS = 60
_STATUS_CACHE: dict[str, Any] = {"at": 0.0, "payload": None}
_STATUS_CACHE_SECONDS = 300


def _project_id() -> str:
    return os.getenv("EE_PROJECT_ID", "").strip()


def _initialize_ee():
    project = _project_id()
    if not project:
        return None, {
            "status": "not_configured",
            "message": "Google Earth Engine is not connected yet because EE_PROJECT_ID is missing. Add a registered Google Cloud project ID to .env, then authenticate Earth Engine once.",
            "setup_steps": [
                "Create or choose a Google Cloud project and register it for Earth Engine use.",
                "Enable the Earth Engine API and confirm your account has access to the project.",
                "Add EE_PROJECT_ID=your-project-id to the project .env file.",
                "Run connect_sentinel5p.bat and complete the Google sign-in in your browser.",
                "Restart VayuCommand and open the Live Portal; its first Sentinel-5P request runs automatically. Use Refresh to bypass the cache.",
            ],
        }
    try:
        import ee  # optional dependency; installed by connect_sentinel5p.bat
    except Exception:
        return None, {
            "status": "package_missing",
            "message": "Earth Engine connector package is not installed. Run connect_sentinel5p.bat from the project folder.",
            "setup_steps": ["Run connect_sentinel5p.bat", "Restart VayuCommand", "Refresh Sentinel-5P layers"],
        }

    try:
        service_account = os.getenv("EE_SERVICE_ACCOUNT", "").strip()
        key_file = os.getenv("EE_SERVICE_ACCOUNT_KEY_FILE", "").strip()
        if service_account and key_file:
            key_path = Path(key_file)
            if not key_path.is_absolute():
                key_path = _PROJECT_ROOT / key_path
            credentials = ee.ServiceAccountCredentials(service_account, str(key_path))
            ee.Initialize(credentials=credentials, project=project)
        else:
            # Uses credentials created by `earthengine authenticate` for this Windows user.
            ee.Initialize(project=project)
        # Lightweight authenticated call verifies project and permissions.
        ee.String("VayuCommand Earth Engine connection check").getInfo()
        return ee, {"status": "connected", "project_id": project,
                    "message": "Google Earth Engine authentication and project access are working."}
    except Exception as exc:
        return None, {
            "status": "authentication_required",
            "project_id": project,
            "message": ("Earth Engine project is configured, but authentication or permissions failed. "
                        "Run connect_sentinel5p.bat, confirm the selected Google account has access, "
                        "and check that the Earth Engine API is enabled. "
                        f"Details: {type(exc).__name__}: {str(exc)[:240]}"),
            "setup_steps": ["Check EE_PROJECT_ID in .env", "Run connect_sentinel5p.bat", "Grant your account access to the registered Earth Engine project"],
        }


def status(force: bool = False) -> dict:
    """Return recent image-query results when present, otherwise report EE sign-in state.

    This keeps the Live Portal from showing only “authenticated” after a successful
    satellite refresh. Failed/empty image queries have a short cache so a corrected
    query can be retried without waiting for the six-hour successful-image cache.
    """
    with _LOCK:
        cached_image = _CACHE.get("payload")
        image_age = time.time() - float(_CACHE.get("at", 0))
        if not force and cached_image:
            ttl = _CACHE_SECONDS if cached_image.get("status") in {"connected", "partial"} else _ERROR_CACHE_SECONDS
            if image_age < ttl:
                return dict(cached_image)
        cached = _STATUS_CACHE.get("payload")
        if not force and cached and time.time() - float(_STATUS_CACHE.get("at", 0)) < _STATUS_CACHE_SECONDS:
            return dict(cached)
    _, result = _initialize_ee()
    result.setdefault("source", "Copernicus Sentinel-5P / TROPOMI via Google Earth Engine")
    result.setdefault("connector_build_id", CONNECTOR_BUILD_ID)
    result.setdefault("data_type", "Atmospheric column and UV aerosol index; not surface PM2.5")
    if result.get("status") == "connected":
        result["status"] = "authenticated"
        result["image_query_status"] = "not_checked"
        result["message"] = "Earth Engine sign-in and project access are working. The Live Portal queries recent satellite images automatically on first load; Refresh bypasses the image cache."
    with _LOCK:
        _STATUS_CACHE.update({"at": time.time(), "payload": dict(result)})
    return result


def fetch_samples(days: int = 14, force: bool = False) -> dict:
    """Fetch quality-screened Sentinel-5P L3 atmospheric columns and aerosol index.

    Important implementation guarantees:
    - Uses the published L3 science-band names, never a ``qa_value`` selection.
    - Checks the first image's band list before selecting a band.
    - Tries NRTI first, then OFFL if NRTI is empty, schema-invalid, or fails when
      the full median/sample computation is evaluated (Earth Engine is lazy).
    - Evaluates the regional sample before accepting a source, so a reducer error
      cannot appear later as an unexplained UI failure.
    - Isolates errors by product: a CO failure cannot hide a valid NO2/UVAI layer.
    - Keeps every value as an atmospheric-column/aerosol-index signal, never surface PM2.5.
    """
    days = max(3, min(int(days), 30))
    with _LOCK:
        cached = _CACHE.get("payload")
        cache_age = time.time() - float(_CACHE.get("at", 0))
        cache_ttl = _CACHE_SECONDS if cached and cached.get("status") in {"connected", "partial"} else _ERROR_CACHE_SECONDS
        if not force and cached and cache_age < cache_ttl:
            return dict(cached)

    ee, connection = _initialize_ee()
    if ee is None:
        return {**connection, "connector_build_id": CONNECTOR_BUILD_ID, "samples": [], "image_counts": {}, "layer_status": {},
                "no2_image_count": 0, "uvai_image_count": 0, "co_image_count": 0, "so2_image_count": 0}

    try:
        from .regional import REGION_SITES

        end_py = datetime.now(timezone.utc)
        end = ee.Date(end_py.strftime("%Y-%m-%dT%H:%M:%S"))
        start = end.advance(-days, "day")
        pilot_bounds = PILOT.pilot_bbox()
        aoi = ee.Geometry.Rectangle([pilot_bounds["west"], pilot_bounds["south"], pilot_bounds["east"], pilot_bounds["north"]], None, False)

        # Build the regional sample points once. The candidate collection is evaluated
        # against all points BEFORE it is accepted, so lazy Earth Engine errors (for
        # example inside reduce.median()) trigger an OFFL retry instead of surfacing later.
        features = ee.FeatureCollection([
            ee.Feature(ee.Geometry.Point([site["lon"], site["lat"]]), {
                "site_id": site["id"], "site_name": site["name"], "state": site["state"],
                "latitude": site["lat"], "longitude": site["lon"],
            }) for site in REGION_SITES
        ])
        sampled_layer_rows: dict[str, list[dict]] = {}

        # Dataset IDs and bands are taken from the current Earth Engine Data Catalog.
        # Google/HARP ingestion applies product-specific L2 QA filtering before L3
        # publication. L3 does not expose the source qa_value field as a selectable band.
        collection_specs = {
            "no2": {"collections": ["COPERNICUS/S5P/NRTI/L3_NO2", "COPERNICUS/S5P/OFFL/L3_NO2"],
                    "band": "tropospheric_NO2_column_number_density",
                    "output": "no2_tropospheric_column_mol_m2", "min": 0, "max": 0.0002,
                    "palette": ["081d58", "225ea8", "41b6c4", "ffffb2", "fe9929", "cc4c02"]},
            "uvai": {"collections": ["COPERNICUS/S5P/NRTI/L3_AER_AI", "COPERNICUS/S5P/OFFL/L3_AER_AI"],
                     "band": "absorbing_aerosol_index", "output": "uv_aerosol_index",
                     "min": -1, "max": 3,
                     "palette": ["132b43", "2c7fb8", "7fcdbb", "ffffbf", "fdae61", "d7191c"]},
            "co": {"collections": ["COPERNICUS/S5P/NRTI/L3_CO", "COPERNICUS/S5P/OFFL/L3_CO"],
                   "band": "CO_column_number_density", "output": "co_total_column_mol_m2",
                   "min": 0, "max": 0.05,
                   "palette": ["081d58", "225ea8", "41b6c4", "ffffb2", "fe9929", "cc4c02"]},
            "so2": {"collections": ["COPERNICUS/S5P/NRTI/L3_SO2", "COPERNICUS/S5P/OFFL/L3_SO2"],
                    "band": "SO2_column_number_density", "output": "so2_total_column_mol_m2",
                    "min": 0, "max": 0.0005,
                    "palette": ["081d58", "225ea8", "41b6c4", "ffffb2", "fe9929", "cc4c02"]},
        }

        layers: dict[str, Any] = {}
        counts: dict[str, int] = {}
        latest_times: dict[str, str | None] = {}
        layer_status: dict[str, dict] = {}
        layer_errors: dict[str, str] = {}
        attempt_log: dict[str, list[dict]] = {}

        for key, spec in collection_specs.items():
            layers[key] = None
            latest_times[key] = None
            counts[key] = 0
            attempt_log[key] = []
            selected_collection_id = None
            selected_collection = None
            selected_count = 0

            for collection_id in spec["collections"]:
                try:
                    collection = (ee.ImageCollection(collection_id)
                                  .filterBounds(aoi)
                                  .filterDate(start, end))
                    count = int(collection.size().getInfo() or 0)
                    attempt_log[key].append({"collection": collection_id, "image_count": count, "status": "checked"})
                    if count <= 0:
                        continue

                    # Inspect the actual image schema first. This converts a hidden
                    # Earth Engine Image.select error into a readable per-layer message.
                    first_image = collection.first()
                    available_bands = first_image.bandNames().getInfo()
                    if spec["band"] not in available_bands:
                        raise ValueError(
                            f"Expected band '{spec['band']}' is not in {collection_id}. "
                            f"Available bands: {', '.join(map(str, available_bands[:20]))}"
                        )
                    selected = collection.select(spec["band"])
                    image = selected.median().rename(spec["output"]).clip(aoi)

                    # Earth Engine objects are lazy: collection.size() and bandNames()
                    # can succeed while the actual reducer fails only when pixels are
                    # requested. Force the real 38-point computation here. If NRTI has
                    # a server-side schema/reducer problem, the same layer falls back to
                    # OFFL before the frontend receives an error.
                    sampled = image.sampleRegions(
                        collection=features,
                        properties=["site_id", "site_name", "state", "latitude", "longitude"],
                        scale=7000, geometries=False, tileScale=4,
                    ).getInfo()
                    sampled_rows = (sampled or {}).get("features", [])

                    latest_ms = collection.aggregate_max("system:time_start").getInfo()
                    latest_iso = (
                        datetime.fromtimestamp(float(latest_ms) / 1000, timezone.utc).isoformat(timespec="seconds")
                        if latest_ms is not None else None
                    )
                    layers[key] = image
                    sampled_layer_rows[key] = sampled_rows
                    selected_collection = collection
                    selected_collection_id = collection_id
                    selected_count = count
                    latest_times[key] = latest_iso
                    attempt_log[key][-1]["status"] = "selected_and_evaluated"
                    break
                except Exception as exc:
                    sampled_layer_rows.pop(key, None)
                    safe_error = f"{type(exc).__name__}: {str(exc)[:220]}"
                    attempt_log[key].append({"collection": collection_id, "status": "query_error", "message": safe_error})
                    continue

            counts[key] = selected_count
            if layers[key] is not None:
                version = "NRTI" if "/NRTI/" in selected_collection_id else "OFFL"
                layer_status[key] = {
                    "status": "ready", "image_count": selected_count,
                    "collection": selected_collection_id, "collection_version": version,
                    "band": spec["band"], "latest_image_time_utc": latest_times[key],
                    "attempts": attempt_log[key],
                }
            else:
                errors = [x.get("message") for x in attempt_log[key] if x.get("message")]
                has_images = any(int(x.get("image_count") or 0) > 0 for x in attempt_log[key])
                if errors:
                    state = "query_error"
                    message = "Both NRTI and OFFL attempts failed. " + " | ".join(errors[:2])
                    layer_errors[key] = message[:500]
                else:
                    state = "no_recent_images"
                    message = f"No NRTI or OFFL imagery found for this layer in the last {days} days."
                layer_status[key] = {
                    "status": state, "image_count": 0, "band": spec["band"],
                    "message": message, "attempts": attempt_log[key],
                }

        total_images = sum(counts.values())
        if total_images <= 0:
            status_value = "no_recent_imagery" if not layer_errors else "partial_error"
            payload = {
                **connection, "status": status_value, "image_query_status": status_value,
                "samples": [], "sample_count": 0, "image_counts": counts,
                "layer_status": layer_status, "layer_errors": layer_errors,
                "no2_image_count": counts.get("no2", 0), "uvai_image_count": counts.get("uvai", 0),
                "co_image_count": counts.get("co", 0), "so2_image_count": counts.get("so2", 0),
                "days": days, "latest_image_time_utc": latest_times, "connector_build_id": CONNECTOR_BUILD_ID,
                "message": (f"No recent Sentinel-5P NRTI/OFFL L3 images were found over NCR in the last {days} days."
                            if not layer_errors else "Sentinel-5P could not query one or more L3 products. Review each layer's diagnostics."),
                "qa_note": "Sentinel-5P Level-3 assets are quality-screened during catalog ingestion using product-specific L2 QA criteria. The L3 images do not expose a qa_value band; VayuCommand checks the published science-band names before selection.",
            }
            with _LOCK:
                _CACHE.update({"at": time.time(), "payload": payload})
                _STATUS_CACHE.update({"at": time.time(), "payload": {
                    "status": status_value, "image_query_status": status_value,
                    "project_id": _project_id(), "message": payload["message"],
                    "source": "Copernicus Sentinel-5P / TROPOMI via Google Earth Engine",
                    "data_type": "Atmospheric columns and UV aerosol index; not surface PM2.5"}})
            return payload

        samples_by_id: dict[str, dict[str, Any]] = {}
        for key, image in layers.items():
            if image is None:
                continue
            spec = collection_specs[key]
            try:
                # Reuse the evaluated result from candidate selection. Do not run a
                # second median/sample query after a collection has been accepted.
                for feature in sampled_layer_rows.get(key, []):
                    props = feature.get("properties") or {}
                    site_id = str(props.get("site_id") or "")
                    if not site_id:
                        continue
                    row = samples_by_id.setdefault(site_id, {
                        "site_id": site_id, "site_name": props.get("site_name"),
                        "state": props.get("state"), "latitude": props.get("latitude"),
                        "longitude": props.get("longitude"),
                    })
                    value = props.get(spec["output"])
                    row[spec["output"]] = float(value) if value is not None else None
                if layer_status[key].get("status") == "ready":
                    layer_status[key]["valid_sample_count"] = sum(
                        1 for row in samples_by_id.values() if row.get(spec["output"]) is not None
                    )
            except Exception as exc:
                safe = f"{type(exc).__name__}: {str(exc)[:220]}"
                layer_errors[key] = safe
                layer_status[key] = {**layer_status.get(key, {}), "status": "sample_error", "message": safe}

        thumb_urls: dict[str, str | None] = {}
        for key, image in layers.items():
            thumb_urls[key] = None
            if image is None:
                continue
            spec = collection_specs[key]
            try:
                thumb_urls[key] = image.getThumbURL({
                    "region": aoi, "dimensions": 900, "min": spec["min"],
                    "max": spec["max"], "palette": spec["palette"],
                })
            except Exception as exc:
                layer_errors.setdefault(key + "_thumbnail", f"{type(exc).__name__}: {str(exc)[:160]}")

        samples = [row for row in samples_by_id.values()
                   if any(row.get(name) is not None for name in (
                       "no2_tropospheric_column_mol_m2", "uv_aerosol_index",
                       "co_total_column_mol_m2", "so2_total_column_mol_m2"))]
        if samples:
            status_value = "partial" if layer_errors or any(v.get("status") != "ready" for v in layer_status.values()) else "connected"
        else:
            status_value = "no_valid_pixels"

        status_messages = []
        ready_layers = [k.upper() for k, v in layer_status.items() if v.get("status") == "ready"]
        failed_layers = [k.upper() for k, v in layer_status.items() if v.get("status") not in {"ready", "no_recent_images"}]
        if ready_layers:
            status_messages.append("Available layers: " + ", ".join(ready_layers) + ".")
        if failed_layers:
            status_messages.append("Review failed layers: " + ", ".join(failed_layers) + ".")

        payload = {
            "status": status_value, "image_query_status": status_value,
            "connector_build_id": CONNECTOR_BUILD_ID,
            "source": "Copernicus Sentinel-5P / TROPOMI via Google Earth Engine",
            "project_id": _project_id(), "days": days,
            "window_start_utc": (end_py - timedelta(days=days)).isoformat(timespec="seconds"),
            "window_end_utc": end_py.isoformat(timespec="seconds"),
            "image_counts": counts, "layer_status": layer_status, "layer_errors": layer_errors,
            "layer_attempts": attempt_log,
            "no2_image_count": counts.get("no2", 0), "uvai_image_count": counts.get("uvai", 0),
            "co_image_count": counts.get("co", 0), "so2_image_count": counts.get("so2", 0),
            "latest_image_time_utc": latest_times, "sample_count": len(samples), "samples": samples,
            "no2_thumbnail_url": thumb_urls.get("no2"), "uvai_thumbnail_url": thumb_urls.get("uvai"),
            "co_thumbnail_url": thumb_urls.get("co"), "so2_thumbnail_url": thumb_urls.get("so2"),
            "pilot_scope": PILOT.public_config(),
            "message": (f"Sentinel-5P returned valid samples for {len(samples)} of {len(REGION_SITES)} Dwarka pilot reference points. "
                        + " ".join(status_messages)) if samples else
                       ("Satellite images were found, but no valid pixel was available at the configured Dwarka pilot reference point."),
            "interpretation_note": (
                "AOI is limited to the Dwarka pilot area. NO2, CO and SO2 are atmospheric column densities (mol/m²), not surface concentrations. "
                "UV Aerosol Index is dimensionless and can respond to absorbing aerosols such as smoke or dust. "
                "These layers support regional screening only; they cannot identify a specific factory, road, fire type or ground-level PM2.5 value."
            ),
            "qa_note": (
                "Sentinel-5P Level-3 assets are quality-screened during catalog ingestion using product-specific L2 QA criteria. "
                "The L3 assets do not expose a qa_value band. VayuCommand checks available science bands before selecting them."
            ),
        }
        with _LOCK:
            _CACHE.update({"at": time.time(), "payload": payload})
            _STATUS_CACHE.update({"at": time.time(), "payload": {
                "status": "authenticated", "image_query_status": status_value,
                "project_id": _project_id(), "message": payload["message"],
                "source": "Copernicus Sentinel-5P / TROPOMI via Google Earth Engine",
                "data_type": "NO2, CO and SO2 atmospheric columns plus UV aerosol index; not surface PM2.5",
            }})
        return payload
    except Exception as exc:
        raw_message = f"{type(exc).__name__}: {str(exc)[:260]}"
        if "qa_value" in raw_message.lower():
            message = ("Earth Engine returned a qa_value selection error. This VayuCommand connector build never requests qa_value; "
                       "it only selects published Level-3 science bands. Stop every older VayuCommand server window, start this build from its own folder, "
                       f"then refresh once. Diagnostic: {raw_message}")
        else:
            message = f"Earth Engine authentication worked, but Sentinel-5P processing failed: {raw_message}"
        payload = {**connection, "connector_build_id": CONNECTOR_BUILD_ID, "status": "query_error", "image_query_status": "query_error",
                   "samples": [], "image_counts": {}, "layer_status": {}, "layer_errors": {"query": message},
                   "message": message,
                   "qa_note": "L3 catalog products are quality-screened at ingestion; no qa_value band should be selected."}
        with _LOCK:
            _CACHE.update({"at": time.time(), "payload": payload})
        return payload
