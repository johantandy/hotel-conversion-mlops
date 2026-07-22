"""
model-sync — the MLflow <-> Triton bridge (CONTRACTS.md §6).

The ONLY component that performs MLflow stage transitions and the ONLY writer of the
Triton model repository. Exposes a tiny stdlib HTTP API the gateway calls on admin
actions (CONTRACTS.md §6.1) and a CLI for one-shot operations (seed_registry.py and the
retraining orchestrator both drive it via the CLI). Drives Triton via its REST
model-control API (CONTRACTS.md §6.3) — NO tritonclient, stdlib + requests + mlflow only.

Stages -> Triton model names (CONTRACTS.md §3):
    Production -> hotel_conversion_champion
    Staging    -> hotel_conversion_challenger
    Archived   -> retired; not served

Sync choreography (CONTRACTS.md §6.2), FAIL-CLOSED:
    download onnx -> write repo/<name>/<version>/model.onnx -> ensure config.pbtxt
      -> Triton load (load-new + repoint) -> poll /ready (verify) -> retire old version dirs
    On any load/readiness failure the new version dir is rolled back off disk and Triton is
    reloaded against the previous repo state, so the previously-serving version keeps serving
    and we NEVER repoint at a model that did not come up READY.

Env (CONTRACTS.md §8.3): SYNC_PORT, MLFLOW_TRACKING_URI, TRITON_URL,
MODEL_REPOSITORY_PATH (a.k.a. MODEL_REPO), REGISTERED_MODEL_NAME.
"""
from __future__ import annotations

import argparse
import http.server
import json
import os
import re
import shutil
import sys
import tempfile
import time

import requests

REGISTERED_MODEL_NAME = os.environ.get("REGISTERED_MODEL_NAME", "hotel-conversion")
MLFLOW_TRACKING_URI = os.environ.get("MLFLOW_TRACKING_URI", "http://mlflow:5000")
TRITON_URL = os.environ.get("TRITON_URL", "http://triton:8000").rstrip("/")
# Frozen contract name is MODEL_REPOSITORY_PATH; MODEL_REPO accepted as an alias.
MODEL_REPOSITORY_PATH = (
    os.environ.get("MODEL_REPOSITORY_PATH") or os.environ.get("MODEL_REPO") or "/models"
)
SYNC_PORT = int(os.environ.get("SYNC_PORT", "9000"))

CHAMPION_MODEL = "hotel_conversion_champion"
CHALLENGER_MODEL = "hotel_conversion_challenger"

# Registry ALIAS -> served Triton model name (aliases replace deprecated Stages).
#   @champion  -> hotel_conversion_champion   (the served model)
#   @challenger-> hotel_conversion_challenger (the A/B candidate)
# "archived" == a version carrying neither alias.
ALIAS_TO_MODEL = {
    "champion": CHAMPION_MODEL,
    "challenger": CHALLENGER_MODEL,
}

# MLflow artifact path the ONNX model is logged under (CONTRACTS.md §1.5/§3).
ONNX_ARTIFACT_PATH = "onnx/model.onnx"

# Readiness polling budget for a freshly loaded model (CONTRACTS.md §6.2 step 5).
READINESS_TIMEOUT_S = float(os.environ.get("SYNC_READINESS_TIMEOUT_S", "30"))
READINESS_POLL_S = float(os.environ.get("SYNC_READINESS_POLL_S", "0.5"))
HTTP_TIMEOUT_S = float(os.environ.get("SYNC_HTTP_TIMEOUT_S", "10"))

# config.pbtxt template (CONTRACTS.md §2.3). model-sync (re)writes this on every sync and
# PINS the exact target version via `version_policy: specific`, so Triton serves precisely
# the version we just projected — not merely the highest-numbered dir. This is what makes
# the readiness gate meaningful for rollback (target < an existing higher version dir).
CONFIG_PBTXT_TEMPLATE = """name: "{name}"
platform: "onnxruntime_onnx"
max_batch_size: 0
version_policy: {{ specific: {{ versions: [ {version} ] }} }}
input [
  {{ name: "price_ratio",    data_type: TYPE_FP32,   dims: [ -1, 1 ] }},
  {{ name: "lead_time_days", data_type: TYPE_FP32,   dims: [ -1, 1 ] }},
  {{ name: "star_rating",    data_type: TYPE_FP32,   dims: [ -1, 1 ] }},
  {{ name: "promo_flag",     data_type: TYPE_FP32,   dims: [ -1, 1 ] }},
  {{ name: "day_of_week",    data_type: TYPE_FP32,   dims: [ -1, 1 ] }},
  {{ name: "device",         data_type: TYPE_STRING, dims: [ -1, 1 ] }},
  {{ name: "market",         data_type: TYPE_STRING, dims: [ -1, 1 ] }}
]
output [
  {{ name: "label",         data_type: TYPE_INT64, dims: [ -1 ] }},
  {{ name: "probabilities", data_type: TYPE_FP32,  dims: [ -1, 2 ] }}
]
"""


class SyncError(RuntimeError):
    """Raised when a sync/stage operation fails (fail-closed: caller keeps old version)."""


# --------------------------------------------------------------------------------------
# MLflow registry access
# --------------------------------------------------------------------------------------

def _mlflow_client():
    """Return an MlflowClient bound to MLFLOW_TRACKING_URI (imported lazily)."""
    from mlflow.tracking import MlflowClient

    return MlflowClient(tracking_uri=MLFLOW_TRACKING_URI)


def _version_for_alias(client, alias: str):
    """Return the ModelVersion the registry alias points to, or None if the alias is unset."""
    try:
        return client.get_model_version_by_alias(REGISTERED_MODEL_NAME, alias)
    except Exception:  # noqa: BLE001 - alias not set / model missing
        return None


def _download_onnx(client, version: int, dst_dir: str) -> str:
    """
    Download the version's `onnx/model.onnx` artifact into dst_dir; return the local path.
    Resolves the artifact via the version's backing run (CONTRACTS.md §3).
    """
    import mlflow

    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mv = client.get_model_version(REGISTERED_MODEL_NAME, str(version))
    run_id = mv.run_id
    if not run_id:
        raise SyncError(f"version {version} has no backing run_id; cannot fetch artifact")
    os.makedirs(dst_dir, exist_ok=True)
    local = mlflow.artifacts.download_artifacts(
        artifact_uri=f"runs:/{run_id}/{ONNX_ARTIFACT_PATH}",
        dst_path=dst_dir,
    )
    if not os.path.isfile(local):
        raise SyncError(f"downloaded artifact is not a file: {local}")
    return local


def resolve(alias: str):
    """
    Resolve the version the registry ALIAS points to AND download its ONNX artifact.

    Returns a dict {"version": int, "run_id": str, "onnx_path": str} or None if the alias is
    unset. `alias` is one of champion / challenger (aliases replace the deprecated Stages).
    """
    if alias not in ALIAS_TO_MODEL:
        raise ValueError(f"unsupported alias {alias!r}; expected one of {list(ALIAS_TO_MODEL)}")
    client = _mlflow_client()
    mv = _version_for_alias(client, alias)
    if mv is None:
        return None
    version = int(mv.version)
    # Stage the artifact in a TEMP dir (not under MODEL_REPOSITORY_PATH): keeps the Triton repo
    # clean (no stray .sync_download) and works from any context, incl. a host where /models is
    # read-only. Caller removes it (via os.path.dirname(onnx_path)).
    scratch = tempfile.mkdtemp(prefix=f"syncdl_{alias}_{version}_")
    onnx_path = _download_onnx(client, version, scratch)
    return {"version": version, "run_id": mv.run_id, "onnx_path": onnx_path}


# --------------------------------------------------------------------------------------
# Triton model-control REST (CONTRACTS.md §6.3) — NO tritonclient.
# --------------------------------------------------------------------------------------

def triton_load(model_name: str) -> None:
    """POST {TRITON_URL}/v2/repository/models/{model_name}/load (CONTRACTS.md §6.3)."""
    url = f"{TRITON_URL}/v2/repository/models/{model_name}/load"
    resp = requests.post(url, timeout=HTTP_TIMEOUT_S)
    if resp.status_code != 200:
        raise SyncError(f"Triton load {model_name} failed: HTTP {resp.status_code} {resp.text}")


def triton_unload(model_name: str) -> None:
    """POST {TRITON_URL}/v2/repository/models/{model_name}/unload (CONTRACTS.md §6.3)."""
    url = f"{TRITON_URL}/v2/repository/models/{model_name}/unload"
    resp = requests.post(url, timeout=HTTP_TIMEOUT_S)
    if resp.status_code != 200:
        raise SyncError(f"Triton unload {model_name} failed: HTTP {resp.status_code} {resp.text}")


def triton_ready(model_name: str, version: int | None = None) -> bool:
    """
    Readiness check. When `version` is given, hit the VERSION-SPECIFIC endpoint
    /v2/models/{name}/versions/{version}/ready so we verify the exact target version, not
    whatever version the model currently happens to serve (CONTRACTS.md §5.3).
    """
    if version is None:
        url = f"{TRITON_URL}/v2/models/{model_name}/ready"
    else:
        url = f"{TRITON_URL}/v2/models/{model_name}/versions/{version}/ready"
    try:
        resp = requests.get(url, timeout=HTTP_TIMEOUT_S)
    except requests.RequestException:
        return False
    return resp.status_code == 200


def _wait_until_ready(model_name: str, version: int, timeout_s: float) -> None:
    """Poll the target VERSION's readiness until READY or raise SyncError (fail-closed gate)."""
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if triton_ready(model_name, version):
            return
        time.sleep(READINESS_POLL_S)
    if triton_ready(model_name, version):
        return
    raise SyncError(
        f"Triton model {model_name} v{version} did not become READY within {timeout_s}s"
    )


# --------------------------------------------------------------------------------------
# Model repository writer
# --------------------------------------------------------------------------------------

def _model_dir(triton_name: str) -> str:
    return os.path.join(MODEL_REPOSITORY_PATH, triton_name)


def _existing_version_dirs(triton_name: str):
    """Return the sorted list of integer version dirs currently on disk for a model."""
    base = _model_dir(triton_name)
    if not os.path.isdir(base):
        return []
    out = []
    for entry in os.listdir(base):
        if entry.isdigit() and os.path.isdir(os.path.join(base, entry)):
            out.append(int(entry))
    return sorted(out)


def _config_path(triton_name: str) -> str:
    return os.path.join(_model_dir(triton_name), "config.pbtxt")


def _read_pinned_version(triton_name: str) -> int | None:
    """Return the version currently pinned in config.pbtxt (version_policy specific), or None."""
    cfg = _config_path(triton_name)
    if not os.path.isfile(cfg):
        return None
    try:
        with open(cfg, encoding="utf-8") as fh:
            text = fh.read()
    except OSError:
        return None
    m = re.search(r"versions:\s*\[\s*(\d+)\s*\]", text)
    return int(m.group(1)) if m else None


def _write_config(triton_name: str, version: int) -> None:
    """(Re)write config.pbtxt pinning the EXACT target version (CONTRACTS.md §2.3)."""
    os.makedirs(_model_dir(triton_name), exist_ok=True)
    with open(_config_path(triton_name), "w", encoding="utf-8") as fh:
        fh.write(CONFIG_PBTXT_TEMPLATE.format(name=triton_name, version=version))


def _write_onnx(triton_name: str, version: int, src_onnx: str) -> str:
    """Project src_onnx into repo/<triton_name>/<version>/model.onnx; return dest path."""
    vdir = os.path.join(_model_dir(triton_name), str(version))
    os.makedirs(vdir, exist_ok=True)
    dst = os.path.join(vdir, "model.onnx")
    shutil.copyfile(src_onnx, dst)
    return dst


# --------------------------------------------------------------------------------------
# Core: sync one model name to one MLflow version, fail-closed
# --------------------------------------------------------------------------------------

def sync_model(triton_name: str, version: int, src_onnx: str | None = None) -> int:
    """
    Sync a Triton model name to a specific MLflow version (CONTRACTS.md §6.2), FAIL-CLOSED.

    Steps: download onnx (unless src_onnx supplied) -> write repo/<name>/<version>/model.onnx
    -> (re)write config.pbtxt PINNING the exact target version -> Triton `load` -> poll the
    TARGET VERSION's `/ready` (verify) -> retire stale version dirs. Because the config pins
    `version_policy: specific:[version]`, Triton serves exactly this version regardless of
    whether higher-numbered dirs exist — so the readiness gate is meaningful even on rollback
    (target < an existing version). On any load/readiness failure the freshly-written version
    dir is removed, the config is restored to the previously pinned version and reloaded, so
    the previously-serving version keeps serving; we NEVER repoint at a model that failed to
    come up READY. Returns the served version.
    """
    if triton_name not in (CHAMPION_MODEL, CHALLENGER_MODEL):
        raise ValueError(f"unknown triton model name {triton_name!r}")
    version = int(version)

    prev_pinned = _read_pinned_version(triton_name)  # what to revert to on failure
    prior_versions = [v for v in _existing_version_dirs(triton_name) if v != version]

    # Obtain the ONNX bytes for this version (self-contained if src_onnx not provided).
    tmp_dir = None
    if src_onnx is None:
        client = _mlflow_client()
        tmp_dir = tempfile.mkdtemp(prefix=f"syncdl_{triton_name}_{version}_")  # temp, not under the repo
        src_onnx = _download_onnx(client, version, tmp_dir)

    vdir = os.path.join(_model_dir(triton_name), str(version))
    self_written = not os.path.isdir(vdir)
    try:
        _write_onnx(triton_name, version, src_onnx)
        _write_config(triton_name, version)  # PIN the exact target version

        # load + verify the EXACT target version (fail-closed gate).
        try:
            triton_load(triton_name)
            _wait_until_ready(triton_name, version, READINESS_TIMEOUT_S)
        except SyncError as exc:
            # FAIL CLOSED: remove the just-written version dir (only if we created it),
            # restore the previously pinned config, and reload so the prior good version
            # keeps serving. We never leave the champion repointed at a non-READY model.
            if self_written and os.path.isdir(vdir):
                shutil.rmtree(vdir, ignore_errors=True)
            if prev_pinned is not None and prev_pinned != version:
                _write_config(triton_name, prev_pinned)
                try:
                    triton_load(triton_name)
                    _wait_until_ready(triton_name, prev_pinned, READINESS_TIMEOUT_S)
                except SyncError:
                    pass  # best-effort revert; dir + config are restored regardless
            raise SyncError(
                f"sync {triton_name} -> v{version} failed, previous version left serving: {exc}"
            ) from exc

        # Success: the target version is READY and pinned. Retire stale version dirs. No
        # reload needed — the config already pins `version`, which stays on disk.
        for old in prior_versions:
            shutil.rmtree(os.path.join(_model_dir(triton_name), str(old)), ignore_errors=True)
        return version
    finally:
        if tmp_dir and os.path.isdir(tmp_dir):
            shutil.rmtree(tmp_dir, ignore_errors=True)


# --------------------------------------------------------------------------------------
# Reconcile / stage transitions (CONTRACTS.md §6.1)
# --------------------------------------------------------------------------------------

def sync_champion() -> dict:
    """Project the version aliased @champion into hotel_conversion_champion."""
    return _sync_alias("champion", CHAMPION_MODEL)


def sync_challenger() -> dict:
    """Project the version aliased @challenger into hotel_conversion_challenger."""
    return _sync_alias("challenger", CHALLENGER_MODEL)


def _sync_alias(alias: str, triton_name: str) -> dict:
    resolved = resolve(alias)
    if resolved is None:
        return {"model": triton_name, "alias": alias, "version": None, "status": "no_version"}
    try:
        served = sync_model(triton_name, resolved["version"], src_onnx=resolved["onnx_path"])
    finally:
        scratch = os.path.dirname(resolved["onnx_path"])
        if os.path.isdir(scratch):
            shutil.rmtree(scratch, ignore_errors=True)
    return {"model": triton_name, "alias": alias, "version": served, "status": "synced"}


def reconcile() -> dict:
    """
    Idempotent: make Triton match the registry aliases for both roles, fail-closed (§6.2).
    A failure syncing one role does not silently repoint it; the error is reported per role.
    """
    result = {}
    for alias, triton_name in ALIAS_TO_MODEL.items():
        try:
            result[triton_name] = _sync_alias(alias, triton_name)
        except SyncError as exc:
            result[triton_name] = {
                "model": triton_name,
                "alias": alias,
                "status": "failed",
                "error": str(exc),
            }
    return result


def promote() -> dict:
    """
    Point @champion at the current @challenger version, clear @challenger, then sync champion.

    Setting the @champion alias MOVES it (the old champion simply loses the alias — no explicit
    archive). Fail-closed: if the champion sync fails, the alias is set but Triton keeps serving
    the previous champion (the error is raised for the caller to surface/rollback).
    """
    client = _mlflow_client()
    chal = _version_for_alias(client, "challenger")
    if chal is None:
        raise SyncError("no @challenger version to promote")
    client.set_registered_model_alias(REGISTERED_MODEL_NAME, "champion", chal.version)  # moves @champion
    try:
        client.delete_registered_model_alias(REGISTERED_MODEL_NAME, "challenger")  # slot now empty
    except Exception:  # noqa: BLE001 - best-effort; alias may already be gone
        pass
    served = sync_model(CHAMPION_MODEL, int(chal.version))
    return {"status": "promoted", "champion_version": str(served)}


def rollback(version: int | None = None) -> dict:
    """
    Point @champion back at a prior version, then sync champion (fail-closed).

    If `version` is given (CLI), @champion moves to it. If omitted (the gateway's empty-body
    POST /rollback), the most recent non-champion version is used as the prior known-good.
    """
    client = _mlflow_client()
    if version is None:
        champ = _version_for_alias(client, "champion")
        champ_v = int(champ.version) if champ else None
        allv = [int(mv.version) for mv in client.search_model_versions(f"name='{REGISTERED_MODEL_NAME}'")]
        priors = [v for v in allv if v != champ_v]
        if not priors:
            raise SyncError("no prior version available to roll back to")
        version = max(priors)
    version = int(version)
    client.set_registered_model_alias(REGISTERED_MODEL_NAME, "champion", version)
    served = sync_model(CHAMPION_MODEL, version)
    return {"status": "rolled_back", "champion_version": str(served)}


# --------------------------------------------------------------------------------------
# HTTP API (CONTRACTS.md §6.1) — called by the gateway
# --------------------------------------------------------------------------------------

class Handler(http.server.BaseHTTPRequestHandler):
    """Routes: POST /promote, POST /rollback, POST /reconcile, GET /healthz (§6.1)."""

    def log_message(self, fmt, *args):  # noqa: N802 - quieter default logging
        sys.stderr.write("model-sync %s - %s\n" % (self.address_string(), fmt % args))

    def do_GET(self):  # noqa: N802
        if self.path == "/healthz":
            self._respond(200, {"status": "ok"})
        else:
            self._respond(404, {"error": "not_found"})

    def do_POST(self):  # noqa: N802
        dispatch = {
            "/promote": promote,
            "/rollback": rollback,
            "/reconcile": reconcile,
        }
        fn = dispatch.get(self.path)
        if fn is None:
            self._respond(404, {"error": "not_found"})
            return
        # Drain any request body (bodies are `{}`; ignored per CONTRACTS.md §6.1).
        length = int(self.headers.get("Content-Length") or 0)
        if length:
            self.rfile.read(length)
        try:
            self._respond(200, fn())
        except SyncError as exc:
            self._respond(500, {"status": "error", "error": str(exc)})
        except Exception as exc:  # noqa: BLE001 - surface any registry/IO error as 500
            self._respond(500, {"status": "error", "error": repr(exc)})

    def _respond(self, code: int, payload: dict):
        body = json.dumps(payload).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def serve() -> None:
    server = http.server.ThreadingHTTPServer(("0.0.0.0", SYNC_PORT), Handler)
    print(f"model-sync listening on :{SYNC_PORT}", flush=True)
    server.serve_forever()


# --------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------

def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="model-sync",
        description="MLflow <-> Triton bridge (CONTRACTS.md §6).",
    )
    sub = parser.add_subparsers(dest="command")
    sub.add_parser("serve", help="run the HTTP API (default; used by the container CMD)")
    sub.add_parser("sync-champion", help="project the @champion version -> hotel_conversion_champion")
    sub.add_parser("sync-challenger", help="project the @challenger version -> hotel_conversion_challenger")
    sub.add_parser("reconcile", help="make Triton match the @champion/@challenger aliases")
    sub.add_parser("promote", help="point @champion at the @challenger version, then sync champion")
    rb = sub.add_parser("rollback", help="point @champion back at a prior version, then sync champion")
    rb.add_argument(
        "version",
        nargs="?",
        type=int,
        default=None,
        help="prior known-good MLflow version to restore (default: latest Archived)",
    )
    return parser


def main(argv=None) -> int:
    args = _build_parser().parse_args(argv)
    command = args.command or "serve"

    if command == "serve":
        serve()
        return 0

    handlers = {
        "sync-champion": sync_champion,
        "sync-challenger": sync_challenger,
        "reconcile": reconcile,
        "promote": promote,
    }
    try:
        if command == "rollback":
            result = rollback(args.version)
        else:
            result = handlers[command]()
    except SyncError as exc:
        print(json.dumps({"status": "error", "error": str(exc)}), flush=True)
        return 1
    print(json.dumps(result), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
