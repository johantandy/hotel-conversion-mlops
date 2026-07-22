"""
registry_utils.py — the SHARED sklearn->ONNX conversion + parity-check + MLflow
register-version core (CONTRACTS.md §1, §3).

Extracted from seed_registry.py so that EVERY producer of a new `hotel-conversion`
registry version goes through one implementation:

  - seed_registry.py            (deliverable #1: seed model_v0 -> Production)
  - orchestration/retrain.py    (deliverable #3: package_and_register a retrain candidate)
  - agentic/tools.py            (deliverable #4: register an agent-proposed candidate)

There is exactly ONE copy of the frozen ONNX contract (§1.1 input order/types, §1.2 zipmap
off + opset, §1.3 renamed outputs, §1.4 parity gate) and ONE copy of the register->tag->
transition flow (§3, §3.1). Downstream code MUST import from here — never re-implement.

Reuses (do NOT reinvent): NUMERIC/CATEGORICAL/TARGET from train.py; compute_loss from
helper_functions.py. Both live at the repo root; this file is in serving/.
"""
from __future__ import annotations

import os
import sys

import numpy as np

# --- Reuse the frozen schema + DS metric (CONTRACTS.md §1, §3.1). -----------------
# train.py / helper_functions.py live at the repo root (this file is in serving/).
# Put the repo root on sys.path so imports resolve regardless of cwd.
_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from train import NUMERIC, CATEGORICAL, TARGET, build_pipeline  # noqa: E402,F401
from helper_functions import compute_loss  # noqa: E402


# Frozen ONNX outputs (CONTRACTS.md §1.3): "label" (INT64 [N]), "probabilities" (FP32 [N,2]).
# Served proba = probabilities[:, 1] (P(converted=1)).
OUTPUT_LABEL = "label"
OUTPUT_PROBABILITIES = "probabilities"

# Frozen ONNX artifact path (CONTRACTS.md §1.5/§3). model-sync downloads exactly this.
ONNX_ARTIFACT_DIR = "onnx"
ONNX_ARTIFACT_PATH = "onnx/model.onnx"

# Frozen per-version metadata keys (CONTRACTS.md §3.1).
BASELINE_LOSS_KEY = "baseline_loss"
PARITY_KEY = "onnx_parity_max_abs_diff"

DEFAULT_TARGET_OPSET = 17
DEFAULT_PARITY_TOLERANCE = 1e-5


# ----------------------------------------------------------------------------------
# sklearn -> ONNX conversion (CONTRACTS.md §1.1/§1.2/§1.3)
# ----------------------------------------------------------------------------------

def build_initial_types():
    """Return skl2onnx initial_types: one named input per column (CONTRACTS.md §1.1).

    5 numerics -> FloatTensorType([None,1]); device/market -> StringTensorType([None,1]),
    in the exact frozen order price_ratio, lead_time_days, star_rating, promo_flag,
    day_of_week, device, market.
    """
    from skl2onnx.common.data_types import FloatTensorType, StringTensorType

    return (
        [(c, FloatTensorType([None, 1])) for c in NUMERIC]
        + [(c, StringTensorType([None, 1])) for c in CATEGORICAL]
    )


def convert_to_onnx(model, target_opset: int = DEFAULT_TARGET_OPSET) -> bytes:
    """Convert the FULL sklearn pipeline to ONNX (CONTRACTS.md §1).

    - one named input per feature column (§1.1)
    - zipmap disabled so probabilities is a plain [N,2] float tensor (§1.2)
    - graph outputs renamed to the frozen names "label" / "probabilities" (§1.3)
    Returns the serialized ONNX model bytes.
    """
    from skl2onnx import convert_sklearn

    onx = convert_sklearn(
        model,
        initial_types=build_initial_types(),
        options={id(model): {"zipmap": False}},
        target_opset=target_opset,
    )
    if len(onx.graph.output) != 2:
        raise ValueError(f"expected 2 ONNX graph outputs, got {len(onx.graph.output)}")
    onx.graph.output[0].name = OUTPUT_LABEL
    onx.graph.output[1].name = OUTPUT_PROBABILITIES
    return onx.SerializeToString()


# ----------------------------------------------------------------------------------
# Parity check (CONTRACTS.md §1.4) — the registration gate
# ----------------------------------------------------------------------------------

def _onnx_feeds(X):
    """Build the per-column onnxruntime feed dict from a DataFrame (CONTRACTS.md §1.1).

    Numerics -> float32 [N,1]; device/market -> object/str [N,1].
    """
    feeds = {}
    for c in NUMERIC:
        feeds[c] = X[c].to_numpy(dtype=np.float32).reshape(-1, 1)
    for c in CATEGORICAL:
        feeds[c] = np.array([str(v) for v in X[c]], dtype=object).reshape(-1, 1)
    return feeds


def onnx_proba(onnx_bytes: bytes, X) -> np.ndarray:
    """Run onnxruntime and return P(converted=1) = probabilities[:,1] (§1.3)."""
    import onnxruntime as ort

    sess = ort.InferenceSession(onnx_bytes, providers=["CPUExecutionProvider"])
    out_names = [o.name for o in sess.get_outputs()]
    outputs = sess.run(out_names, _onnx_feeds(X))
    probs = np.asarray(outputs[out_names.index(OUTPUT_PROBABILITIES)])
    return probs[:, 1]


def parity_max_abs_diff(model, onnx_bytes: bytes, X_holdout) -> float:
    """max|sklearn.predict_proba[:,1] - onnxruntime proba[:,1]| over X_holdout (§1.4)."""
    sk = model.predict_proba(X_holdout)[:, 1]
    ox = onnx_proba(onnx_bytes, X_holdout)
    return float(np.max(np.abs(sk - ox)))


def assert_parity(model, onnx_bytes: bytes, X_holdout, tolerance: float = DEFAULT_PARITY_TOLERANCE) -> float:
    """Run the §1.4 parity gate; return the diff or raise AssertionError (FAIL CLOSED)."""
    diff = parity_max_abs_diff(model, onnx_bytes, X_holdout)
    assert diff <= tolerance, (
        f"ONNX parity check FAILED: max abs diff {diff:.3e} > tolerance {tolerance:.1e} "
        f"(CONTRACTS.md §1.4, fail closed)"
    )
    return diff


# ----------------------------------------------------------------------------------
# Register a new MLflow version (CONTRACTS.md §3 / §3.1) — convert -> parity -> log -> register
# ----------------------------------------------------------------------------------

def register_onnx_version(
    model,
    X_holdout,
    y_holdout,
    *,
    tracking_uri: str,
    registered_model_name: str = "hotel-conversion",
    alias: str | None = None,
    parity_tolerance: float = DEFAULT_PARITY_TOLERANCE,
    target_opset: int = DEFAULT_TARGET_OPSET,
    run_name: str | None = None,
    extra_tags: dict | None = None,
    baseline_loss: float | None = None,
) -> dict:
    """Convert a fitted sklearn pipeline to ONNX, gate on parity, compute baseline_loss,
    log the ONNX artifact + frozen metrics, register a new `hotel-conversion` version,
    mirror the metrics as version tags, and (optionally) point `alias` at it.

    This is the single shared "package + register" core reused by seed_registry.py (#1),
    orchestration/retrain.py::package_and_register (#3), and agentic/tools.py (#4).

    Args:
        model: fitted sklearn Pipeline (build_pipeline()-shaped; 7 frozen features).
        X_holdout, y_holdout: holdout slice for parity + baseline_loss.
        alias: if given, set this registry ALIAS on the new version — "champion" (the served
            model, #1 seed / a promoted winner) or "challenger" (a #3/#4 A/B candidate).
            Aliases replace the deprecated Stages; "archived" == a version with no alias.
        baseline_loss: precomputed holdout log-loss; if None it is computed here via
            helper_functions.compute_loss on (y_holdout, predict_proba[:,1]) (§3.1).

    Returns: {"version": int, "run_id": str, "baseline_loss": float,
              "onnx_parity_max_abs_diff": float}.
    """
    import mlflow
    import mlflow.onnx
    import onnx as onnx_mod
    from mlflow.tracking import MlflowClient

    onnx_bytes = convert_to_onnx(model, target_opset=target_opset)
    diff = assert_parity(model, onnx_bytes, X_holdout, tolerance=parity_tolerance)

    if baseline_loss is None:
        baseline_loss = float(compute_loss(y_holdout, model.predict_proba(X_holdout)[:, 1]))
    baseline_loss = float(baseline_loss)

    mlflow.set_tracking_uri(tracking_uri)
    onnx_model = onnx_mod.load_model_from_string(onnx_bytes)

    with mlflow.start_run(run_name=run_name) as run:
        mlflow.log_metric(BASELINE_LOSS_KEY, baseline_loss)
        mlflow.log_metric(PARITY_KEY, diff)
        tags = {BASELINE_LOSS_KEY: baseline_loss, PARITY_KEY: diff}
        if extra_tags:
            tags.update(extra_tags)
        mlflow.set_tags(tags)
        # Artifact path "onnx" => the model file lands at onnx/model.onnx (§1.5/§3).
        mlflow.onnx.log_model(
            onnx_model,
            artifact_path=ONNX_ARTIFACT_DIR,
            registered_model_name=registered_model_name,
        )
        run_id = run.info.run_id

    client = MlflowClient()
    versions = client.search_model_versions(
        f"name='{registered_model_name}' and run_id='{run_id}'"
    )
    if not versions:
        raise RuntimeError(
            f"no registered version found for {registered_model_name} run_id={run_id}"
        )
    version = max(versions, key=lambda v: int(v.version)).version

    # Mirror metrics onto the model version as tags (per-version metadata, §3.1). The drift
    # monitor reads baseline_loss from exactly this tag on the champion version.
    client.set_model_version_tag(registered_model_name, version, BASELINE_LOSS_KEY, str(baseline_loss))
    client.set_model_version_tag(registered_model_name, version, PARITY_KEY, str(diff))

    if alias is not None:
        # Aliases replace deprecated Stages: set_registered_model_alias MOVES the alias off any
        # prior version (the old holder simply loses it — no explicit "archive" step). So
        # promoting @champion to a new version implicitly demotes the previous champion.
        client.set_registered_model_alias(registered_model_name, alias, version)

    return {
        "version": int(version),
        "run_id": run_id,
        BASELINE_LOSS_KEY: baseline_loss,
        PARITY_KEY: diff,
    }
