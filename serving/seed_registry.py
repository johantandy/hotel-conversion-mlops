"""
seed_registry.py — wrap the existing model_v0.pkl so serving has a v0 without retraining.

Pipeline (CONTRACTS.md §1):
  model_v0.pkl  --skl2onnx-->  model.onnx  --parity-check-->  MLflow register v0 -> Production

Steps:
  1. Load model_v0.pkl (sklearn Pipeline).
  2. Convert the FULL pipeline to ONNX with ONE named input per feature column
     (CONTRACTS.md §1.1), zipmap disabled, outputs renamed to "label" / "probabilities"
     (§1.2/§1.3).
  3. Parity-check: max abs diff of predict_proba[:,1] (sklearn vs onnxruntime)
     <= PARITY_TOLERANCE (§1.4). FAIL CLOSED if exceeded.
  4. Compute baseline_loss = compute_loss(...) holdout log-loss (§3.1), reusing the
     exact train.py split/schema.
  5. Log ONNX artifact (onnx/model.onnx) + metrics baseline_loss, onnx_parity_max_abs_diff.
  6. Register model 'hotel-conversion' v0 and transition -> Production (§3).

Reuses (do NOT reinvent): NUMERIC/CATEGORICAL/TARGET + build_pipeline from train.py;
compute_loss from helper_functions.py.

Env (CONTRACTS.md §8.3): MLFLOW_TRACKING_URI, REGISTERED_MODEL_NAME, PARITY_TOLERANCE.
"""
from __future__ import annotations

import argparse
import hashlib
import os
import pickle
import sys

# --- Reuse the frozen schema + DS metric (CONTRACTS.md §1, §3.1). -----------------
# train.py / helper_functions.py live at the repo root (this file is in serving/).
# Put the repo root on sys.path so the imports resolve regardless of cwd, rather
# than reinventing the schema here.
_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from train import NUMERIC, CATEGORICAL, TARGET, build_pipeline  # noqa: E402,F401
from helper_functions import compute_loss  # noqa: E402

# The sklearn->ONNX conversion, parity check, and register-version logic now live in the
# SHARED serving/registry_utils.py (extracted so #3 retrain.py and #4 agentic tools reuse
# the identical implementation — no duplication). These re-exports keep seed_registry's
# public surface unchanged.
from registry_utils import (  # noqa: E402
    OUTPUT_LABEL,
    OUTPUT_PROBABILITIES,
    build_initial_types,
    convert_to_onnx,
    onnx_proba,
    parity_max_abs_diff,
    register_onnx_version,
)


def load_holdout(historical_csv):
    """Reproduce train.py's split/schema and return (X_val, y_val) holdout slice."""
    import pandas as pd
    from sklearn.model_selection import train_test_split

    df = pd.read_csv(historical_csv)
    X = df[NUMERIC + CATEGORICAL]
    y = df[TARGET]
    # Exact same split as train.py (do NOT reinvent).
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    return X_val, y_val


def parse_args(argv=None):
    default_model = os.path.join(_REPO_ROOT, "model_v0.pkl")
    default_hist = os.path.join(_REPO_ROOT, "candidate_data", "historical_training.csv")
    p = argparse.ArgumentParser(
        description="Convert model_v0.pkl -> ONNX, parity-check, register v0 -> Production."
    )
    p.add_argument(
        "--model-path",
        default=default_model,
        help="Path to the sklearn pickle (default: <repo>/model_v0.pkl).",
    )
    p.add_argument(
        "--historical-data",
        default=default_hist,
        help="Historical CSV for the holdout split (default: candidate_data/historical_training.csv).",
    )
    p.add_argument(
        "--mlflow-tracking-uri",
        default=os.environ.get("MLFLOW_TRACKING_URI", "http://localhost:5000"),
        help="MLflow tracking/registry URI (env MLFLOW_TRACKING_URI, default http://localhost:5000).",
    )
    p.add_argument(
        "--registered-model-name",
        default=os.environ.get("REGISTERED_MODEL_NAME", "hotel-conversion"),
        help="MLflow registered model name (env REGISTERED_MODEL_NAME, default hotel-conversion).",
    )
    p.add_argument(
        "--parity-tolerance",
        type=float,
        default=float(os.environ.get("PARITY_TOLERANCE", "1e-5")),
        help="Max abs predict_proba diff gate (env PARITY_TOLERANCE, default 1e-5).",
    )
    p.add_argument(
        "--target-opset",
        type=int,
        default=17,
        help="ONNX target opset (default 17, per CONTRACTS.md §1.2).",
    )
    p.add_argument(
        "--alias",
        default="champion",
        help="Registry alias to set on the seeded version (default 'champion'; aliases replace "
        "the deprecated Stages).",
    )
    p.add_argument(
        "--model-sha256",
        default=os.environ.get("MODEL_SHA256"),
        help="Expected SHA-256 of the .pkl; verified BEFORE unpickling (env MODEL_SHA256). "
        "pickle.load executes arbitrary code, so a substituted artifact = code execution. "
        "If omitted, the load proceeds with a warning (bundled/trusted artifact).",
    )
    return p.parse_args(argv)


def verify_pickle_integrity(path: str, expected_sha256: str | None) -> None:
    """Guard the pickle trust boundary. If an expected hash is given, fail closed on mismatch;
    otherwise warn that an unverified artifact is being unpickled (CONTRACTS.md security note)."""
    if not expected_sha256:
        print(
            f"[seed] WARNING: loading {path} without integrity check — pickle.load runs "
            "arbitrary code. Pass --model-sha256 (or MODEL_SHA256) to pin a trusted artifact."
        )
        return
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    actual = h.hexdigest()
    if actual.lower() != expected_sha256.strip().lower():
        raise SystemExit(
            f"[seed] ABORT: {path} sha256 {actual} != expected {expected_sha256} "
            "(refusing to unpickle an untrusted artifact)"
        )
    print(f"[seed] pickle integrity OK: sha256 {actual}")


def main(argv=None) -> None:
    args = parse_args(argv)

    # 1. Load the sklearn Pipeline (verify integrity first — pickle.load runs arbitrary code).
    print(f"[seed] loading sklearn pipeline: {args.model_path}")
    verify_pickle_integrity(args.model_path, args.model_sha256)
    with open(args.model_path, "rb") as f:
        model = pickle.load(f)

    # 2-6. Convert -> parity gate -> baseline_loss -> log artifact + metrics -> register ->
    # tag -> transition. All of this is the SHARED registry_utils core (identical to what
    # #3/#4 use); seed only supplies the seed-specific holdout, run name, and extra tags.
    X_holdout, y_holdout = load_holdout(args.historical_data)
    print(f"[seed] holdout rows: {len(X_holdout)}")
    print(f"[seed] converting full pipeline -> ONNX (target_opset={args.target_opset})")
    print(f"[seed] mlflow tracking uri: {args.mlflow_tracking_uri}")

    result = register_onnx_version(
        model,
        X_holdout,
        y_holdout,
        tracking_uri=args.mlflow_tracking_uri,
        registered_model_name=args.registered_model_name,
        alias=args.alias,
        parity_tolerance=args.parity_tolerance,
        target_opset=args.target_opset,
        run_name="seed_registry_v0",
        extra_tags={"seed": "true", "source_pickle": os.path.basename(args.model_path)},
    )

    version = result["version"]
    baseline_loss = result["baseline_loss"]
    diff = result["onnx_parity_max_abs_diff"]
    print(f"[seed] onnx_parity_max_abs_diff = {diff:.3e} (tolerance {args.parity_tolerance:.1e})")
    print(f"[seed] baseline_loss (holdout log-loss) = {baseline_loss:.6f}")
    print(f"[seed] logged onnx artifact at onnx/model.onnx (run_id={result['run_id']})")
    print(f"[seed] registered {args.registered_model_name} version {version}")
    print(
        f"[seed] aliased {args.registered_model_name} v{version} -> @{args.alias}. "
        f"baseline_loss={baseline_loss:.6f} onnx_parity_max_abs_diff={diff:.3e}"
    )


if __name__ == "__main__":
    main()
