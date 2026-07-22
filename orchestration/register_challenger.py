"""
register_challenger.py — register a *genuinely different algorithm* as @challenger for an A/B.

The README's A/B question is explicitly about testing a different ALGORITHM (not just a refit).
This trains a HistGradientBoostingClassifier over the SAME fixed feature schema (the DS lever set,
§3.1), ONNX-converts + parity-checks it, and registers a new version aliased @challenger — reusing
retrain.py's frozen pipeline/registration path (no reinvented logic). `make reconcile` then loads it
into Triton as hotel_conversion_challenger, and the gateway split routes traffic to it.

This is demo/bootstrap tooling for the A/B walkthrough — NOT part of the automated retrain path
(#3 trains LR candidates on the recent window). Usage:

    python orchestration/register_challenger.py [--model-family hist_gradient_boosting]
"""
from __future__ import annotations

import argparse
import os
import sys

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
for _p in (_REPO_ROOT, os.path.join(_REPO_ROOT, "serving"),
           os.path.join(_REPO_ROOT, "orchestration")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import retrain  # noqa: E402  (frozen train_candidate/_build_pipeline_from_spec + package_and_register)
from train import NUMERIC, CATEGORICAL, TARGET  # noqa: E402


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Register a different-algorithm challenger -> @challenger.")
    p.add_argument("--model-family", default="hist_gradient_boosting",
                   choices=["hist_gradient_boosting", "logistic_regression"],
                   help="Challenger architecture (default: hist_gradient_boosting).")
    p.add_argument("--historical-data",
                   default=os.path.join(_REPO_ROOT, "candidate_data", "historical_training.csv"))
    p.add_argument("--tracking-uri",
                   default=os.environ.get("MLFLOW_TRACKING_URI", "http://localhost:5000"))
    a = p.parse_args(argv)

    import pandas as pd
    from sklearn.model_selection import train_test_split

    df = pd.read_csv(a.historical_data)
    X, y = df[NUMERIC + CATEGORICAL], df[TARGET]
    # Same split convention as seed_registry/train.py: hold out 20% for parity + baseline_loss.
    X_tr, X_val, y_tr, y_val = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    spec = {"model_family": a.model_family}
    print(f"[challenger] training {a.model_family} on {len(X_tr)} rows (fixed feature schema)")
    model = retrain._build_pipeline_from_spec(spec)
    model.fit(X_tr, y_tr)

    print(f"[challenger] ONNX-convert + parity-check + register -> @challenger "
          f"(tracking_uri={a.tracking_uri})")
    res = retrain.package_and_register(
        model, (X_val, y_val),
        tracking_uri=a.tracking_uri,
        run_name=f"challenger_{a.model_family}",
        extra_tags={"challenger_demo": "true", "model_family": a.model_family},
    )
    print(f"[challenger] registered v{res['version']} -> @challenger  "
          f"baseline_loss={res['baseline_loss']:.6f}  "
          f"onnx_parity_max_abs_diff={res['onnx_parity_max_abs_diff']:.3e}")
    print("[challenger] next: `make reconcile` (load into Triton), `make split PCT=50`, "
          "`make ab-traffic DAY=45`, `make ab DAY=45`")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
