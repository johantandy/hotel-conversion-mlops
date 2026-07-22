"""
retrain.py — Deliverable #3 core.

The retrain-on-drift orchestration: assemble a fixed sliding window ending at D-2, train a
candidate, package+register it (ONNX + parity + Staging), gate it on the D-1 held-out slice,
and auto-promote via the serving stack on pass. Callable by both the Airflow DAG and the sim.
Contract: DOWNSTREAM_CONTRACTS.md §2. Design: ORCHESTRATION_PLAN.md.

Reuse (do NOT reinvent):
  - train.build_pipeline / NUMERIC / CATEGORICAL / TARGET     (schema + default LR pipeline)
  - serving/registry_utils.register_onnx_version              (ONNX + parity + register + tag)
  - helper_functions.compute_loss                             (the gate metric)
  - serving/model_sync/sync.promote                           (the fail-closed promote path)
"""
from __future__ import annotations

import os
import pickle
import sys

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
for _p in (_REPO_ROOT, os.path.join(_REPO_ROOT, "serving")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from train import NUMERIC, CATEGORICAL, TARGET, build_pipeline  # noqa: E402,F401
from helper_functions import compute_loss  # noqa: E402
import registry_utils  # noqa: E402  (SHARED ONNX/parity/register core — reused, not duplicated)

DEFAULT_WINDOW = 14
DEFAULT_MARGIN = 0.01
DEFAULT_DATA_DIR = "candidate_data/production_stream"
DEFAULT_TRACKING_URI = os.environ.get("MLFLOW_TRACKING_URI", "http://localhost:5000")

# Offline champion fallback (serving/registry down): the bundled seed model (§1.3 fallback).
_MODEL_V0_PATH = os.path.join(_REPO_ROOT, "model_v0.pkl")


def day_csv_path(day: int, data_dir: str = DEFAULT_DATA_DIR) -> str:
    """Absolute path to a production-stream day file: day_{day:03d}.csv (§0)."""
    base = data_dir if os.path.isabs(data_dir) else os.path.join(_REPO_ROOT, data_dir)
    return os.path.join(base, f"day_{day:03d}.csv")


# ----------------------------------------------------------------------------------
# 1. assemble_window — fixed-size sliding window ending at D-2 (§2, FROZEN)
# ----------------------------------------------------------------------------------

def assemble_window(eval_day: int, W: int = DEFAULT_WINDOW,
                    data_dir: str = DEFAULT_DATA_DIR) -> list[str]:
    """FROZEN (§2). Return day CSV paths for [D-2-W+1 .. D-2], D = eval_day.

    Fixed-size sliding window. INVARIANT: max training day <= D-2 (NEVER D-1 or D). Clamp the
    low end at day 1; return existing paths in ascending day order.
    """
    hi = eval_day - 2                       # newest trainable day (asymmetric latency, §0)
    if hi < 1:
        return []                           # nothing trainable yet (D <= 2)
    lo = max(1, hi - W + 1)
    days = list(range(lo, hi + 1))

    # HARD INVARIANT: the training window never reaches D-1 or D.
    assert max(days) <= eval_day - 2, (
        f"window max day {max(days)} > D-2 ({eval_day - 2}); training must stay <= D-2 (§0/§2)"
    )

    paths = [day_csv_path(d, data_dir) for d in days]
    return [p for p in paths if os.path.isfile(p)]


# ----------------------------------------------------------------------------------
# 2. train_candidate — architecture-agnostic; default = the current LR pipeline (§2)
# ----------------------------------------------------------------------------------

def _spec_as_dict(spec) -> dict:
    """Normalize a CandidateSpec (dict OR dataclass-like object) to a plain dict."""
    if spec is None:
        return {}
    if isinstance(spec, dict):
        return dict(spec)
    # dataclass / simple attribute object (agentic CandidateSpec, #4)
    fields = ("model_family", "hyperparams", "feature_interactions", "calibration", "scaling")
    return {f: getattr(spec, f) for f in fields if getattr(spec, f, None) is not None}


def _build_classifier(model_family: str, hyperparams: dict):
    """Instantiate the classifier for a spec's model_family (§3.1 enum, ONNX-convertible)."""
    hp = dict(hyperparams or {})
    if model_family in (None, "logistic_regression"):
        from sklearn.linear_model import LogisticRegression
        params = {"max_iter": 1000}          # match train.build_pipeline's default
        params.update(hp)
        return LogisticRegression(**params)
    if model_family == "hist_gradient_boosting":
        from sklearn.ensemble import HistGradientBoostingClassifier
        return HistGradientBoostingClassifier(**hp)
    raise ValueError(
        f"unsupported model_family {model_family!r}; expected "
        "'logistic_regression' | 'hist_gradient_boosting' (§3.1)"
    )


def _build_pipeline_from_spec(spec):
    """Build an (unfitted) pipeline over the FIXED feature schema for `spec`.

    spec None / empty  => train.build_pipeline() verbatim (the frozen default LR).
    Otherwise construct from the DS lever set (§3.1): model_family / hyperparams / scaling /
    calibration / feature_interactions — all skl2onnx-convertible — over the SAME
    NUMERIC + CATEGORICAL columns (invent no inputs).

    feature_interactions are REALIZED here: each requested numeric pair gets its own
    PolynomialFeatures(interaction_only) branch that materializes the cross term (the base
    columns it re-emits are harmless duplicates of the passthrough `num` branch). The pairs are
    numeric-only — schema.validate_spec rejects categorical-involving pairs, since a mixed
    interaction isn't cleanly ONNX-convertible for parity/serving.
    """
    s = _spec_as_dict(spec)
    if not s:
        return build_pipeline()

    from sklearn.compose import ColumnTransformer
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder, PolynomialFeatures, StandardScaler

    scaling = bool(s.get("scaling", False))
    calibration = s.get("calibration")

    # One-hot the categoricals; dense output so both LR and HistGB accept it.
    cat_tf = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    num_tf = StandardScaler() if scaling else "passthrough"
    transformers = [
        ("cat", cat_tf, CATEGORICAL),
        ("num", num_tf, NUMERIC),
    ]

    # Realize each requested (numeric) interaction pair as a cross term (§3.1 lever).
    for i, pair in enumerate(s.get("feature_interactions") or []):
        cols = [pair[0], pair[1]]
        transformers.append(
            (f"inter{i}", PolynomialFeatures(degree=2, interaction_only=True,
                                             include_bias=False), cols)
        )

    pre = ColumnTransformer(transformers)

    clf = _build_classifier(s.get("model_family"), s.get("hyperparams"))
    if calibration in ("sigmoid", "isotonic"):
        from sklearn.calibration import CalibratedClassifierCV
        clf = CalibratedClassifierCV(clf, method=calibration, cv=3)
    elif calibration not in (None, False):
        raise ValueError(f"unsupported calibration {calibration!r}; expected null|sigmoid|isotonic")

    return Pipeline([("pre", pre), ("clf", clf)])


def _read_frame(csv_paths):
    import pandas as pd
    if not csv_paths:
        raise ValueError("train_candidate: csv_paths is empty (assemble_window returned nothing)")
    return pd.concat([pd.read_csv(p) for p in csv_paths], ignore_index=True)


def train_candidate(spec=None, csv_paths: list[str] | None = None):
    """FROZEN (§2). Train ONE candidate; return a FITTED sklearn Pipeline (<1 min).

    spec is None / default => the current LR pipeline via train.build_pipeline(). spec fields
    (model_family/hyperparams/feature_interactions/calibration/scaling) let #4 vary the
    architecture within the FIXED feature schema (NUMERIC + CATEGORICAL). See schema (#4).
    """
    df = _read_frame(csv_paths)
    X = df[NUMERIC + CATEGORICAL]
    y = df[TARGET]
    model = _build_pipeline_from_spec(spec)
    model.fit(X, y)
    return model


# ----------------------------------------------------------------------------------
# 3. package_and_register — thin wrapper over the SHARED registry core -> Staging (§2)
# ----------------------------------------------------------------------------------

def package_and_register(model, holdout, *, tracking_uri: str,
                         registered_model_name: str = "hotel-conversion",
                         run_name: str | None = None,
                         extra_tags: dict | None = None) -> dict:
    """FROZEN (§2). ONNX-convert + parity-check + register a NEW version, aliased @challenger.

    Thin wrapper over registry_utils.register_onnx_version(alias='challenger'). holdout =
    (X_holdout, y_holdout) drives parity + baseline_loss. Returns register_onnx_version's dict.
    """
    X_holdout, y_holdout = holdout
    return registry_utils.register_onnx_version(
        model,
        X_holdout,
        y_holdout,
        tracking_uri=tracking_uri,
        registered_model_name=registered_model_name,
        alias="challenger",
        run_name=run_name,
        extra_tags=extra_tags,
    )


# ----------------------------------------------------------------------------------
# 4. eval_gate — score BOTH on the D-1 slice; pass iff cand <= champ*(1-margin) (§2)
# ----------------------------------------------------------------------------------

def _score_proba(model, X) -> "np.ndarray":
    """P(converted=1) for either a fitted sklearn Pipeline or serialized ONNX bytes.

    This lets the gate compare a fresh sklearn candidate against a champion loaded either as
    the seed sklearn pipeline (offline fallback) or as registry ONNX bytes — same metric.
    """
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    if isinstance(model, (bytes, bytearray)):
        return registry_utils.onnx_proba(bytes(model), X)
    raise TypeError(f"cannot score model of type {type(model)!r}; expected sklearn pipeline or ONNX bytes")


def eval_gate(candidate, champion, eval_day: int, margin: float = DEFAULT_MARGIN,
              data_dir: str = DEFAULT_DATA_DIR) -> dict:
    """FROZEN (§2). Score BOTH models on the D-1 slice (day = eval_day-1) with compute_loss.

    PASS iff cand_loss <= champ_loss * (1 - margin). Same-slice comparison controls for
    day difficulty. Returns {passed, cand_loss, champ_loss, margin, eval_day, slice_day}.
    """
    import pandas as pd

    slice_day = eval_day - 1
    # HARD INVARIANT: the gate is scored on D-1 — the fresh, labeled, never-trained slice.
    assert slice_day == eval_day - 1, "eval slice must be exactly D-1 (§0/§2)"

    path = day_csv_path(slice_day, data_dir)
    if not os.path.isfile(path):
        raise FileNotFoundError(f"D-1 eval slice missing: {path} (day {slice_day})")
    df = pd.read_csv(path)
    if "day" in df.columns:
        present = sorted(int(d) for d in df["day"].unique())
        assert present == [slice_day], (
            f"eval slice file {path} holds days {present}, expected only D-1={slice_day} (§2)"
        )

    X = df[NUMERIC + CATEGORICAL]
    y = df[TARGET]
    cand_loss = float(compute_loss(y, _score_proba(candidate, X)))
    champ_loss = float(compute_loss(y, _score_proba(champion, X)))
    passed = bool(cand_loss <= champ_loss * (1.0 - margin))

    return {
        "passed": passed,
        "cand_loss": cand_loss,
        "champ_loss": champ_loss,
        "margin": margin,
        "eval_day": eval_day,
        "slice_day": slice_day,
    }


# ----------------------------------------------------------------------------------
# 5. promote — auto-promote on gate pass via the serving stack's model-sync (§2)
# ----------------------------------------------------------------------------------

def _import_model_sync():
    """Import the serving model-sync module (serving/model_sync/sync.py) lazily."""
    ms_dir = os.path.join(_REPO_ROOT, "serving", "model_sync")
    if ms_dir not in sys.path:
        sys.path.insert(0, ms_dir)
    import sync  # noqa: PLC0415 - serving/model_sync/sync.py
    return sync


def promote() -> dict:
    """FROZEN (§2). Auto-promote on gate pass via the serving stack's model-sync (fail-closed
    Staging->Production reconcile). NO new promotion mechanism.

    Offline (no Triton / no MLflow server) this is guarded: model-sync performs the MLflow
    Staging->Production stage transition first, then reconciles Triton; if the reconcile can't
    reach a server we surface a degraded result rather than crashing the orchestrator.
    """
    sync = _import_model_sync()
    try:
        return sync.promote()
    except Exception as exc:  # noqa: BLE001 - offline / no serving stack: degrade, don't crash
        return {
            "status": "promote_incomplete",
            "champion_version": None,
            "error": repr(exc),
            "note": "model-sync promote unavailable offline (no MLflow/Triton server reachable)",
        }


# ----------------------------------------------------------------------------------
# champion loading + candidate archival (support for the orchestrator)
# ----------------------------------------------------------------------------------

def load_champion(tracking_uri: str = DEFAULT_TRACKING_URI,
                  registered_model_name: str = "hotel-conversion"):
    """Load the current champion for scoring: the @champion ONNX bytes if reachable,
    else the bundled model_v0.pkl sklearn pipeline (offline fallback, §1.3)."""
    try:
        sync = _import_model_sync()
        os.environ.setdefault("MLFLOW_TRACKING_URI", tracking_uri)
        resolved = sync.resolve("champion")
        if resolved and resolved.get("onnx_path"):
            with open(resolved["onnx_path"], "rb") as fh:
                return fh.read()
    except Exception:  # noqa: BLE001 - registry/serving down -> offline fallback
        pass
    with open(_MODEL_V0_PATH, "rb") as fh:
        return pickle.load(fh)


def _archive_candidate(version, tracking_uri: str,
                       registered_model_name: str = "hotel-conversion") -> bool:
    """"Archive" a gate-failed candidate = drop the @challenger alias if it points at this
    version (so it's no longer served/considered). The version itself is retained. Guarded."""
    try:
        from mlflow.tracking import MlflowClient
        client = MlflowClient(tracking_uri=tracking_uri)
        try:
            chal = client.get_model_version_by_alias(registered_model_name, "challenger")
        except Exception:  # noqa: BLE001 - alias not set
            chal = None
        if chal is not None and int(chal.version) == int(version):
            client.delete_registered_model_alias(registered_model_name, "challenger")
        return True
    except Exception:  # noqa: BLE001 - offline / no server
        return False


def _escalate(eval_day: int, *, tracking_uri: str, W: int, margin: float):
    """Hand a gate-failed retrain off to the agentic search (#4), guarded if not yet built."""
    try:
        from agentic.agent import run_agentic_search  # type: ignore  # noqa: PLC0415
    except Exception as exc:  # noqa: BLE001 - #4 not installed / no API key
        return {"escalated": False, "reason": repr(exc)}
    try:
        result = run_agentic_search(eval_day, tracking_uri=tracking_uri, W=W, margin=margin)
        return {"escalated": True, "result": result}
    except Exception as exc:  # noqa: BLE001
        return {"escalated": False, "reason": repr(exc)}


# ----------------------------------------------------------------------------------
# retrain — the FROZEN entry point the drift edge-trigger and the DAG both call (§2)
# ----------------------------------------------------------------------------------

def retrain(eval_day: int, *, W: int = DEFAULT_WINDOW, margin: float = DEFAULT_MARGIN,
            tracking_uri: str = DEFAULT_TRACKING_URI,
            spec=None, data_dir: str = DEFAULT_DATA_DIR, escalate: bool = True) -> dict:
    """FROZEN entry point (§2). Called by the drift edge-trigger (inline in the sim) and by
    the Airflow retraining DAG.

    assemble_window -> train_candidate(spec or default) -> package_and_register (Staging) ->
    eval_gate on D-1 -> promote() on PASS (auto-promote). On FAIL: keep champion, mark the
    candidate Archived, and (if escalate) hand off to agentic.run_agentic_search (#4).
    Returns a summary dict (window range, losses, gate result, promoted version | escalation).
    """
    csv_paths = assemble_window(eval_day, W, data_dir)
    if not csv_paths:
        return {
            "eval_day": eval_day, "status": "skipped_no_window",
            "reason": f"no trainable days <= D-2 for D={eval_day} (W={W})",
        }
    window_days = [int(os.path.basename(p)[4:7]) for p in csv_paths]

    model = train_candidate(spec, csv_paths)

    # baseline_loss for the new version must be a TRUE holdout — the D-1 slice, which is never in
    # the training window (that ends at D-2). Using csv_paths[-1] (day D-2) would be in-sample and
    # give an optimistically-low baseline that then biases the drift monitor toward premature
    # re-detection. This matches the eval gate and the agentic path (tools.train_and_eval).
    import pandas as pd
    hold_df = pd.read_csv(day_csv_path(eval_day - 1, data_dir))
    holdout = (hold_df[NUMERIC + CATEGORICAL], hold_df[TARGET])
    reg = package_and_register(
        model, holdout, tracking_uri=tracking_uri,
        run_name=f"retrain_D{eval_day}",
        extra_tags={"retrain_eval_day": str(eval_day), "window": f"{window_days[0]}-{window_days[-1]}"},
    )

    champion = load_champion(tracking_uri)
    gate = eval_gate(model, champion, eval_day, margin, data_dir)

    summary = {
        "eval_day": eval_day,
        "window_days": [window_days[0], window_days[-1]],
        "candidate_version": reg["version"],
        "candidate_baseline_loss": reg["baseline_loss"],
        "onnx_parity_max_abs_diff": reg["onnx_parity_max_abs_diff"],
        "gate": gate,
    }

    if gate["passed"]:
        prom = promote()
        summary["status"] = "promoted"
        summary["promote"] = prom
        summary["champion_version"] = prom.get("champion_version")
    else:
        summary["status"] = "kept_champion"
        summary["candidate_archived"] = _archive_candidate(reg["version"], tracking_uri)
        summary["escalation"] = (
            _escalate(eval_day, tracking_uri=tracking_uri, W=W, margin=margin)
            if escalate else {"escalated": False, "reason": "escalation disabled"}
        )
    return summary
