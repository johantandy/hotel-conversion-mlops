"""
tools.py — Deliverable #4 agent tools.

The tools the LLM may call. They WRAP #3 retrain.py and physically enforce the data-latency
bounds (train window <= D-2, eval on D-1) by delegating to #3 — the agent cannot reach around
them to touch future data or prod traffic. `promote` is deliberately NOT a tool: promotion is
only ever invoked by the deterministic gate on the best gate-passing candidate.
Contract: DOWNSTREAM_CONTRACTS.md §3.2. Design: AGENTIC_PLAN.md.

Reuse (do NOT reinvent): retrain.train_candidate / package_and_register / eval_gate /
assemble_window / day_csv_path; helper_functions.compute_loss; the #2 PSI/input-drift idea.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
for _p in (_REPO_ROOT, os.path.join(_REPO_ROOT, "serving"),
           os.path.join(_REPO_ROOT, "orchestration"), os.path.dirname(os.path.abspath(__file__))):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import retrain  # noqa: E402  (#3 execution/decision layer — the agent drives this)
from train import NUMERIC, CATEGORICAL, TARGET  # noqa: E402
from helper_functions import compute_loss  # noqa: E402
from schema import validate_spec  # noqa: E402

DEFAULT_TRACKING_URI = os.environ.get("MLFLOW_TRACKING_URI", "http://localhost:5000")
_BASELINE_CSV = os.path.join(_REPO_ROOT, "candidate_data", "historical_training.csv")
_MODEL_V0 = os.path.join(_REPO_ROOT, "model_v0.pkl")
_PSI_BINS = 10
_PSI_EPS = 1e-6

# ---------------------------------------------------------------------------
# Session-scoped experiment history (the audit trail the agent reasons over).
# get_history() reads this; train_and_eval() appends to it. reset_history() is called by
# agent.run_agentic_search at the start of each escalation so sessions don't bleed together.
# ---------------------------------------------------------------------------
_HISTORY: list[dict] = []


def reset_history() -> None:
    _HISTORY.clear()


def get_history() -> list[dict]:
    """FROZEN (§3.2). Prior specs + results this session (the audit trail the agent reasons over
    across iterations). Returns a shallow copy so callers can't mutate the log."""
    return [dict(row) for row in _HISTORY]


# ---------------------------------------------------------------------------
# profile_window — read-only drift diagnosis over days <= D-2
# ---------------------------------------------------------------------------
def _psi(expected: np.ndarray, actual: np.ndarray, bins) -> float:
    """Population Stability Index between a baseline (expected) and window (actual) sample,
    using shared bin edges. Reuses the #2 input-drift idea. Higher => more shift."""
    e_counts, _ = np.histogram(expected, bins=bins)
    a_counts, _ = np.histogram(actual, bins=bins)
    e_frac = e_counts / max(e_counts.sum(), 1)
    a_frac = a_counts / max(a_counts.sum(), 1)
    e_frac = np.clip(e_frac, _PSI_EPS, None)
    a_frac = np.clip(a_frac, _PSI_EPS, None)
    return float(np.sum((a_frac - e_frac) * np.log(a_frac / e_frac)))


def _psi_categorical(expected: pd.Series, actual: pd.Series) -> float:
    cats = sorted(set(expected.dropna().unique()) | set(actual.dropna().unique()))
    e = expected.value_counts(normalize=True)
    a = actual.value_counts(normalize=True)
    e_frac = np.array([max(e.get(c, 0.0), _PSI_EPS) for c in cats])
    a_frac = np.array([max(a.get(c, 0.0), _PSI_EPS) for c in cats])
    return float(np.sum((a_frac - e_frac) * np.log(a_frac / e_frac)))


def profile_window(eval_day: int, W: int = 14,
                   data_dir: str = retrain.DEFAULT_DATA_DIR) -> dict:
    """FROZEN (§3.2). Read-only diagnosis: feature distributions, class balance, and which
    features drifted vs the training baseline (PSI). Uses ONLY days <= D-2 (via
    retrain.assemble_window) — physically cannot see D-1/D.

    Returns {eval_day, window_days, n_rows, class_balance, features{...}, drifted[...]}.
    """
    csv_paths = retrain.assemble_window(eval_day, W, data_dir=data_dir)
    window = pd.concat([pd.read_csv(p) for p in csv_paths], ignore_index=True)
    baseline = pd.read_csv(_BASELINE_CSV)

    features: dict[str, dict] = {}
    drifted: list[str] = []
    for col in NUMERIC:
        w = window[col].astype(float)
        b = baseline[col].astype(float)
        # Shared quantile-based bin edges from the baseline (stable reference).
        edges = np.unique(np.quantile(b, np.linspace(0, 1, _PSI_BINS + 1)))
        if edges.size < 2:
            edges = np.array([b.min(), b.max() + 1e-9])
        edges = edges.copy()
        edges[0], edges[-1] = -np.inf, np.inf
        psi = _psi(b.to_numpy(), w.to_numpy(), edges)
        features[col] = {
            "type": "numeric",
            "window_mean": float(w.mean()), "window_std": float(w.std()),
            "baseline_mean": float(b.mean()), "baseline_std": float(b.std()),
            "psi": round(psi, 4),
        }
        if psi >= 0.2:  # standard "significant shift" threshold
            drifted.append(col)
    for col in CATEGORICAL:
        psi = _psi_categorical(baseline[col], window[col])
        features[col] = {
            "type": "categorical",
            "window_dist": window[col].value_counts(normalize=True).round(4).to_dict(),
            "baseline_dist": baseline[col].value_counts(normalize=True).round(4).to_dict(),
            "psi": round(psi, 4),
        }
        if psi >= 0.2:
            drifted.append(col)

    return {
        "eval_day": eval_day,
        "window_days": [int(window["day"].min()), int(window["day"].max())],
        "n_rows": int(len(window)),
        "class_balance": window[TARGET].value_counts(normalize=True).round(4).to_dict(),
        "features": features,
        "drifted": drifted,
    }


# ---------------------------------------------------------------------------
# champion loading + per-slice metrics
# ---------------------------------------------------------------------------
def _load_day_xy(day: int, data_dir: str = retrain.DEFAULT_DATA_DIR):
    df = pd.read_csv(retrain.day_csv_path(day, data_dir=data_dir))
    return df[NUMERIC + CATEGORICAL], df[TARGET]


def _load_champion(tracking_uri: str):
    """Load the current champion for same-slice scoring, via the SAME resolver #3 uses
    (retrain.load_champion): the Production version's ONNX bytes when the registry is reachable,
    else the model_v0.pkl sklearn pipeline (DOWNSTREAM_CONTRACTS.md §1.3 offline fallback).

    Do NOT use mlflow.sklearn.load_model here: registry versions are logged with the ONNX flavor
    only (registry_utils.register_onnx_version -> mlflow.onnx.log_model), so a sklearn load always
    fails and would silently fall back to the STALE seed model instead of the promoted champion.
    retrain.eval_gate scores either an ONNX-bytes or sklearn champion, so bytes are fine here."""
    return retrain.load_champion(tracking_uri)


def _proba(model, X) -> np.ndarray:
    return np.asarray(model.predict_proba(X))[:, 1]


def _ece(y_true: np.ndarray, p: np.ndarray, n_bins: int = 10) -> float:
    """Expected Calibration Error — the diagnostic that separates a calibration break (loss up,
    ECE up) from a ranking collapse (AUC down)."""
    y_true = np.asarray(y_true, dtype=float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece, n = 0.0, len(p)
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (p > lo) & (p <= hi) if lo > 0 else (p >= lo) & (p <= hi)
        if not mask.any():
            continue
        ece += mask.mean() * abs(y_true[mask].mean() - p[mask].mean())
    return float(ece)


# ---------------------------------------------------------------------------
# train_and_eval — the ONLY way the agent gets a candidate trained
# ---------------------------------------------------------------------------
def train_and_eval(spec: dict, eval_day: int, W: int = 14, margin: float = 0.01,
                   *, tracking_uri: str = DEFAULT_TRACKING_URI,
                   data_dir: str = retrain.DEFAULT_DATA_DIR) -> dict:
    """FROZEN (§3.2). validate_spec -> retrain.train_candidate (window <= D-2) ->
    package_and_register (Staging) -> retrain.eval_gate on D-1. Deterministic + seeded.

    The latency bounds are enforced *here*, by delegating to #3 (assemble_window caps the
    window at D-2; eval_gate scores on the D-1 slice) — not by trusting the model. An invalid
    spec is rejected by validate_spec BEFORE any training runs.

    Returns {log_loss, auc, brier, ece, passed, version, cand_loss, champ_loss, spec, ...}.
    Appends the result to the session history (get_history).
    """
    from sklearn.metrics import roc_auc_score, brier_score_loss

    # 1. Guardrail: reject anything outside the fixed schema / lever set. Records a rejected
    #    entry in history so the agent (and the audit trail) sees the failed proposal.
    try:
        cand = validate_spec(spec)
    except ValueError as exc:
        rejected = {"iteration": len(_HISTORY) + 1, "spec": spec, "rejected": True,
                    "error": str(exc), "passed": False}
        _HISTORY.append(rejected)
        return rejected

    spec_dict = cand.to_dict()

    # 2. Window <= D-2 (enforced by #3); train the candidate.
    csv_paths = retrain.assemble_window(eval_day, W, data_dir=data_dir)
    cand_model = retrain.train_candidate(spec_dict, csv_paths)

    # 3. D-1 held-out slice — used for parity/registration AND for the gate + metrics.
    slice_day = eval_day - 1
    X_hold, y_hold = _load_day_xy(slice_day, data_dir=data_dir)

    # 4. Package + register to Staging (so the winner can flow through #3's deterministic
    #    promote path). Thin wrapper over registry_utils; captures the new version.
    reg = retrain.package_and_register(
        cand_model, (X_hold, y_hold), tracking_uri=tracking_uri,
        run_name=f"agentic-cand-d{eval_day}-i{len(_HISTORY) + 1}",
        extra_tags={"source": "agentic-4", "model_family": cand.model_family},
    )
    version = reg.get("version")

    # 5. Same-slice gate vs the current champion (deterministic disposition).
    champ_model = _load_champion(tracking_uri)
    gate = retrain.eval_gate(cand_model, champ_model, eval_day, margin=margin, data_dir=data_dir)

    # 6. Reporting metrics on the D-1 slice: log-loss (the objective), AUC (ranking),
    #    Brier + ECE (calibration) — this is exactly the (loss up / AUC flat) diagnosis signal.
    p = _proba(cand_model, X_hold)
    y = y_hold.to_numpy()
    result = {
        "iteration": len(_HISTORY) + 1,
        "spec": spec_dict,
        "rationale": cand.rationale,
        "version": version,
        "eval_day": eval_day,
        "slice_day": gate.get("slice_day", slice_day),
        "log_loss": float(gate.get("cand_loss", compute_loss(y, p))),
        "cand_loss": float(gate.get("cand_loss")),
        "champ_loss": float(gate.get("champ_loss")),
        "auc": float(roc_auc_score(y, p)) if len(np.unique(y)) > 1 else None,
        "brier": float(brier_score_loss(y, p)),
        "ece": _ece(y, p),
        "margin": gate.get("margin", margin),
        "passed": bool(gate.get("passed", False)),
        "baseline_loss": reg.get("baseline_loss"),
        "onnx_parity_max_abs_diff": reg.get("onnx_parity_max_abs_diff"),
        "rejected": False,
    }
    _HISTORY.append(result)
    return result


# NOTE: there is intentionally NO promote() tool here (DOWNSTREAM_CONTRACTS.md §3.2).
# Promotion is invoked only by the deterministic gate on the best candidate, via
# orchestration.retrain.promote() — the agent cannot call it.
