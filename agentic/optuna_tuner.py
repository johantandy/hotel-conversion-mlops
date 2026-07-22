"""
optuna_tuner.py — Deliverable #4 deterministic numeric tuning within an agent-selected family.

Once the LLM has SELECTED a model family + strategy (the reasoning half), this does the fine,
seeded numeric sweep within that family (the execution half of "LLM proposes strategy,
deterministic tools execute"). Reproducible and cheap: a TPE sampler seeded so the same family +
seed always yields the same trials. Objective = D-1 held-out log-loss (the #2/#3 gate metric).
Contract: DOWNSTREAM_CONTRACTS.md §3.3.

NOTE: optuna is a runtime dep of #4 (see requirements.txt) — imported lazily so this module
py_compiles / imports in a plain .venv without optuna installed.
"""
from __future__ import annotations

import os
import sys

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
for _p in (_REPO_ROOT, os.path.join(_REPO_ROOT, "orchestration"),
           os.path.dirname(os.path.abspath(__file__))):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import tools  # noqa: E402  (train_and_eval — same latency-enforcing tool the agent uses)
from schema import MODEL_FAMILIES  # noqa: E402


def _suggest_hyperparams(trial, model_family: str) -> dict:
    """Sample numeric hyperparams WITHIN the family's DS-sanctioned lever set."""
    if model_family == "logistic_regression":
        penalty = trial.suggest_categorical("penalty", ["l2", "l1", "elasticnet"])
        hp = {"C": trial.suggest_float("C", 1e-3, 1e2, log=True), "penalty": penalty}
        if penalty == "elasticnet":
            hp["l1_ratio"] = trial.suggest_float("l1_ratio", 0.0, 1.0)
        return hp
    # hist_gradient_boosting
    return {
        "learning_rate": trial.suggest_float("learning_rate", 1e-2, 5e-1, log=True),
        "max_leaf_nodes": trial.suggest_int("max_leaf_nodes", 15, 255),
        "max_depth": trial.suggest_int("max_depth", 2, 12),
        "l2_regularization": trial.suggest_float("l2_regularization", 1e-6, 1.0, log=True),
        "max_iter": trial.suggest_int("max_iter", 50, 300),
        "min_samples_leaf": trial.suggest_int("min_samples_leaf", 10, 100),
    }


def tune_family(model_family: str, eval_day: int, *, W: int = 14, n_trials: int = 25,
                seed: int = 42, base_spec: dict | None = None, margin: float = 0.01,
                tracking_uri: str | None = None) -> dict:
    """FROZEN (§3.3). Seeded Optuna sweep of the numeric hyperparams WITHIN `model_family`,
    objective = D-1 held-out log-loss (minimize). Every trial routes through
    tools.train_and_eval, so the fixed feature schema + window<=D-2 / eval=D-1 bounds are
    enforced identically to the agent's own calls. `base_spec` carries the non-numeric levers
    the LLM already chose (calibration, scaling, feature_interactions, rationale).

    Returns {best_spec, best_log_loss, best_passed, best_version, n_trials, model_family}.
    """
    if model_family not in MODEL_FAMILIES:
        raise ValueError(f"model_family {model_family!r} not in {MODEL_FAMILIES}")

    # Hard cap the sweep size regardless of caller (budget guardrail, §3.3).
    n_trials = max(1, min(int(n_trials), 50))

    import optuna  # lazy runtime dep
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    base = dict(base_spec or {})
    base.setdefault("rationale", f"optuna numeric tuning within {model_family}")
    te_kwargs = {} if tracking_uri is None else {"tracking_uri": tracking_uri}

    def objective(trial):
        spec = dict(base)
        spec["model_family"] = model_family
        spec["hyperparams"] = _suggest_hyperparams(trial, model_family)
        res = tools.train_and_eval(spec, eval_day, W=W, margin=margin, **te_kwargs)
        if res.get("rejected"):
            raise optuna.TrialPruned()
        trial.set_user_attr("spec", res["spec"])
        trial.set_user_attr("passed", res["passed"])
        trial.set_user_attr("version", res.get("version"))
        return float(res["log_loss"])

    study = optuna.create_study(
        direction="minimize", sampler=optuna.samplers.TPESampler(seed=seed)
    )
    study.optimize(objective, n_trials=n_trials)

    best = study.best_trial
    return {
        "model_family": model_family,
        "n_trials": n_trials,
        "best_spec": best.user_attrs.get("spec"),
        "best_log_loss": float(best.value),
        "best_passed": bool(best.user_attrs.get("passed", False)),
        "best_version": best.user_attrs.get("version"),
    }
