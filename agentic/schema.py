"""
schema.py — Deliverable #4 candidate-spec schema + validator.

The action-space guardrail: the LLM emits a structured candidate spec; validate_spec REJECTS
anything outside the DS lever set / fixed feature schema BEFORE any training runs. This is the
guardrail that fences the LLM's non-determinism behind a deterministic decision boundary — the
worst a bad proposal can do is get rejected (no training runs) and the agent is asked to revise.
Contract: DOWNSTREAM_CONTRACTS.md §3.1. Design: AGENTIC_PLAN.md.
"""
from __future__ import annotations

import os
import sys
from dataclasses import dataclass, field

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from train import NUMERIC, CATEGORICAL  # noqa: E402  (fixed feature schema — the allowed levers)

# The DS-sanctioned lever set (train.py docstring / DOWNSTREAM_CONTRACTS.md §3.1). Anything
# outside these enums / key sets is rejected.
MODEL_FAMILIES = ("logistic_regression", "hist_gradient_boosting")
CALIBRATION_OPTIONS = (None, "sigmoid", "isotonic")
ALLOWED_FEATURES = tuple(NUMERIC) + tuple(CATEGORICAL)

# Per-family allowed hyperparameter keys (DOWNSTREAM_CONTRACTS.md §3.1). Keys outside the
# family's set => rejected (the LLM cannot smuggle in arbitrary sklearn kwargs).
LR_HYPERPARAMS = ("C", "penalty", "l1_ratio", "class_weight")
HGB_HYPERPARAMS = (
    "learning_rate", "max_leaf_nodes", "max_depth",
    "l2_regularization", "max_iter", "min_samples_leaf",
)
HYPERPARAMS_BY_FAMILY = {
    "logistic_regression": LR_HYPERPARAMS,
    "hist_gradient_boosting": HGB_HYPERPARAMS,
}
# LR penalty is itself an enum inside the lever set.
LR_PENALTIES = ("l2", "l1", "elasticnet")

# JSON schema (frozen shape, DOWNSTREAM_CONTRACTS.md §3.1) — doubles as the input_schema for the
# Claude tool-use definition of train_and_eval, so the LLM emits a *structured* candidate spec.
CANDIDATE_SPEC_JSON_SCHEMA = {
    "type": "object",
    "required": ["model_family", "rationale"],
    "additionalProperties": False,
    "properties": {
        "model_family": {
            "type": "string",
            "enum": list(MODEL_FAMILIES),
            "description": "Model class to fit within the fixed feature schema.",
        },
        "hyperparams": {
            "type": "object",
            "description": (
                "LR: C, penalty(l2|l1|elasticnet), l1_ratio, class_weight; "
                "HGB: learning_rate, max_leaf_nodes, max_depth, l2_regularization, "
                "max_iter, min_samples_leaf."
            ),
        },
        "feature_interactions": {
            "type": "array",
            "description": ("Pairs of existing NUMERIC features to cross, e.g. "
                            "[\"star_rating\",\"price_ratio\"]. Categorical features are not "
                            "supported here (mixed interactions aren't ONNX-convertible)."),
            "items": {
                "type": "array",
                "items": {"type": "string", "enum": list(NUMERIC)},
                "minItems": 2,
                "maxItems": 2,
            },
        },
        "calibration": {
            "enum": [None, "sigmoid", "isotonic"],
            "description": "CalibratedClassifierCV method, or null for none.",
        },
        "scaling": {
            "type": "boolean",
            "description": "StandardScaler on numeric features before the classifier.",
        },
        "rationale": {
            "type": "string",
            "description": "Why this spec, given the drift diagnosis + experiment history.",
        },
    },
}


@dataclass
class CandidateSpec:
    """Validated candidate spec (DOWNSTREAM_CONTRACTS.md §3.1). Only ever produced by
    validate_spec, so any CandidateSpec instance is by construction inside the lever set."""
    model_family: str
    rationale: str
    hyperparams: dict = field(default_factory=dict)
    feature_interactions: list = field(default_factory=list)
    calibration: str | None = None
    scaling: bool = False

    def to_dict(self) -> dict:
        return {
            "model_family": self.model_family,
            "hyperparams": dict(self.hyperparams),
            "feature_interactions": [list(p) for p in self.feature_interactions],
            "calibration": self.calibration,
            "scaling": self.scaling,
            "rationale": self.rationale,
        }


class SpecValidationError(ValueError):
    """Raised when a proposed spec is outside the fixed schema / DS lever set."""


def validate_spec(spec: dict) -> CandidateSpec:
    """FROZEN guardrail (§3.1). Return a CandidateSpec or raise SpecValidationError.

    Rejects (nothing runs; the agent is asked to revise):
      - non-dict input / missing-or-empty rationale
      - model_family not in MODEL_FAMILIES
      - calibration not in CALIBRATION_OPTIONS
      - scaling not a bool
      - any feature_interactions entry not a 2-tuple drawn from ALLOWED_FEATURES
      - hyperparams keys outside the family's allowed set (or LR penalty outside l2|l1|elasticnet)
    """
    if not isinstance(spec, dict):
        raise SpecValidationError(f"spec must be a dict, got {type(spec).__name__}")

    family = spec.get("model_family")
    if family not in MODEL_FAMILIES:
        raise SpecValidationError(
            f"model_family {family!r} not in allowed set {MODEL_FAMILIES}"
        )

    rationale = spec.get("rationale")
    if not isinstance(rationale, str) or not rationale.strip():
        raise SpecValidationError("rationale is required and must be a non-empty string")

    calibration = spec.get("calibration", None)
    if calibration not in CALIBRATION_OPTIONS:
        raise SpecValidationError(
            f"calibration {calibration!r} not in {CALIBRATION_OPTIONS}"
        )

    scaling = spec.get("scaling", False)
    if not isinstance(scaling, bool):
        raise SpecValidationError(f"scaling must be a bool, got {scaling!r}")

    interactions = spec.get("feature_interactions", []) or []
    if not isinstance(interactions, (list, tuple)):
        raise SpecValidationError("feature_interactions must be a list of pairs")
    norm_interactions = []
    for pair in interactions:
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            raise SpecValidationError(
                f"feature_interactions entry {pair!r} must be a pair (2 features)"
            )
        for feat in pair:
            if feat not in ALLOWED_FEATURES:
                raise SpecValidationError(
                    f"feature {feat!r} not in fixed schema {ALLOWED_FEATURES} "
                    "(the agent cannot invent features)"
                )
            # Interactions are REALIZED as numeric cross terms (retrain._build_pipeline_from_spec);
            # categorical-involving pairs aren't cleanly ONNX-convertible, so reject them here
            # rather than silently ignoring the lever.
            if feat not in NUMERIC:
                raise SpecValidationError(
                    f"feature_interactions supports NUMERIC features only; {feat!r} is categorical"
                )
        norm_interactions.append([pair[0], pair[1]])

    hyperparams = spec.get("hyperparams", {}) or {}
    if not isinstance(hyperparams, dict):
        raise SpecValidationError("hyperparams must be an object")
    allowed = HYPERPARAMS_BY_FAMILY[family]
    bad_keys = [k for k in hyperparams if k not in allowed]
    if bad_keys:
        raise SpecValidationError(
            f"hyperparams {bad_keys} not allowed for {family}; allowed: {allowed}"
        )
    if family == "logistic_regression" and "penalty" in hyperparams:
        penalty = hyperparams["penalty"]
        if penalty not in LR_PENALTIES:
            raise SpecValidationError(
                f"LR penalty {penalty!r} not in {LR_PENALTIES}"
            )

    return CandidateSpec(
        model_family=family,
        rationale=rationale,
        hyperparams=dict(hyperparams),
        feature_interactions=norm_interactions,
        calibration=calibration,
        scaling=scaling,
    )
