"""
CANDIDATE-FACING SKELETON.

Trains the initial production model on candidate_data/historical_training.csv
and saves it to model_v0.pkl. This is the "given model" starting point —
candidates build the serving + monitoring + drift-detection pipeline around
this, and a retraining loop that produces model_v1, v2, etc.

`train()` takes a *list* of CSV paths, not a single one -- it's meant to be
reused for retraining on a window of candidate_data/production_stream/day_*.csv
files, not just the one-time historical bulk file.

Also see helper_functions.py (`compute_loss`, `check_drift`) in this same
folder — DS-authored building blocks for the monitoring loop you're being
asked to build. Wire them together rather than reimplementing the same
metric/threshold logic from scratch.

--------------------------------------------------------------------------
DS notes (handoff from the data scientist who built this baseline)
--------------------------------------------------------------------------

CURRENT MODEL & LOSS FUNCTION
  Logistic regression (scikit-learn `LogisticRegression`, default settings:
  `penalty="l2"`, `C=1.0`, `solver="lbfgs"`). It's trained by minimizing
  **log loss** (binary cross-entropy) plus an L2 penalty on the
  coefficients — that's the actual objective being optimized, not AUC.
  AUC is only computed afterward, as a reporting metric.

GOAL
  Two distinct things to optimize for, and they can diverge:
    1. Holdout AUC/log-loss on `historical_training.csv` — a quick sanity
       check that training worked. This is what `train()` prints today.
    2. Sustained log-loss/AUC on live production data over time — the
       actual goal of this exercise. A model that looks fine on a
       historical holdout but quietly degrades in production is exactly
       the failure mode this task is testing for. Optimizing (1) alone is
       not sufficient and can be misleading — a metric that only measures
       ranking (AUC) can stay flat or even improve under a drift that
       breaks absolute calibration, so don't assume a stable holdout AUC
       means production is fine. `compute_loss` (helper_functions.py) is
       the metric to use for (2); `check_drift` is what turns a growing
       history of those values into a drift flag.

RULES (respect these if you retrain / build a self-improvement loop)
  - Feature schema is fixed: `NUMERIC` + `CATEGORICAL` above must match
    the columns actually present in candidate_data/*.csv. Don't invent
    inputs that won't exist in the live production stream.
  - Data latency is real, and it's not symmetric: on simulated day D, you
    may TEST/evaluate using production data through day D-1, but if you
    retrain, only use data through day D-2 -- an extra day of latency
    before data is trusted enough to update the production model, vs.
    just monitoring with it. Never use day D-1 or D itself for training.
  - Retraining uses a FIXED-size moving window of days ending at D-2, not
    an ever-expanding one -- pick the window size yourself, but it should
    slide forward as D advances rather than accumulate all history.
  - Stay fast: training should complete in well under a minute, so a
    retrain-on-drift-detected loop is cheap enough to run daily inside the
    simulation.
  - Don't silently promote a retrained model — evaluate any candidate
    replacement against a held-out slice before it takes over from the
    previous version.

WHAT YOU CAN TRY (legitimate levers, if you want to beat this baseline
or give a self-improvement loop something concrete to search over)
  - Regularization: tune `C` and/or try `penalty="l1"` or `"elasticnet"`
    (this baseline uses untuned defaults).
  - A different model class (e.g. `HistGradientBoostingClassifier`) — may
    fit the true relationship better, at some cost to interpretability.
  - Feature interactions (e.g. `star_rating x price_ratio`, or
    `lead_time_days x device`) — the true labeling function isn't
    necessarily additive in every feature.
  - Calibration (`CalibratedClassifierCV`, Platt scaling, isotonic) —
    check whether predicted probabilities are well-calibrated, not just
    well-ranked; AUC alone won't tell you this.
  - Feature scaling before the classifier (not currently done) — may
    make regularization strength behave more predictably.

  None of this is required to pass the task — the model is deliberately
  simple because the point of this exercise is the pipeline around it,
  not modeling sophistication. But if your retraining orchestration is
  agentic, this is the goal/constraints/search-space it should be working
  against.
--------------------------------------------------------------------------
"""
import pickle

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer

NUMERIC = ["price_ratio", "lead_time_days", "star_rating", "promo_flag", "day_of_week"]
CATEGORICAL = ["device", "market"]
TARGET = "converted"


def build_pipeline():
    pre = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
    ], remainder="passthrough")
    return Pipeline([
        ("pre", pre),
        ("clf", LogisticRegression(max_iter=1000)),
    ])


def train(data_paths=("candidate_data/historical_training.csv",), out_path="model_v0.pkl"):
    df = pd.concat([pd.read_csv(p) for p in data_paths], ignore_index=True)
    X = df[NUMERIC + CATEGORICAL]
    y = df[TARGET]
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model = build_pipeline()
    model.fit(X_train, y_train)

    val_auc = roc_auc_score(y_val, model.predict_proba(X_val)[:, 1])
    print(f"holdout AUC on historical data: {val_auc:.3f}")

    with open(out_path, "wb") as f:
        pickle.dump(model, f)
    print(f"saved {out_path}")
    return model, val_auc


if __name__ == "__main__":
    train()
