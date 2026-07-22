"""
drift_monitor.py — Deliverable #2 core.

Per-day drift detection against the champion's ACTUAL production log-loss, using the
DS-authored compute_loss + check_drift AS-IS. Contract: DOWNSTREAM_CONTRACTS.md §1.
Design: DRIFT_PLAN.md.

Latency (§1.7): on simulated day D the monitor scores the day-(D-1) labeled batch, so the
driver calls evaluate_day(eval_day = D-1).

Reuse (do NOT reinvent): compute_loss + check_drift (helper_functions); NUMERIC/CATEGORICAL/
TARGET (train.py); champion + its baseline_loss from the MLflow registry (offline fallback:
model_v0 holdout log-loss). registry_utils for ONNX scoring of a registered champion.

Standalone: with a LOCAL mlruns file store (the default in run_simulation.py) there is no
MLflow *server* and no registered model, so champion resolution falls back to model_v0.pkl
while daily metrics are still logged/read back from the local file store. When a real MLflow
server is reachable and a Production `hotel-conversion` version exists, that version is
resolved and scored via its ONNX artifact.
"""
from __future__ import annotations

import csv
import inspect
import json
import os
import sys
from datetime import datetime, timezone
from functools import lru_cache

# Put repo root + serving/ (+ orchestration for the shared day_csv_path helper) on sys.path
# so shared modules resolve regardless of cwd.
_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
for _p in (_REPO_ROOT, os.path.join(_REPO_ROOT, "serving"),
           os.path.join(_REPO_ROOT, "orchestration")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from helper_functions import compute_loss, check_drift  # noqa: E402
from train import NUMERIC, CATEGORICAL, TARGET  # noqa: E402

EXPERIMENT = "production-monitoring"
# Single-source the drift thresholds from the DS-authored check_drift defaults — do NOT keep a
# second hardcoded copy. check_drift is called WITHOUT overriding them (used AS-IS, §1.4); these
# mirrors exist only for the rolling-avg reporting + plot band, and stay in lockstep with the DS
# helper if its defaults ever change.
_CD_PARAMS = inspect.signature(check_drift).parameters
DRIFT_WINDOW = _CD_PARAMS["window"].default
DRIFT_THRESHOLD_RATIO = _CD_PARAMS["threshold_ratio"].default
DRIFT_MIN_CONSECUTIVE = _CD_PARAMS["min_consecutive"].default

# Edge-trigger cooldown (§1.6): don't re-emit for the same champion within this many eval-days.
DRIFT_COOLDOWN_DAYS = 7

# drift_event JSONL frozen key order (DOWNSTREAM_CONTRACTS.md §1.5).
DRIFT_EVENT_KEYS = ("ts", "eval_day", "rolling7_avg", "baseline_loss", "ratio",
                    "champion_version", "event")

# Local CSV export (source of truth is MLflow metrics; this is a convenience export, §1 Files).
DRIFT_HISTORY_CSV = os.path.join(_REPO_ROOT, "monitoring", "drift_history.csv")
# Column order for drift_history.csv == evaluate_day return-dict order.
HISTORY_FIELDS = ("eval_day", "champion_version", "baseline_loss", "daily_loss",
                  "rolling7_avg", "ratio", "drift_flag", "edge_triggered")

# Offline champion artifact.
_MODEL_V0_PATH = os.path.join(_REPO_ROOT, "model_v0.pkl")
_HISTORICAL_CSV = os.path.join(_REPO_ROOT, "candidate_data", "historical_training.csv")


# ----------------------------------------------------------------------------------
# Path helpers
# ----------------------------------------------------------------------------------

def _abspath(path: str) -> str:
    """Resolve a possibly-relative path against the repo root (cwd-independent)."""
    return path if os.path.isabs(path) else os.path.join(_REPO_ROOT, path)


try:  # Reuse the shared day-CSV helper from #3 when importable (§0); else define locally.
    from retrain import day_csv_path as _day_csv_path  # type: ignore  # noqa: E402
except Exception:  # pragma: no cover - standalone fallback
    def _day_csv_path(day: int, data_dir: str = "candidate_data/production_stream") -> str:
        base = _abspath(data_dir)
        return os.path.join(base, f"day_{day:03d}.csv")


# ----------------------------------------------------------------------------------
# Champion resolution (§1.3) — MLflow Production version, else model_v0 offline fallback
# ----------------------------------------------------------------------------------

class _Champion:
    """The current champion: a version label, its baseline_loss, and a proba scorer."""

    def __init__(self, version, baseline_loss, proba_fn, source):
        self.version = str(version)
        self.baseline_loss = float(baseline_loss)
        self.proba_fn = proba_fn          # (DataFrame) -> np.ndarray P(converted=1)
        self.source = source              # "mlflow" | "offline"


@lru_cache(maxsize=1)
def _load_model_v0():
    import pickle
    with open(_MODEL_V0_PATH, "rb") as f:
        return pickle.load(f)


@lru_cache(maxsize=1)
def _model_v0_baseline_loss() -> float:
    """model_v0 holdout log-loss on the train.py split (§1.3 offline fallback, ~0.63)."""
    import pandas as pd
    from sklearn.model_selection import train_test_split

    model = _load_model_v0()
    df = pd.read_csv(_HISTORICAL_CSV)
    X = df[NUMERIC + CATEGORICAL]
    y = df[TARGET]
    _, X_val, _, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    return float(compute_loss(y_val, model.predict_proba(X_val)[:, 1]))


def _offline_champion() -> _Champion:
    model = _load_model_v0()

    def proba_fn(X):
        return model.predict_proba(X[NUMERIC + CATEGORICAL])[:, 1]

    # champion_version "0" == model_v0 (the seed champion), per §1.3 fallback.
    return _Champion("0", _model_v0_baseline_loss(), proba_fn, "offline")


def _mlflow_champion(tracking_uri: str, registered_model_name: str):
    """Resolve the version aliased @champion from a reachable MLflow registry, or return None.

    Reads baseline_loss from the version's metadata (§1.3) and builds an ONNX scorer from the
    version's `onnx/model.onnx` artifact (the real serving artifact, via registry_utils)."""
    import mlflow
    from mlflow.tracking import MlflowClient
    import registry_utils

    mlflow.set_tracking_uri(tracking_uri)
    client = MlflowClient(tracking_uri=tracking_uri)
    try:
        mv = client.get_model_version_by_alias(registered_model_name, "champion")
    except Exception:  # noqa: BLE001 - @champion alias unset / model missing
        return None

    # baseline_loss from per-version tag first (§3.1), then the run metric.
    baseline_loss = None
    tag_val = (mv.tags or {}).get(registry_utils.BASELINE_LOSS_KEY)
    if tag_val is not None:
        baseline_loss = float(tag_val)
    if baseline_loss is None:
        hist = client.get_metric_history(mv.run_id, registry_utils.BASELINE_LOSS_KEY)
        if hist:
            baseline_loss = float(hist[-1].value)
    if baseline_loss is None:
        raise RuntimeError(f"champion version {mv.version} has no baseline_loss metadata")

    local_onnx = client.download_artifacts(mv.run_id, registry_utils.ONNX_ARTIFACT_PATH)
    with open(local_onnx, "rb") as f:
        onnx_bytes = f.read()

    def proba_fn(X):
        return registry_utils.onnx_proba(onnx_bytes, X[NUMERIC + CATEGORICAL])

    return _Champion(mv.version, baseline_loss, proba_fn, "mlflow")


def resolve_champion(tracking_uri: str,
                     registered_model_name: str = "hotel-conversion") -> _Champion:
    """Return the current champion (§1.3). Prefer the MLflow Production version; on any
    failure (registry unsupported/unreachable, no Production version) fall back to model_v0."""
    try:
        champ = _mlflow_champion(tracking_uri, registered_model_name)
        if champ is not None:
            return champ
    except Exception:
        pass
    return _offline_champion()


def get_champion_baseline(tracking_uri: str,
                          registered_model_name: str = "hotel-conversion") -> tuple:
    """(champion_version, baseline_loss) from MLflow metadata, else model_v0 fallback (§1.3)."""
    champ = resolve_champion(tracking_uri, registered_model_name)
    return champ.version, champ.baseline_loss


# ----------------------------------------------------------------------------------
# Scoring a labeled day (§1.1)
# ----------------------------------------------------------------------------------

def _score_via_infer(df, infer_url: str):
    """Score a day's rows through the serving stack's gateway /predict (CONTRACTS.md §4.1),
    exercising the real served path. Returns P(converted=1) as a list aligned to df rows."""
    import urllib.request

    probas = []
    for _, r in df.iterrows():
        body = {
            "search_id": str(r.get("search_id", "")),
            "price_ratio": float(r["price_ratio"]),
            "lead_time_days": float(r["lead_time_days"]),
            "star_rating": float(r["star_rating"]),
            "promo_flag": float(r["promo_flag"]),
            "day_of_week": float(r["day_of_week"]),
            "device": str(r["device"]),
            "market": str(r["market"]),
        }
        req = urllib.request.Request(
            infer_url, data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"}, method="POST",
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            probas.append(float(json.loads(resp.read().decode("utf-8"))["proba"]))
    return probas


def score_day(eval_day: int, champion: _Champion, *,
              data_dir: str = "candidate_data/production_stream",
              infer_url: str | None = None):
    """Return (y_true, y_pred_proba) for the labeled day `eval_day` (§1.1).

    Sim path: score day_{eval_day:03d}.csv with the champion. When infer_url is set (serving
    stack up) score via the gateway /predict endpoint instead (same code path as production)."""
    import pandas as pd

    path = _day_csv_path(eval_day, data_dir)
    df = pd.read_csv(path)
    y_true = df[TARGET].to_numpy()
    if infer_url:
        proba = _score_via_infer(df, infer_url)
    else:
        proba = champion.proba_fn(df)
    return y_true, proba


# ----------------------------------------------------------------------------------
# MLflow monitoring run + metric series (§1.2) — one long-lived run per champion version
# ----------------------------------------------------------------------------------

def _monitoring_run_id(client, tracking_uri: str, experiment: str, champion_version: str,
                       create: bool):
    """Find (or, if create, make) the champion's long-lived 'production-monitoring' run."""
    exp = client.get_experiment_by_name(experiment)
    if exp is None:
        if not create:
            return None
        exp_id = client.create_experiment(experiment)
    else:
        exp_id = exp.experiment_id

    runs = client.search_runs(
        [exp_id], filter_string=f"tags.champion_version = '{champion_version}'",
        max_results=1,
    )
    if runs:
        return runs[0].info.run_id
    if not create:
        return None
    run = client.create_run(exp_id, tags={
        "champion_version": champion_version,
        "mlflow.runName": f"champion-v{champion_version}",
    })
    return run.info.run_id


def read_loss_history(tracking_uri: str, champion_version: str,
                      experiment: str = EXPERIMENT) -> dict:
    """Read the champion monitoring run's prior daily_loss series from MLflow (§1.2).

    Returns {step(eval_day): daily_loss}, deduped to the latest logged value per step. Empty
    dict when the run does not exist yet. Stateless: the caller appends today's point."""
    from mlflow.tracking import MlflowClient

    client = MlflowClient(tracking_uri=tracking_uri)
    run_id = _monitoring_run_id(client, tracking_uri, experiment, champion_version,
                                create=False)
    print(f"[read_loss_history] champion=v{champion_version} experiment={experiment!r} "
          f"tracking_uri={tracking_uri} -> run_id={run_id}")
    if run_id is None:
        print("[read_loss_history]   no monitoring run yet -> empty history")
        return {}
    best = {}  # step -> (timestamp, value); keep the latest write per step (re-run safe)
    raw = client.get_metric_history(run_id, "daily_loss")
    for m in raw:
        prev = best.get(m.step)
        if prev is None or m.timestamp >= prev[0]:
            best[m.step] = (m.timestamp, m.value)
    series = {step: v for step, (_, v) in best.items()}
    # Diff aid: raw MLflow points vs the deduped {step: daily_loss} this returns. Compare the
    # printed steps/values against the MLflow UI (Experiments -> production-monitoring -> the
    # champion-v<N> run -> Metrics -> daily_loss).
    print(f"[read_loss_history]   raw daily_loss points={len(raw)}  deduped steps={len(series)}")
    for step in sorted(series):
        print(f"[read_loss_history]     step={step:>3}  daily_loss={series[step]:.6f}")
    return series


def log_daily_metrics(tracking_uri: str, champion_version: str, eval_day: int, *,
                      daily_loss: float, rolling7_avg, ratio, drift_flag: bool,
                      experiment: str = EXPERIMENT) -> None:
    """Log daily_loss/rolling7_avg/ratio/drift_flag at step=eval_day to the champion's
    long-lived 'production-monitoring' run (§1.2)."""
    from mlflow.tracking import MlflowClient

    client = MlflowClient(tracking_uri=tracking_uri)
    run_id = _monitoring_run_id(client, tracking_uri, experiment, champion_version,
                                create=True)
    client.log_metric(run_id, "daily_loss", float(daily_loss), step=eval_day)
    if rolling7_avg is not None:
        client.log_metric(run_id, "rolling7_avg", float(rolling7_avg), step=eval_day)
    if ratio is not None:
        client.log_metric(run_id, "ratio", float(ratio), step=eval_day)
    client.log_metric(run_id, "drift_flag", 1.0 if drift_flag else 0.0, step=eval_day)


# ----------------------------------------------------------------------------------
# Edge-triggered drift event (§1.5 / §1.6)
# ----------------------------------------------------------------------------------

def _recent_event_exists(events_path: str, champion_version: str, eval_day: int,
                         cooldown: int) -> bool:
    """True if a drift_event for this champion was emitted within `cooldown` eval-days
    before `eval_day` (§1.6 cooldown, so a sustained drift doesn't re-fire)."""
    path = _abspath(events_path)
    if not os.path.exists(path):
        return False
    with open(path, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                ev = json.loads(line)
            except json.JSONDecodeError:
                continue
            if (str(ev.get("champion_version")) == str(champion_version)
                    and isinstance(ev.get("eval_day"), int)
                    and 0 <= eval_day - ev["eval_day"] < cooldown):
                return True
    return False


def emit_drift_event(events_path: str, *, eval_day: int, rolling7_avg, baseline_loss: float,
                     ratio, champion_version: str) -> dict:
    """Append one edge-triggered drift_event to events_path (JSONL) in the frozen key order
    (§1.5). Called ONLY on a drift_flag False->True transition (§1.6)."""
    event = {
        "ts": datetime.now(timezone.utc).isoformat(),
        "eval_day": int(eval_day),
        "rolling7_avg": None if rolling7_avg is None else float(rolling7_avg),
        "baseline_loss": float(baseline_loss),
        "ratio": None if ratio is None else float(ratio),
        "champion_version": str(champion_version),
        "event": "drift_detected",
    }
    # Preserve the frozen key order (§1.5) explicitly.
    ordered = {k: event[k] for k in DRIFT_EVENT_KEYS}
    path = _abspath(events_path)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "a") as f:
        f.write(json.dumps(ordered) + "\n")
    return ordered


# ----------------------------------------------------------------------------------
# Local drift_history.csv export (§1 Files) — upsert one row per (eval_day, champion)
# ----------------------------------------------------------------------------------

def write_history_row(row: dict, history_csv: str = DRIFT_HISTORY_CSV) -> None:
    """Upsert one evaluate_day row into the local drift_history.csv export."""
    path = _abspath(history_csv)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    rows = []
    if os.path.exists(path):
        with open(path, "r", newline="") as f:
            for r in csv.DictReader(f):
                rows.append(r)
    key = (str(row["eval_day"]), str(row["champion_version"]))
    rows = [r for r in rows
            if (r.get("eval_day"), r.get("champion_version")) != key]
    rows.append({k: ("" if row.get(k) is None else row.get(k)) for k in HISTORY_FIELDS})
    rows.sort(key=lambda r: (int(r["eval_day"]), str(r["champion_version"])))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(HISTORY_FIELDS))
        w.writeheader()
        w.writerows(rows)


# ----------------------------------------------------------------------------------
# Per-day core (FROZEN §1.1)
# ----------------------------------------------------------------------------------

def evaluate_day(
    eval_day: int,
    *,
    tracking_uri: str,
    registered_model_name: str = "hotel-conversion",
    experiment: str = EXPERIMENT,
    data_dir: str = "candidate_data/production_stream",
    infer_url: str | None = None,
    events_path: str = "monitoring/drift_events.jsonl",
) -> dict:
    """FROZEN core (DOWNSTREAM_CONTRACTS.md §1.1).

    Score the champion on labeled day `eval_day` (= D-1), append daily_loss to the champion's
    MLflow monitoring history (read back from MLflow), run check_drift AS-IS (7/1.15/3), log
    metrics at step=eval_day, and edge-trigger a drift_event on the drift_flag False->True
    transition. Also writes the local drift_history.csv export.

    Returns:
      {eval_day, champion_version, baseline_loss, daily_loss, rolling7_avg, ratio,
       drift_flag, edge_triggered}
    """
    # 1. champion + its baseline_loss (§1.3).
    champion = resolve_champion(tracking_uri, registered_model_name)
    baseline_loss = champion.baseline_loss

    # 2-3. score the labeled day and compute the DS log-loss (§1.1, helper_functions).
    y_true, proba = score_day(eval_day, champion, data_dir=data_dir, infer_url=infer_url)
    daily_loss = float(compute_loss(y_true, proba))

    # 4. read the prior series back from MLflow, append today's point (stateless, §1.2).
    prior = read_loss_history(tracking_uri, champion.version, experiment)
    prior.pop(eval_day, None)  # today's own value from a re-run must not double-count
    merged = dict(prior)
    merged[eval_day] = daily_loss
    # CAUSAL history only: days <= eval_day. A persistent MLflow store can hold FUTURE steps
    # from an earlier sim run; including them would leak future info and mis-fire drift (e.g. at
    # day 1). prev_history excludes today, for the False->True edge transition.
    steps = sorted(merged)
    history = [merged[s] for s in steps if s <= eval_day]
    prev_history = [merged[s] for s in steps if s < eval_day]

    # 5. check_drift AS-IS (§1.4) — rely on the DS helper's own default thresholds, plus the
    #    prior-state flag for the edge transition.
    drift_flag = check_drift(history, baseline_loss)
    prev_flag = check_drift(prev_history, baseline_loss)

    # 6. rolling-7 average + ratio (None until a full window exists).
    if len(history) >= DRIFT_WINDOW:
        rolling7_avg = sum(history[-DRIFT_WINDOW:]) / DRIFT_WINDOW
        ratio = rolling7_avg / baseline_loss if baseline_loss else None
    else:
        rolling7_avg = None
        ratio = None

    # 7. log metrics at step=eval_day (§1.2).
    log_daily_metrics(tracking_uri, champion.version, eval_day,
                      daily_loss=daily_loss, rolling7_avg=rolling7_avg, ratio=ratio,
                      drift_flag=drift_flag, experiment=experiment)

    # 8. edge-trigger on False->True, with cooldown (§1.6).
    edge_triggered = False
    if drift_flag and not prev_flag and not _recent_event_exists(
            events_path, champion.version, eval_day, DRIFT_COOLDOWN_DAYS):
        emit_drift_event(events_path, eval_day=eval_day, rolling7_avg=rolling7_avg,
                         baseline_loss=baseline_loss, ratio=ratio,
                         champion_version=champion.version)
        edge_triggered = True

    row = {
        "eval_day": int(eval_day),
        "champion_version": champion.version,
        "baseline_loss": baseline_loss,
        "daily_loss": daily_loss,
        "rolling7_avg": rolling7_avg,
        "ratio": ratio,
        "drift_flag": bool(drift_flag),
        "edge_triggered": bool(edge_triggered),
    }
    write_history_row(row)
    return row
