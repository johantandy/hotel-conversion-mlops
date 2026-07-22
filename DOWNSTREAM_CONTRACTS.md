# DOWNSTREAM_CONTRACTS.md — Frozen Interfaces for the MLOps Deliverables (#2, #3, #4)

**Status: FROZEN. This file is the single source of truth for the downstream stack.**
It pins the shared interfaces between the drift monitor (#2), the retraining orchestration
(#3), the agentic self-improvement loop (#4), and the simulation driver — so those pieces
can be built in parallel against a stable contract.

This file sits **below** `CONTRACTS.md` (the serving skeleton: MLflow registry
`hotel-conversion`, model-sync promote/reconcile, Triton) — that stack is BUILT and
runtime-verified and is **reused, not modified**. Where a mechanism is defined in
`CONTRACTS.md` (ONNX signature §1, registry/stages §3, model-sync §6, prediction_logs §7),
that definition wins and is only referenced here.

Design rationale lives in `archive/DRIFT_PLAN.md`, `archive/ORCHESTRATION_PLAN.md`, `archive/AGENTIC_PLAN.md`.
Where prose and this file disagree on a name/shape, **this file wins**.

## 0. Shared foundations (all deliverables)

- **Feature schema is fixed** — imported, never re-declared:
  `from train import NUMERIC, CATEGORICAL, TARGET, build_pipeline`.
  `NUMERIC = [price_ratio, lead_time_days, star_rating, promo_flag, day_of_week]`,
  `CATEGORICAL = [device, market]`, `TARGET = "converted"`. `search_id` is an id, not a feature.
- **Metrics are DS-authored, used AS-IS** — `from helper_functions import compute_loss, check_drift`.
  `compute_loss(y_true, y_pred_proba)` = binary log-loss. `check_drift(history, baseline_loss,
  window=7, threshold_ratio=1.15, min_consecutive=3)`. **Do not rewrite these.**
- **ONNX / parity / register is a single shared module** — `serving/registry_utils.py`
  (extracted from `seed_registry.py`). Everything that produces a new `hotel-conversion`
  version calls it; **no re-implementation anywhere.** Public surface:
  ```python
  from registry_utils import (
      NUMERIC, CATEGORICAL, TARGET, build_pipeline, compute_loss,   # re-exported
      OUTPUT_LABEL, OUTPUT_PROBABILITIES,                            # "label", "probabilities"
      ONNX_ARTIFACT_PATH,                                            # "onnx/model.onnx"
      BASELINE_LOSS_KEY, PARITY_KEY,                                 # "baseline_loss", "onnx_parity_max_abs_diff"
      build_initial_types, convert_to_onnx, onnx_proba,
      parity_max_abs_diff, assert_parity,                            # §1.4 gate (fail closed)
      register_onnx_version,                                         # convert->parity->log->register->tag->transition
  )
  ```
  `register_onnx_version(model, X_holdout, y_holdout, *, tracking_uri,
  registered_model_name="hotel-conversion", stage=None, parity_tolerance=1e-5,
  target_opset=17, run_name=None, extra_tags=None, archive_existing_versions=True,
  baseline_loss=None) -> {"version": int, "run_id": str, "baseline_loss": float,
  "onnx_parity_max_abs_diff": float}`. Fails closed if parity > tolerance.
- **Registry names/stages/metadata** (from `CONTRACTS.md` §3/§3.1, reused verbatim):
  registered model `hotel-conversion`; stages `Production`(champion) / `Staging`(challenger) /
  `Archived`; per-version metadata `baseline_loss` (metric + version tag) and
  `onnx_parity_max_abs_diff`. `baseline_loss` = the version's holdout log-loss.
- **Promotion is exactly the serving path** — model-sync `promote()` (MLflow Staging→Production,
  fail-closed Triton reconcile). Downstream code calls model-sync's `promote`, never a new
  mechanism (`from serving.model_sync.sync import promote` in-process, or the model-sync
  `POST /promote` / `promote` CLI). Rollback levers (registry demote, `challenger_pct=0`) unchanged.
- **Data-latency model (asymmetric, DS handoff), on simulated day D:**
  - Monitor (#2) **evaluates through D-1** (labels for D-1 have just landed).
  - Retrain (#3) trains on data **through D-2 only** (NEVER D-1 or D); **D-1 is the held-out eval slice**.
  - Enforced *in the tools*, not by convention.
- **Production-stream day files:** `candidate_data/production_stream/day_{NNN}.csv`,
  zero-padded width 3, `NNN` ∈ `001..060`. Columns include `day, search_id`, the 7 features,
  and `converted`. Helper `day_csv_path(d) -> ".../day_{d:03d}.csv"` lives in `retrain.py`.
- **Run environment:** the repo `.venv` (Python 3.11; has pandas, numpy, scikit-learn,
  skl2onnx, onnx, onnxruntime, mlflow==2.14.1). `anthropic`, `optuna`, `apache-airflow` are
  **runtime deps of #3/#4 to be installed into `.venv`** (see each `requirements.txt`).

---

## 1. Drift monitor (#2) — `monitoring/`

### 1.1 Per-day core function signature (FROZEN)

```python
# monitoring/drift_monitor.py
def evaluate_day(
    eval_day: int,                      # the LABELED day being scored = D-1 (see 1.5)
    *,
    tracking_uri: str,
    registered_model_name: str = "hotel-conversion",
    experiment: str = "production-monitoring",
    data_dir: str = "candidate_data/production_stream",
    infer_url: str | None = None,       # gateway/Triton /infer if serving is up; else direct-load champion
    events_path: str = "monitoring/drift_events.jsonl",
) -> dict:
    """Score the champion on day `eval_day`, append daily_loss to the champion's monitoring
    history (read back from MLflow), run check_drift, log metrics at step=eval_day, and
    edge-trigger a drift_event on a False->True transition. Returns the row below."""
```

Return dict (one per day):
```python
{
  "eval_day": int, "champion_version": str, "baseline_loss": float,
  "daily_loss": float, "rolling7_avg": float | None, "ratio": float | None,
  "drift_flag": bool, "edge_triggered": bool,
}
```

### 1.2 MLflow monitoring conventions (FROZEN)

- Experiment name: **`production-monitoring`**.
- **One long-lived run per champion version** (run name / tag identifies the champion version).
  After a retrain, the new champion gets its own fresh run and its own clean series.
- Metrics logged **with `step=eval_day`**: `daily_loss`, `rolling7_avg`, `ratio`
  (= `rolling7_avg / baseline_loss`), `drift_flag` (0/1).
- Each daily invocation is **stateless**: it reads the prior `daily_loss` series back from
  the champion's monitoring run, appends today's point, and re-runs `check_drift`.
- Airflow's metadata DB is for DAG state only; app metrics live in MLflow.

### 1.3 baseline_loss source (FROZEN)

- Primary: **the champion version's MLflow metadata** — the `baseline_loss` metric/tag on the
  Production version (written by `register_onnx_version`, `CONTRACTS.md` §3.1). The reference
  **moves with the champion**: after a promote, the new version's `baseline_loss` is used.
- Offline fallback (serving/registry down): recompute `model_v0` holdout log-loss via
  `compute_loss` on the `train.py` split (≈ 0.63) so the sim runs standalone.

### 1.4 check_drift usage (FROZEN — AS-IS)

`check_drift(loss_history, baseline_loss, window=7, threshold_ratio=1.15, min_consecutive=3)`
called unchanged. Documented behavior (not modified): needs ≥7 labeled days before it can
fire; requires 3 consecutive over-threshold rolling-7 windows; only flags *increases*.

### 1.5 drift_event JSONL schema (FROZEN)

`monitoring/drift_events.jsonl`, one JSON object per emitted event:
```json
{"ts": "<RFC3339 UTC>", "eval_day": 35, "rolling7_avg": 0.729, "baseline_loss": 0.631,
 "ratio": 1.155, "champion_version": "1", "event": "drift_detected"}
```
Frozen keys, this order: `ts, eval_day, rolling7_avg, baseline_loss, ratio,
champion_version, event`.

### 1.6 Edge-trigger (FROZEN)

Emit an event **only on the `drift_flag` False→True transition** (with cooldown), not once per
day while drift is sustained. This JSONL record is the retrain trigger consumed by #3.

### 1.7 Latency (FROZEN)

The monitor evaluates day **D using labels through D-1**: on simulated day D it scores the
day-(D-1) batch. In the driver, `evaluate_day` is called with `eval_day = D-1`.

Files: `drift_monitor.py` (core), `run_simulation.py` (driver, see §4),
`requirements.txt`; generated: `drift_history.csv` (local export only), `drift_events.jsonl`.

---

## 2. Retraining orchestration (#3) — `orchestration/retrain.py`

The core module; the Airflow DAG and the sim driver both call these functions. FROZEN API:

```python
def assemble_window(eval_day: int, W: int = 14,
                    data_dir: str = "candidate_data/production_stream") -> list[str]:
    """Return day CSV paths for days [D-2-W+1 .. D-2] (inclusive), D = eval_day.
    Fixed-size sliding window. INVARIANT: max training day <= D-2 (never D-1 or D).
    Clamps the low end at day 1; returns existing paths in ascending day order."""

def train_candidate(spec: "CandidateSpec | dict", csv_paths: list[str]):
    """Train ONE candidate and return a FITTED sklearn Pipeline. Trains in <1 min.
    spec default = the current LR pipeline via train.build_pipeline(). spec fields
    (model_family / hyperparams / feature_interactions / calibration / scaling) let #4
    vary the architecture within the fixed feature schema. Reuses NUMERIC/CATEGORICAL."""

def package_and_register(model, holdout: tuple, *, tracking_uri: str,
                         registered_model_name: str = "hotel-conversion",
                         run_name: str | None = None,
                         extra_tags: dict | None = None) -> dict:
    """ONNX-convert + parity-check + register a NEW MLflow version, transition -> Staging.
    Thin wrapper over registry_utils.register_onnx_version(stage="Staging"); holdout =
    (X_holdout, y_holdout) used for parity + baseline_loss. Returns register_onnx_version's
    dict {version, run_id, baseline_loss, onnx_parity_max_abs_diff}."""

def eval_gate(candidate, champion, eval_day: int, margin: float = 0.01,
              data_dir: str = "candidate_data/production_stream") -> dict:
    """Score BOTH models on the D-1 slice (day = eval_day-1) with compute_loss.
    PASS iff cand_loss <= champ_loss * (1 - margin). Comparing on the SAME slice.
    Returns {"passed": bool, "cand_loss": float, "champ_loss": float,
             "margin": float, "eval_day": int, "slice_day": int}."""

def promote() -> dict:
    """Auto-promote on gate pass. Delegates to the serving stack's model-sync promote
    (Staging->Production, fail-closed Triton reconcile). Returns model-sync's
    {"status": "promoted", "champion_version": "<n>"}. NO new mechanism."""

def retrain(eval_day: int, *, W: int = 14, margin: float = 0.01, tracking_uri: str,
            **kw) -> dict:
    """Orchestrates assemble_window -> train_candidate(default spec) -> package_and_register
    -> eval_gate -> promote() on pass. This is the entry point the drift edge-trigger and the
    Airflow DAG both call. On gate FAIL: keep champion, mark candidate Archived, signal
    escalation to #4. Returns a summary dict incl. the eval_gate result and promoted version."""
```

**Invariants (FROZEN):** training window max day ≤ D-2; eval slice = D-1; margin = **0.01**
(1% relative); auto-promote on pass; no silent promotion (gate is mandatory); fail path is
not an error (escalate to #4). A day-CSV helper `day_csv_path(d)` is exported here.

Files: `retrain.py`, `dags/retraining_dag.py` (thin Airflow wrapper, `TriggerDagRunOperator`
target from the drift DAG; `BranchPythonOperator` on the gate), `requirements.txt`.

---

## 3. Agentic self-improvement loop (#4) — `agentic/`

Escalation target when #3's plain retrain fails the gate. **LLM proposes, deterministic gate
disposes.** The agent's only power is to emit candidate specs and read results.

### 3.1 Candidate-spec JSON schema (FROZEN — the action-space guardrail)

```jsonc
{
  "model_family": "logistic_regression" | "hist_gradient_boosting",   // required, enum
  "hyperparams": { /* LR: C, penalty(l2|l1|elasticnet), l1_ratio, class_weight;
                      HGB: learning_rate, max_leaf_nodes, max_depth, l2_regularization,
                           max_iter, min_samples_leaf */ },
  "feature_interactions": [ ["star_rating","price_ratio"], ["lead_time_days","device"] ],
  "calibration": null | "sigmoid" | "isotonic",   // CalibratedClassifierCV
  "scaling": true | false,                          // StandardScaler on numerics before clf
  "rationale": "why this spec, given the drift diagnosis + history"   // required, string
}
```
Validated by `agentic/schema.py::validate_spec(spec) -> CandidateSpec` **before anything
runs**. Anything outside the enums / lever set / fixed feature schema (e.g. an invented
feature, an unlisted model family) → **rejected, not executed**; the agent is asked to revise.
`feature_interactions` entries must be pairs drawn from `NUMERIC + CATEGORICAL`.

### 3.2 Tools exposed to the agent (FROZEN)

```python
# agentic/tools.py — wrap #3 retrain.py; enforce window<=D-2 / eval=D-1 physically.
def profile_window(eval_day: int, W: int = 14) -> dict:
    """Feature distributions, class balance, and which features drifted vs baseline (PSI).
    Read-only; feeds the diagnosis. Uses only days <= D-2."""

def train_and_eval(spec: dict, eval_day: int, W: int = 14, margin: float = 0.01) -> dict:
    """Validate spec -> retrain.train_candidate on window<=D-2 -> package_and_register
    (Staging) -> eval_gate on D-1. Returns {log_loss, auc, brier, ece, passed, version,
    cand_loss, champ_loss, spec}. Deterministic + seeded."""

def get_history() -> list[dict]:
    """Prior specs + results this session (audit trail)."""
```
- **`promote(...)` is intentionally NOT a tool.** Promotion is only ever invoked by the
  deterministic gate on the best gate-passing candidate (via #3 `promote()`). The agent
  physically cannot call it.

### 3.3 Loop, budget, LLM stack (FROZEN)

- `agent.py::run_agentic_search(eval_day, *, budget: "Budget", tracking_uri, model=...) -> dict`
  builds context (problem + fixed schema, DS lever space, champion metrics, drift diagnosis
  + PSI, window profile, history), then loops: `propose -> validate -> train_and_eval -> log
  to MLflow -> append history`; stops on gate-cleared-with-margin, budget exhausted, or "no
  promising direction". `best = argmin D-1 log-loss among gate-passers`; if best passes →
  hand to #3 `promote()`; else report to a human (no promotion).
- **Budget caps (FROZEN):** `Budget(max_iters: int, token_budget: int, ...)` — max iterations
  **and** a token/spend ceiling per escalation; cooldown so it doesn't re-fire while drift is
  sustained. The loop halts at whichever cap trips first.
- **LLM stack:** **Claude via the Claude Agent SDK** (`anthropic` package), tool-use +
  structured outputs for the spec schema. Sonnet-class default, escalate to Opus for hard
  cases. **Runtime needs `ANTHROPIC_API_KEY`** (from env / cloud secret manager; never
  committed).
- `optuna_tuner.py`: deterministic, seeded numeric tuning **within a family the agent has
  selected** (fine-tuning step, not the strategy layer).

Files: `agent.py`, `tools.py`, `schema.py`, `optuna_tuner.py`, `dags/agentic_dag.py`
(Airflow task on the #3 fail branch), `requirements.txt`.

---

## 4. Simulation driver — `monitoring/run_simulation.py` (FROZEN)

```python
def run_simulation(days: int = 60, *, W: int = 14, margin: float = 0.01,
                   tracking_uri: str, ...) -> list[dict]:
    """Loop eval_day = 1..days. Each iteration:
       1. drift_monitor.evaluate_day(eval_day=D-1, ...)  # scores the labeled D-1 batch
       2. ON a drift edge-trigger (False->True) -> call orchestration.retrain(eval_day=D, ...)
          INLINE (auto-promote on gate pass; on fail, escalate to agentic.run_agentic_search).
       The FULL closed loop runs locally WITHOUT Airflow. The Airflow DAGs (retraining_dag,
       agentic_dag) are thin wrappers over these SAME functions."""
```
- The sim calls the **drift core each day** and, on an edge-trigger, calls
  **`orchestration.retrain` inline** — no Airflow required to run end-to-end.
- Airflow DAGs merely wrap the same functions (`TriggerDagRunOperator` from drift→retrain;
  `agentic_dag` on the #3 gate-fail branch). Same logic, only the host swaps.
- Prints a per-day summary table + plots daily loss vs the `baseline × 1.15` band; writes
  `drift_history.csv` + `drift_events.jsonl`.

---

## 5. Cross-check summary (quick reference)

- **Shared ONNX/register core:** `serving/registry_utils.py` — `convert_to_onnx`,
  `assert_parity` (§1.4 gate), `register_onnx_version` (stage-aware). Reused by
  seed_registry (#1), retrain (#3), agentic tools (#4). No duplication.
- **#2 core:** `evaluate_day(eval_day, ...) -> row dict`; experiment `production-monitoring`,
  one run/champion, metrics `daily_loss/rolling7_avg/ratio/drift_flag` at `step=eval_day`;
  baseline_loss from champion metadata (fallback: model_v0 holdout); `check_drift` AS-IS
  (7/1.15/3); edge-trigger False→True; evaluates D using labels through D-1.
- **drift_event schema:** `{ts, eval_day, rolling7_avg, baseline_loss, ratio,
  champion_version, event}`.
- **#3 API:** `assemble_window(eval_day, W=14)` (days ≤ D-2), `train_candidate(spec, csvs)`,
  `package_and_register(model, holdout)` → Staging, `eval_gate(cand, champ, eval_day,
  margin=0.01)` on D-1 (pass iff `cand ≤ champ*(1-margin)`), `promote()` via model-sync;
  auto-promote on pass.
- **#4 spec schema:** `{model_family(logistic_regression|hist_gradient_boosting),
  hyperparams, feature_interactions[], calibration(null|sigmoid|isotonic), scaling,
  rationale}`; tools `profile_window/train_and_eval/get_history`; `promote` NOT a tool;
  budget caps (max_iters, token_budget); Claude Agent SDK; needs `ANTHROPIC_API_KEY`.
- **Driver:** `run_simulation(days=60)` — drift core daily; retrain inline on edge-trigger;
  no Airflow needed; DAGs wrap the same functions.

---

## Amendment — aliases replace Stages (2026-07-21)

MLflow Stages are deprecated (2.9+); the registry was migrated to **aliases**. This supersedes every
`Production`/`Staging`/`Archived` reference above:
- `@champion` (was Production), `@challenger` (was Staging), "archived" = a version with **no alias**.
- `register_onnx_version(alias=...)` (not `stage=...`); champion resolved via
  `get_model_version_by_alias("champion")`; `promote()` sets `@champion` to the `@challenger` version
  and clears `@challenger`; `_archive_candidate` drops the `@challenger` alias.
- `baseline_loss` still lives as a per-version metric/tag; the drift monitor reads it off the
  `@champion` version. All flow/choreography is otherwise unchanged.
