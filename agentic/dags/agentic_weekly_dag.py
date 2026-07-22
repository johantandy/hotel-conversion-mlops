"""
agentic_weekly_dag.py — Deliverable #4 SCHEDULED weekly agentic search (Option B).

Unlike agentic_dag.py (triggered only on the #3 gate-FAIL branch), this DAG runs the bounded
agentic search on a WEEKLY cadence to proactively look for a better model — even without a drift
event. Governance: the scheduled path runs with auto_promote=False, so the best gate-passing
candidate is only STAGED as @challenger; a human reviews it (MLflow `agentic-search` audit) and
promotes via the gateway /admin/promote (`make promote`). Nothing touches @champion automatically
on the schedule. (Auto-promote stays the default on the drift-escalation path.)

The deterministic gate still disposes: a weekly run that finds nothing better stages nothing.
Bounded per run (Budget: iters / tokens / wall-clock), plus the Budget cooldown to avoid churn.

Runtime deps (anthropic + optuna) are baked into the airflow image; the LiteLLM/Anthropic auth
(ANTHROPIC_AUTH_TOKEN + ANTHROPIC_BASE_URL, or ANTHROPIC_API_KEY) and model aliases (AGENTIC_MODEL,
AGENTIC_ESCALATION_MODEL) are passed through from the host env in docker-compose. Both the airflow
import (module scope) and the anthropic import (inside run_agentic_search) are guarded so this
module still imports / py_compiles in a plain .venv.
"""
from __future__ import annotations

import glob
import os
import re
import sys

DAG_ID = "hotel_conversion_agentic_weekly"

_HERE = os.path.dirname(os.path.abspath(__file__))
_AGENTIC_DIR = os.path.abspath(os.path.join(_HERE, os.pardir))
_REPO_ROOT = os.path.abspath(os.path.join(_AGENTIC_DIR, os.pardir))
for _p in (_REPO_ROOT, os.path.join(_REPO_ROOT, "serving"),
           os.path.join(_REPO_ROOT, "orchestration"), _AGENTIC_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def _latest_eval_day(data_dir: str | None = None) -> int | None:
    """Pick eval_day = (latest labeled stream day) + 1, so the gate scores the most recent labeled
    day (D-1) and training uses <= D-2. In a real deployment this maps from the schedule's logical
    date to 'today'; here it derives from the available production_stream day files."""
    base = data_dir or os.path.join(_REPO_ROOT, "candidate_data", "production_stream")
    days = []
    for p in glob.glob(os.path.join(base, "day_*.csv")):
        m = re.search(r"day_(\d+)\.csv$", os.path.basename(p))
        if m:
            days.append(int(m.group(1)))
    return (max(days) + 1) if days else None


def run_weekly_agentic_task(**context) -> dict:
    """Airflow PythonOperator callable. Runs the bounded search on the latest labeled data with
    auto_promote=False (stage-for-approval). eval_day / auto_promote can be overridden via the DAG
    run conf. Imports agent lazily so parsing this file doesn't require anthropic."""
    import agent  # lazy: pulls the anthropic-dependent runtime only when the task executes

    conf = (context.get("dag_run").conf if context.get("dag_run") else None) or {}
    params = context.get("params") or {}

    eval_day = conf.get("eval_day", params.get("eval_day"))
    if eval_day is None:
        eval_day = _latest_eval_day()
    if eval_day is None:
        raise ValueError("no eval_day given and no production_stream day files found")
    eval_day = int(eval_day)

    tracking_uri = conf.get("tracking_uri", params.get(
        "tracking_uri", os.environ.get("MLFLOW_TRACKING_URI", "http://localhost:5000")))
    W = int(conf.get("W", params.get("W", 14)))
    margin = float(conf.get("margin", params.get("margin", 0.01)))
    # Scheduled path defaults to human-approval (stage, don't promote). Override in conf if desired.
    auto_promote = bool(conf.get("auto_promote", params.get("auto_promote", False)))

    summary = agent.run_agentic_search(
        eval_day, budget=agent.Budget(), tracking_uri=tracking_uri, W=W, margin=margin,
        auto_promote=auto_promote,
    )

    # Surface the outcome in the Airflow task log (the human-approval signal).
    if summary.get("staged_for_approval"):
        print(f"[agentic-weekly] CANDIDATE STAGED for approval: {summary.get('approval')}")
    elif summary.get("promoted"):
        print(f"[agentic-weekly] auto-promoted -> champion v{summary.get('champion_version')}")
    else:
        print(f"[agentic-weekly] no promotion: {summary.get('escalation', 'no gate-passing candidate')}")
    return summary


def _build_dag():
    """Construct the DAG. Import airflow lazily/guarded so the module still imports without it."""
    try:
        from airflow import DAG
        from airflow.operators.python import PythonOperator
    except ImportError:
        return None

    import pendulum

    with DAG(
        dag_id=DAG_ID,
        schedule="@weekly",  # Option B: proactive weekly search (not drift-triggered)
        start_date=pendulum.datetime(2024, 1, 1, tz="UTC"),
        catchup=False,  # don't backfill missed weeks
        max_active_runs=1,  # never run two searches at once
        params={"eval_day": None, "W": 14, "margin": 0.01, "auto_promote": False},
        tags=["hotel-conversion", "agentic", "deliverable-4", "weekly"],
    ) as dag:
        PythonOperator(
            task_id="weekly_agentic_search",
            python_callable=run_weekly_agentic_task,
        )
    return dag


# Airflow discovers a module-level DAG object; None when airflow isn't installed (import-safe).
dag = _build_dag()
