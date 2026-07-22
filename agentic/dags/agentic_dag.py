"""
agentic_dag.py — Deliverable #4 Airflow wrapper.

An Airflow task on the #3 retraining DAG's gate-FAIL branch: run the bounded agentic search, and
on success hand the best gate-passing candidate to #3's deterministic promote (inside
run_agentic_search). THIN glue over agentic/agent.py — the SAME function the sim driver calls
inline; only the host swaps (DOWNSTREAM_CONTRACTS.md §3/§4, AGENTIC_PLAN.md).

Promotion still flows ONLY through the deterministic gate -> model-sync; the agent has no
promote tool.

NOTE: apache-airflow + anthropic are runtime deps of #4 (see requirements.txt). Both the airflow
import (module scope) and the anthropic import (inside agent.run_agentic_search) are guarded so
this module still imports / py_compiles in a plain .venv without them.
"""
from __future__ import annotations

import os
import sys

DAG_ID = "hotel_conversion_agentic"

_HERE = os.path.dirname(os.path.abspath(__file__))
_AGENTIC_DIR = os.path.abspath(os.path.join(_HERE, os.pardir))
_REPO_ROOT = os.path.abspath(os.path.join(_AGENTIC_DIR, os.pardir))
for _p in (_REPO_ROOT, os.path.join(_REPO_ROOT, "serving"),
           os.path.join(_REPO_ROOT, "orchestration"), _AGENTIC_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def run_agentic_task(**context) -> dict:
    """Airflow PythonOperator callable. Reads eval_day from the DAG run conf / params (passed by
    the #3 DAG on the gate-FAIL branch via TriggerDagRunOperator) and runs the bounded search.
    Imports agent lazily so a plain import of this DAG file doesn't require anthropic."""
    import agent  # lazy: pulls the anthropic-dependent runtime only when the task executes

    conf = (context.get("dag_run").conf if context.get("dag_run") else None) or {}
    params = context.get("params") or {}
    eval_day = int(conf.get("eval_day", params.get("eval_day")))
    tracking_uri = conf.get("tracking_uri", params.get(
        "tracking_uri", os.environ.get("MLFLOW_TRACKING_URI", "http://localhost:5000")))
    W = int(conf.get("W", params.get("W", 14)))
    margin = float(conf.get("margin", params.get("margin", 0.01)))

    return agent.run_agentic_search(
        eval_day, budget=agent.Budget(), tracking_uri=tracking_uri, W=W, margin=margin
    )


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
        schedule=None,  # triggered by the #3 retraining DAG on the eval_gate FAIL branch
        start_date=pendulum.datetime(2024, 1, 1, tz="UTC"),
        catchup=False,
        params={"eval_day": None, "W": 14, "margin": 0.01},
        tags=["hotel-conversion", "agentic", "deliverable-4"],
    ) as dag:
        PythonOperator(
            task_id="agentic_search",
            python_callable=run_agentic_task,
        )
    return dag


# Airflow discovers a module-level DAG object; None when airflow isn't installed (import-safe).
dag = _build_dag()
