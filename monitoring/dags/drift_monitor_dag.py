"""
drift_monitor_dag.py — Deliverable #2 Airflow wrapper: the DAILY drift-check DAG.

THIN glue over monitoring/drift_monitor.py — the SAME `evaluate_day` the sim runs inline; only
the operators/backends differ. Triggered with conf {eval_day: N} (in production the scheduler
would pass "yesterday"). On a drift edge-trigger it fires the retraining DAG via
TriggerDagRunOperator with conf {eval_day: N+1} — a drift at labeled day N unlocks retraining for
day D=N+1 (window ≤ D-2). This is the "monitor daily → drift event → trigger retrain" edge in
SYSTEM_DIAGRAM.md.

Flow: evaluate_day → drift_branch (BranchPythonOperator)
        ├── edge_triggered=True  → trigger_retraining (TriggerDagRunOperator → hotel_conversion_retraining)
        └── edge_triggered=False → no_drift (EmptyOperator)

apache-airflow is import-guarded so this module imports/py_compiles in a plain .venv without it.
"""
from __future__ import annotations

import os
import sys

_MON_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))   # monitoring/
_REPO_ROOT = os.path.abspath(os.path.join(_MON_DIR, os.pardir))
for _p in (_MON_DIR, _REPO_ROOT, os.path.join(_REPO_ROOT, "serving"),
           os.path.join(_REPO_ROOT, "orchestration")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import drift_monitor  # noqa: E402  (the shared core; the DAG duplicates NO logic)

DAG_ID = "hotel_conversion_drift_monitor"
RETRAINING_DAG_ID = "hotel_conversion_retraining"
DEFAULT_TRACKING_URI = os.environ.get("MLFLOW_TRACKING_URI", "http://localhost:5000")

T_EVAL = "evaluate_day"
T_BRANCH = "drift_branch"
T_TRIGGER = "trigger_retraining"
T_NODRIFT = "no_drift"


def _eval_day(context) -> int:
    conf = (getattr(context.get("dag_run"), "conf", None) or {})
    if "eval_day" not in conf:
        raise ValueError("drift DAG requires dag_run.conf['eval_day'] (the labeled day to check)")
    return int(conf["eval_day"])


def evaluate_day_task(**context):
    """Run the per-day drift core for eval_day; push the result row to XCom for the branch."""
    day = _eval_day(context)
    row = drift_monitor.evaluate_day(
        day,
        tracking_uri=DEFAULT_TRACKING_URI,
        experiment=drift_monitor.EXPERIMENT,
    )
    # XCom must be JSON-able; the row already is (numbers/bool/None/str).
    context["ti"].xcom_push(key="row", value=row)
    print(f"[drift_monitor_dag] eval_day={day} drift_flag={row['drift_flag']} "
          f"edge_triggered={row['edge_triggered']} rolling7={row['rolling7_avg']} "
          f"baseline={row['baseline_loss']} champion=v{row['champion_version']}")
    return row["edge_triggered"]


def drift_branch(**context):
    """Route to the retraining trigger on a drift edge, else to the no-op."""
    row = context["ti"].xcom_pull(task_ids=T_EVAL, key="row") or {}
    return T_TRIGGER if row.get("edge_triggered") else T_NODRIFT


# --------------------------------------------------------------------------------------
# DAG construction — guarded so this module imports without Airflow installed.
# --------------------------------------------------------------------------------------
try:
    import pendulum
    from airflow import DAG
    from airflow.operators.python import BranchPythonOperator, PythonOperator
    from airflow.operators.empty import EmptyOperator
    from airflow.operators.trigger_dagrun import TriggerDagRunOperator

    _AIRFLOW_AVAILABLE = True
except Exception:  # noqa: BLE001 - airflow not installed in a plain .venv; module still imports
    _AIRFLOW_AVAILABLE = False
    dag = None


if _AIRFLOW_AVAILABLE:
    with DAG(
        dag_id=DAG_ID,
        schedule=None,                       # conf-driven for the demo; @daily in production
        start_date=pendulum.datetime(2024, 1, 1, tz="UTC"),
        catchup=False,
        max_active_runs=1,
        tags=["mlops", "drift", "deliverable-2"],
        doc_md=__doc__,
    ) as dag:
        t_eval = PythonOperator(task_id=T_EVAL, python_callable=evaluate_day_task)
        t_branch = BranchPythonOperator(task_id=T_BRANCH, python_callable=drift_branch)
        t_nodrift = EmptyOperator(task_id=T_NODRIFT)

        # Drift edge → trigger the retraining DAG for the NEXT day (D = eval_day + 1).
        t_trigger = TriggerDagRunOperator(
            task_id=T_TRIGGER,
            trigger_dag_id=RETRAINING_DAG_ID,
            conf={"eval_day": "{{ (dag_run.conf['eval_day'] | int) + 1 }}"},
            wait_for_completion=False,
            reset_dag_run=True,
        )

        t_eval >> t_branch >> [t_trigger, t_nodrift]
