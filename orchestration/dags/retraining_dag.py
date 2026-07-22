"""
retraining_dag.py — Deliverable #3 Airflow wrapper.

THIN glue over orchestration/retrain.py — the DAG orchestrates the SAME functions the sim
driver calls inline; only the operators/backends differ (DOWNSTREAM_CONTRACTS.md §2/§4,
ORCHESTRATION_PLAN.md). Triggered by the drift DAG via TriggerDagRunOperator(conf={eval_day:D}).

Flow: assemble_window -> train_candidate -> package_and_register (Staging)
      -> eval_gate (BranchPythonOperator) --PASS--> promote
                                          --FAIL--> keep champion + TriggerDagRunOperator(agentic #4).

apache-airflow is a runtime dep of #3 (see requirements.txt). It is import-guarded so this
module still py_compiles / imports in a plain .venv WITHOUT Airflow installed; the DAG object
is only constructed when Airflow is importable.
"""
from __future__ import annotations

import os
import sys

# Make orchestration/retrain.py importable whether Airflow parses this from dags/ or elsewhere.
_ORCH_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
if _ORCH_DIR not in sys.path:
    sys.path.insert(0, _ORCH_DIR)

import retrain  # noqa: E402  (the shared core; the DAG duplicates NO logic)

DAG_ID = "hotel_conversion_retraining"
AGENTIC_DAG_ID = "hotel_conversion_agentic"      # #4 escalation target (fail branch)

DEFAULT_TRACKING_URI = os.environ.get("MLFLOW_TRACKING_URI", "http://localhost:5000")

# Task ids (module-level so the branch callable can return them by name).
T_WINDOW = "assemble_window"
T_TRAIN = "train_candidate"
T_PACKAGE = "package_and_register"
T_GATE = "eval_gate"
T_PROMOTE = "promote"
T_KEEP = "keep_champion_escalate"
T_ESCALATE = "trigger_agentic_search"


# --------------------------------------------------------------------------------------
# Task callables — each is a thin shim onto retrain.py. Non-serializable sklearn models are
# passed between tasks via a per-run scratch pickle (path carried on XCom); everything else
# is plain JSON-able data. No retrain logic is re-implemented here.
# --------------------------------------------------------------------------------------

def _eval_day(context) -> int:
    """Read eval_day=D from the triggering DagRun conf (drift DAG passes conf={'eval_day': D})."""
    conf = (getattr(context.get("dag_run"), "conf", None) or {})
    if "eval_day" not in conf:
        raise ValueError("retraining DAG requires dag_run.conf['eval_day'] (=D from the drift trigger)")
    return int(conf["eval_day"])


def _scratch_model_path(context) -> str:
    run_id = getattr(context.get("dag_run"), "run_id", "manual")
    safe = "".join(c if c.isalnum() else "_" for c in str(run_id))
    return os.path.join("/tmp", f"retrain_candidate_{safe}.pkl")


def assemble_window_task(**context):
    W = int((context["dag_run"].conf or {}).get("W", retrain.DEFAULT_WINDOW))
    paths = retrain.assemble_window(_eval_day(context), W)
    if not paths:
        raise ValueError(f"no trainable window (<= D-2) for D={_eval_day(context)}")
    return paths


def train_candidate_task(**context):
    import pickle
    ti = context["ti"]
    csv_paths = ti.xcom_pull(task_ids=T_WINDOW)
    spec = (context["dag_run"].conf or {}).get("spec")  # None => default LR pipeline
    model = retrain.train_candidate(spec, csv_paths)
    dst = _scratch_model_path(context)
    with open(dst, "wb") as fh:
        pickle.dump(model, fh)
    return dst


def package_and_register_task(**context):
    import pickle
    import pandas as pd
    ti = context["ti"]
    with open(ti.xcom_pull(task_ids=T_TRAIN), "rb") as fh:
        model = pickle.load(fh)
    # Holdout for parity + baseline_loss = the D-1 slice (a TRUE holdout, never in the training
    # window which ends at D-2). Using the in-window D-2 day would be in-sample and bias the
    # drift monitor's reference. Matches the inline retrain path + the agentic path.
    hold = pd.read_csv(retrain.day_csv_path(_eval_day(context) - 1))
    holdout = (hold[retrain.NUMERIC + retrain.CATEGORICAL], hold[retrain.TARGET])
    reg = retrain.package_and_register(
        model, holdout, tracking_uri=DEFAULT_TRACKING_URI,
        run_name=f"retrain_D{_eval_day(context)}",
    )
    return reg


def eval_gate_branch(**context):
    """BranchPythonOperator callable: score candidate (Staging) vs champion (Production) on the
    D-1 slice via retrain.eval_gate; route to promote (PASS) or keep+escalate (FAIL)."""
    import pickle
    ti = context["ti"]
    with open(ti.xcom_pull(task_ids=T_TRAIN), "rb") as fh:
        candidate = pickle.load(fh)
    champion = retrain.load_champion(DEFAULT_TRACKING_URI)
    margin = float((context["dag_run"].conf or {}).get("margin", retrain.DEFAULT_MARGIN))
    gate = retrain.eval_gate(candidate, champion, _eval_day(context), margin)
    ti.xcom_push(key="gate", value=gate)
    return T_PROMOTE if gate["passed"] else T_KEEP


def promote_task(**context):
    return retrain.promote()


def keep_champion_task(**context):
    """Gate FAIL: keep the incumbent champion, archive the candidate (§2 fail path is a feature)."""
    ti = context["ti"]
    reg = ti.xcom_pull(task_ids=T_PACKAGE) or {}
    archived = retrain._archive_candidate(reg.get("version"), DEFAULT_TRACKING_URI)
    return {"status": "kept_champion", "candidate_archived": archived, "gate": ti.xcom_pull(key="gate")}


# --------------------------------------------------------------------------------------
# DAG construction — guarded so this module imports without Airflow installed.
# --------------------------------------------------------------------------------------

try:
    import pendulum
    from airflow import DAG
    from airflow.operators.python import BranchPythonOperator, PythonOperator
    from airflow.operators.trigger_dagrun import TriggerDagRunOperator

    _AIRFLOW_AVAILABLE = True
except Exception:  # noqa: BLE001 - airflow not installed in a plain .venv; module still imports
    _AIRFLOW_AVAILABLE = False
    dag = None


if _AIRFLOW_AVAILABLE:
    with DAG(
        dag_id=DAG_ID,
        schedule=None,                       # event-driven: fired by the drift DAG's trigger
        start_date=pendulum.datetime(2024, 1, 1, tz="UTC"),
        catchup=False,
        max_active_runs=1,                   # retrain cooldown: never two retrains at once
        tags=["mlops", "retraining", "deliverable-3"],
        doc_md=__doc__,
    ) as dag:
        t_window = PythonOperator(task_id=T_WINDOW, python_callable=assemble_window_task)
        t_train = PythonOperator(task_id=T_TRAIN, python_callable=train_candidate_task)
        t_package = PythonOperator(task_id=T_PACKAGE, python_callable=package_and_register_task)
        t_gate = BranchPythonOperator(task_id=T_GATE, python_callable=eval_gate_branch)
        t_promote = PythonOperator(task_id=T_PROMOTE, python_callable=promote_task)
        t_keep = PythonOperator(task_id=T_KEEP, python_callable=keep_champion_task)

        # Fail branch escalates to the agentic search DAG (#4) — TriggerDagRunOperator entry.
        t_escalate = TriggerDagRunOperator(
            task_id=T_ESCALATE,
            trigger_dag_id=AGENTIC_DAG_ID,
            conf={"eval_day": "{{ dag_run.conf.get('eval_day') }}"},
            wait_for_completion=False,
            reset_dag_run=True,
        )

        t_window >> t_train >> t_package >> t_gate >> [t_promote, t_keep]
        t_keep >> t_escalate
