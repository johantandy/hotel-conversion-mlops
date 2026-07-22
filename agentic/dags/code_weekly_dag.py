"""
code_weekly_dag.py — Deliverable #4 SCHEDULED weekly CODE-improvement loop.

Runs the autonomous code agent (agentic/code_loop) on a weekly cadence: it works in an isolated
git worktree, makes a small scoped change, gates it on py_compile (+ an optional check command),
commits to a branch, and opens a PR (or, with no remote/gh in the container, leaves the branch +
prints the push/PR commands). The PR is the human-approval gate — this DAG NEVER merges and NEVER
edits main. Governance mirrors the weekly model loop (agentic_weekly_dag.py): propose, human approves.

Runtime: the airflow image bakes anthropic; auth + model come from the host env passed through in
docker-compose (ANTHROPIC_AUTH_TOKEN + ANTHROPIC_BASE_URL, or ANTHROPIC_API_KEY; AGENTIC_MODEL).
The anthropic import (inside run_code_agent) and the airflow import (module scope) are guarded so
this file imports / py_compiles in a plain .venv.
"""
from __future__ import annotations

import os
import subprocess
import sys

DAG_ID = "hotel_conversion_code_agent_weekly"

_HERE = os.path.dirname(os.path.abspath(__file__))
_AGENTIC_DIR = os.path.abspath(os.path.join(_HERE, os.pardir))
_REPO_ROOT = os.path.abspath(os.path.join(_AGENTIC_DIR, os.pardir))
for _p in (_REPO_ROOT, _AGENTIC_DIR, os.path.join(_AGENTIC_DIR, "code_loop")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

# A conservative default: a small, safe, self-contained improvement. Open-ended is acceptable here
# ONLY because the output is a PR gated on human review — nothing merges automatically.
_DEFAULT_TASK = (
    "Find ONE small, safe, self-contained improvement within the editable scope — e.g. a missing "
    "docstring, a clearer error message, input validation, or a minor readability fix — and "
    "implement just that. Do not refactor unrelated code."
)


def run_code_agent_task(**context) -> dict:
    """Airflow PythonOperator callable. Runs the sandboxed code agent for a task (conf-overridable).
    Imports the agent lazily so parsing this file doesn't require anthropic."""
    conf = (context.get("dag_run").conf if context.get("dag_run") else None) or {}
    params = context.get("params") or {}
    task = conf.get("task", params.get("task", _DEFAULT_TASK))
    check_command = conf.get("check_command", params.get("check_command"))

    # In-container the mounted repo is owned by the host user while Airflow runs as root, which
    # trips git's "dubious ownership" guard. Mark it safe (container-local, ephemeral). Harmless
    # if it's already trusted. Best-effort — never fail the task on this.
    try:
        subprocess.run(["git", "config", "--global", "--add", "safe.directory", _REPO_ROOT],
                       check=False, capture_output=True)
    except Exception:
        pass

    import agent  # code_loop/agent.py (on sys.path); pulls anthropic only when the task runs

    summary = agent.run_code_agent(task, check_command=check_command)
    pr = summary.get("pr") or {}
    if pr.get("opened"):
        print(f"[code-weekly] PR opened: {pr.get('url')}")
    elif summary.get("submitted"):
        print(f"[code-weekly] change committed to branch '{summary.get('branch')}' "
              f"(commit {summary.get('commit')}) — open the PR: {pr.get('next_steps')}")
    else:
        print(f"[code-weekly] no change proposed: {summary.get('note', summary.get('stop_reason'))}")
    return summary


def _build_dag():
    try:
        from airflow import DAG
        from airflow.operators.python import PythonOperator
    except ImportError:
        return None

    import pendulum

    with DAG(
        dag_id=DAG_ID,
        schedule="@weekly",  # proactive weekly code improvement (PR for human review)
        start_date=pendulum.datetime(2024, 1, 1, tz="UTC"),
        catchup=False,
        max_active_runs=1,  # one code change in flight at a time
        params={"task": _DEFAULT_TASK, "check_command": None},
        tags=["hotel-conversion", "agentic", "deliverable-4", "weekly", "code"],
    ) as dag:
        PythonOperator(
            task_id="weekly_code_agent",
            python_callable=run_code_agent_task,
        )
    return dag


dag = _build_dag()
