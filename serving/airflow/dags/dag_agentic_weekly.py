"""Airflow DAGS_FOLDER shim.

Loads the REAL weekly agentic DAG from the repo mounted at /opt/project, importing it from its own
directory so its __file__-relative path logic (resolving agentic/agent.py, orchestration/retrain.py,
the repo root) stays correct. The DagBag picks up the `agentic_weekly_dag` DAG object pulled into
this module's namespace.

Runtime deps: the airflow image bakes anthropic + optuna; the LiteLLM/Anthropic auth + model
aliases come from the host env via docker-compose (see x-airflow-common). If they're unset, the
weekly task raises a clear auth error when it runs (parsing this file stays safe).
"""
import sys

_AGENTIC_DAGS = "/opt/project/agentic/dags"
if _AGENTIC_DAGS not in sys.path:
    sys.path.insert(0, _AGENTIC_DAGS)

from agentic_weekly_dag import dag as agentic_weekly_dag  # noqa: F401,E402
