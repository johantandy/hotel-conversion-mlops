"""Airflow DAGS_FOLDER shim.

Loads the REAL gate-FAIL-branch agentic DAG (hotel_conversion_agentic) from the repo mounted at
/opt/project, importing it from its own directory so its __file__-relative path logic stays correct.
This is the escalation target the #3 retraining DAG triggers via TriggerDagRunOperator on a gate
FAIL — without this shim Airflow raises DagNotFound when the retrainer escalates.

Runtime deps (anthropic) + auth env are the same as the weekly agentic DAGs (baked into the airflow
image; env passed through in docker-compose). Guarded imports keep this file parse-safe.
"""
import sys

_AGENTIC_DAGS = "/opt/project/agentic/dags"
if _AGENTIC_DAGS not in sys.path:
    sys.path.insert(0, _AGENTIC_DAGS)

from agentic_dag import dag as agentic_dag  # noqa: F401,E402
