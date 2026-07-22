"""Airflow DAGS_FOLDER shim.

Loads the REAL retraining DAG from the repo mounted at /opt/project, importing it from its
own directory so its __file__-relative path logic (resolving orchestration/retrain.py, the repo
root, serving/registry_utils.py, serving/model_sync/sync.py) stays correct. The DagBag picks up
the `retraining_dag` DAG object pulled into this module's namespace.
"""
import sys

_ORCH_DAGS = "/opt/project/orchestration/dags"
if _ORCH_DAGS not in sys.path:
    sys.path.insert(0, _ORCH_DAGS)

from retraining_dag import dag as retraining_dag  # noqa: F401,E402
