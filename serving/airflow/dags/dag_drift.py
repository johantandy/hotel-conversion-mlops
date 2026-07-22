"""Airflow DAGS_FOLDER shim for the drift-monitor DAG.

Loads the real monitoring/dags/drift_monitor_dag.py from the repo mounted at /opt/project,
importing it from its own directory so its __file__-relative path logic (resolving
monitoring/drift_monitor.py, serving/, orchestration/) stays correct. The DagBag picks up the
`drift_dag` DAG object pulled into this module's namespace.
"""
import sys

_MON_DAGS = "/opt/project/monitoring/dags"
if _MON_DAGS not in sys.path:
    sys.path.insert(0, _MON_DAGS)

from drift_monitor_dag import dag as drift_dag  # noqa: F401,E402
