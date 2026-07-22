"""Airflow DAGS_FOLDER shim.

Loads the REAL weekly code-improvement DAG from the repo mounted at /opt/project, importing it from
its own directory so its __file__-relative path logic (resolving agentic/code_loop/*) stays correct.
The DagBag picks up the `code_weekly_dag` DAG object pulled into this module's namespace.

Runtime: the airflow image bakes anthropic; auth + model come from the host env via docker-compose.
The agent runs in a git worktree under /opt/project (mounted rw); with no gh/remote in the container
it commits a branch and prints the push/PR commands (a human opens the PR — the approval gate).
"""
import sys

_CODE_DAGS = "/opt/project/agentic/dags"
if _CODE_DAGS not in sys.path:
    sys.path.insert(0, _CODE_DAGS)

from code_weekly_dag import dag as code_weekly_dag  # noqa: F401,E402
