# Airflow image for the retraining DAG (#3). Adds the ML deps retrain.py needs so the DAG's
# PythonOperator tasks can run assemble_window/train/package/gate/promote IN-PROCESS.
# Local-demo only: pinned to match the serving stack (mlflow 2.14.1).
FROM apache/airflow:2.9.3-python3.11

# git is required by the agentic CODE loop (#4): it creates a worktree + commits a branch. The slim
# airflow base image doesn't ship it. Install as root, then drop back to the airflow user.
USER root
RUN apt-get update \
    && apt-get install -y --no-install-recommends git \
    && rm -rf /var/lib/apt/lists/*
USER airflow

# Install the deliverable ML deps on top of Airflow's pinned stack. Kept minimal to limit
# resolver conflicts; onnx/onnxruntime/skl2onnx are self-contained.
RUN pip install --no-cache-dir \
    "mlflow==2.14.1" \
    "scikit-learn>=1.4,<1.6" \
    "skl2onnx>=1.16" \
    "onnx>=1.16" \
    "onnxruntime>=1.18" \
    "pandas>=2.0" \
    "requests>=2.31"

# Postgres driver + provider for the LocalExecutor/Postgres metadata backend (separate layer so
# the ML-deps layer above stays cached). The base image usually ships these, but pin to be safe.
RUN pip install --no-cache-dir "psycopg2-binary>=2.9" "apache-airflow-providers-postgres"

# Deliverable #4 (agentic loop) runtime deps, so the weekly agentic DAG's task can run the
# LLM-driven search + Optuna tuning in-process. Separate layer to keep the caches above warm.
RUN pip install --no-cache-dir "anthropic>=0.40" "optuna>=3.6"
