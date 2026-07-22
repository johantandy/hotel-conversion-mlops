# Hotel-Conversion Model — Serving + Drift + Retraining + A/B

Productionizes the given hotel-search conversion model (`model_v0.pkl`) into a closed-loop MLOps
pipeline: **serve → log predictions + delayed labels → detect drift → retrain on recent data →
gate on held-out data → promote the winner → monitor against its new baseline.** A/B testing,
promote/rollback, and a daily drift simulation are all included and verified end-to-end on Docker.

> The original take-home prompt is preserved in **[TASK.md](TASK.md)**.
> The overview — system diagram + a brief of every component — is in **[WRITE-UP-v2.md](WRITE-UP-v2.md)**.
> Frozen interface specs: **[CONTRACTS.md](CONTRACTS.md)** / **[DOWNSTREAM_CONTRACTS.md](DOWNSTREAM_CONTRACTS.md)**.
> Superseded drafts + per-deliverable design docs are in **[archive/](archive/)**.

## What's here

| Deliverable | Status | Where |
|---|---|---|
| **Serving** — Go gateway → Triton (ONNX), MLflow registry (aliases), DIY model-sync | ✅ verified live | `serving/` |
| **A/B** — champion/challenger split, SRM guardrail, per-variant log-loss → MLflow | ✅ verified live | `serving/gateway/`, `monitoring/ab_analysis.py` |
| **Promote / rollback** — alias moves + Triton reload, fail-closed | ✅ verified live | `serving/model_sync/` |
| **Drift simulation** — daily `compute_loss` + `check_drift`, edge-triggered event | ✅ verified live | `monitoring/` |
| **Retraining orchestration** — window ≤D-2 → gate on D-1 → promote; Airflow DAGs | ✅ verified live | `orchestration/`, `serving/airflow/` |
| **Agentic self-improvement loop** | ⏸ **parked** — built + reviewed + compiles, **not run live** (needs `ANTHROPIC_API_KEY`) | `agentic/`, `archive/AUTONOMOUS_LOOP.md` |

## Architecture (one paragraph)
A **Go gateway** (`:8080`) is the low-latency front door — validation, deterministic A/B split,
prediction logging, admin endpoints. It does **not** run inference: models are converted to **ONNX**
at registration and served by **Triton** (`:8000`). **MLflow** (`:5000`) is the registry (champion =
`@champion` alias, challenger = `@challenger`) + metric store. A **DIY model-sync** service bridges
MLflow → Triton (load/verify/repoint, fail-closed). **Airflow** runs the daily **drift DAG** (which
triggers the **retraining DAG** on a drift edge). Full picture: [WRITE-UP-v2.md](WRITE-UP-v2.md).

## Prerequisites
- **Docker** (Docker Desktop / Rancher Desktop) running. First run pulls the multi-GB Triton image;
  give the VM ≥ 4 CPU / 8 GB.
- **Python 3.11** on the host (for the seed / drift-sim / A/B scripts).
- Apple Silicon: `docker-compose.yml` pins platforms for you (native arm64 for mlflow/gateway/
  model-sync/airflow; Triton runs amd64 under emulation).

## Quickstart (from a clean checkout)

```bash
# 0) host venv for the one-shot scripts
python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements-dev.txt

# 1) bring up the stack (mlflow, triton, gateway, model-sync, + airflow)
docker compose -f serving/docker-compose.yml up -d --build
curl -sf localhost:5000/health && curl -sf localhost:8000/v2/health/ready   # both ready

# 2) seed the baseline model: model_v0.pkl -> ONNX (parity-checked) -> register v1, alias @champion
MLFLOW_TRACKING_URI=http://localhost:5000 python serving/seed_registry.py
docker compose -f serving/docker-compose.yml exec model-sync python sync.py reconcile  # load @champion into Triton

# 3) predict
curl -s -X POST localhost:8080/predict -H 'Content-Type: application/json' -d '{
  "search_id":"P0010000","price_ratio":0.80,"lead_time_days":19,"star_rating":4,
  "promo_flag":0,"day_of_week":4,"device":"mobile","market":"ID"}'
#  -> {"proba":...,"model_version":"1","variant":"champion"}
```

### Daily drift simulation (Deliverable #2)
```bash
MLFLOW_TRACKING_URI=http://localhost:5000 python monitoring/run_simulation.py
#  replays days 1..60; per-day log-loss + rolling avg; drift flag first fires ~day 31.
#  (Or run one day at a time via the drift DAG — see below.)
```

### A/B test (Deliverable #1) + measurement
```bash
TOKEN=local-dev-admin-token; AUTH=(-H "Authorization: Bearer $TOKEN")
# register a challenger (@challenger), load it, split traffic:
MLFLOW_TRACKING_URI=http://localhost:5000 python serving/seed_registry.py --alias challenger
docker compose -f serving/docker-compose.yml exec model-sync python sync.py reconcile
curl -s "${AUTH[@]}" -X POST localhost:8080/admin/split -d '{"challenger_pct":50}'
# route a labeled day through the split, then compare per-variant log-loss + SRM (-> MLflow):
python monitoring/ab_analysis.py --day 45
```

### Promote / rollback (Deliverable #1)
```bash
curl -s "${AUTH[@]}" -X POST localhost:8080/admin/promote     # @champion -> challenger version
curl -s "${AUTH[@]}" -X POST localhost:8080/admin/rollback    # @champion -> prior version
curl -s "${AUTH[@]}" -X POST localhost:8080/admin/split -d '{"challenger_pct":0}'  # instant kill-switch
```

### Retraining via Airflow (Deliverable #3)
Airflow UI at **http://localhost:8081** (`admin` / `admin`). Two DAGs:
- `hotel_conversion_drift_monitor` — daily drift check; on a drift edge it **triggers** the retrainer.
- `hotel_conversion_retraining` — `assemble_window(≤D-2) → train → gate(D-1) → promote`.
Trigger with config (required): **Trigger DAG w/ config** → `{"eval_day": 32}`.

### Teardown
```bash
docker compose -f serving/docker-compose.yml down          # keep data volumes
docker compose -f serving/docker-compose.yml down -v       # wipe MLflow/registry too
```

## Repo layout
```
serving/            # #1 gateway (Go), triton config, model-sync (MLflow<->Triton), seed_registry,
                    #    registry_utils (shared ONNX convert/parity/register), docker-compose, airflow/
monitoring/         # #2 drift_monitor + run_simulation + ab_analysis + drift DAG
orchestration/      # #3 retrain.py (window/train/gate/promote) + retraining DAG
agentic/            # #4 agentic loop (PARKED — built, not run; see archive/AUTONOMOUS_LOOP.md)
docs/img/           # rendered system diagram (png + svg)
archive/            # superseded drafts (WRITE-UP v1, SYSTEM_DIAGRAM) + per-deliverable design docs
train.py, helper_functions.py, model_v0.pkl, candidate_data/   # given
*.md                # WRITE-UP-v2 (overview), CONTRACTS + DOWNSTREAM_CONTRACTS (interfaces), TASK
```

## Docs
- **[WRITE-UP-v2.md](WRITE-UP-v2.md)** — the overview: system diagram + a brief of every component.
- **[CONTRACTS.md](CONTRACTS.md)** / **[DOWNSTREAM_CONTRACTS.md](DOWNSTREAM_CONTRACTS.md)** — frozen interfaces.
- **[archive/](archive/)** — superseded WRITE-UP v1 + SYSTEM_DIAGRAM, and the per-deliverable design docs
  (`SERVING_PLAN`, `DRIFT_PLAN`, `ORCHESTRATION_PLAN`, `AGENTIC_PLAN`, `AUTONOMOUS_LOOP`).

## Notes
- The **agentic loop is parked**: fully implemented and code-reviewed, but not run live (it needs
  `ANTHROPIC_API_KEY` + `pip install anthropic optuna`). Its deterministic half (train/gate/promote)
  is the same code the retraining + A/B paths exercise. Design: [archive/AUTONOMOUS_LOOP.md](archive/AUTONOMOUS_LOOP.md).
- The registry uses **aliases** (`@champion`/`@challenger`), not the deprecated MLflow Stages.
