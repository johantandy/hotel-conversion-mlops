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
| **A/B** — champion/challenger split, SRM guardrail, per-variant metrics + significance tests (conversion z-test, log-loss t-test/bootstrap CI) → verdict → MLflow | ✅ verified live | `serving/gateway/`, `monitoring/ab_analysis.py` |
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
- **Python 3.11** on the host (for the seed / drift-sim / A/B scripts). **[uv](https://github.com/astral-sh/uv)**
  is optional — `make venv` uses it when present (much faster), else falls back to `python -m venv` + pip.
- **GNU make** (drives the whole demo; `make help` lists targets).
- Apple Silicon: `docker-compose.yml` pins platforms for you (native arm64 for mlflow/gateway/
  model-sync/airflow; Triton runs amd64 under emulation).

## Quickstart (from a clean checkout)

Everything is driven by the repo-root **`Makefile`** — run **`make help`** to list every target. Three
phases get you to a live prediction:

```bash
make venv        # Phase 1 — create .venv + install host deps (uses uv if present, else pip)
make up          # Phase 2 — build + start the stack (mlflow, triton, gateway, model-sync, airflow);
                 #           waits until MLflow (:5000) + Triton (:8000) are healthy
make bootstrap   # Phase 3 — seed model_v0 -> ONNX (parity-checked) -> @champion, load into Triton,
                 #           and fire a sample /predict
#  -> {"proba":...,"model_version":"1","variant":"champion"}
```

One-shot equivalent: **`make quickstart`** (venv → up → seed → reconcile → predict).

### Daily drift simulation (Deliverable #2)
```bash
make drift-sim   # replays days 1..60; per-day log-loss + rolling-7 avg; on a drift edge it retrains
                 # inline (gate on D-1) and logs the series to MLflow (experiment production-monitoring)
```

### A/B test with significance (Deliverable #1)
```bash
make ab-demo     # one-shot: register a different-algo (HistGB) challenger -> @challenger, load it,
                 # split 50/50, replay a day of traffic, then MEASURE (per-variant + significance)
```
Or step-by-step, with knobs:
```bash
make challenger                # train + register @challenger (HistGB), load into Triton
make split PCT=50              # set the gateway traffic split
make ab-traffic FROM=43 TO=47  # replay days 43..47 through /predict (dual-variant prediction logs)
make ab FROM=43 TO=47 METRIC=conversion   # pooled analysis: SRM guardrail + conversion z-test +
                                          # log-loss t-test/bootstrap CI -> WINS/LOSES/INCONCLUSIVE
```
Single day: `make ab DAY=45` (default `METRIC=log_loss`). Results log to MLflow experiment
`ab-experiments`.

### Promote / rollback (Deliverable #1)
```bash
make promote      # @champion -> challenger version (fail-closed Triton reload)
make rollback     # @champion -> prior version
make split PCT=0  # instant kill-switch: drain challenger traffic, no registry change
```

### Retraining via Airflow (Deliverable #3)
```bash
make airflow      # wait for the UI, unpause both DAGs, print URL + creds
```
Airflow UI at **http://localhost:8081** (`admin` / `admin`). Two DAGs:
- `hotel_conversion_drift_monitor` — daily drift check; on a drift edge it **triggers** the retrainer.
- `hotel_conversion_retraining` — `assemble_window(≤D-2) → train → gate(D-1) → promote`.
Trigger with config (required): **Trigger DAG w/ config** → `{"eval_day": 32}`.

### Teardown
```bash
make down         # stop the stack (keep data volumes)
make down-clean   # stop + WIPE volumes (fresh MLflow/registry)
```

## Repo layout
```
Makefile            # one entry point for the whole demo (make help)
serving/            # #1 gateway (Go), triton config, model-sync (MLflow<->Triton), seed_registry,
                    #    registry_utils (shared ONNX convert/parity/register), docker-compose, airflow/
monitoring/         # #2 drift_monitor + run_simulation + ab_analysis + replay_traffic + drift DAG
orchestration/      # #3 retrain.py (window/train/gate/promote) + register_challenger + retraining DAG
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
