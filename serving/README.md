# serving/ — Model-Serving Layer (Deliverable #1)

Production-shaped serving for the hotel-conversion model. Design: `../archive/SERVING_PLAN.md`.
**Frozen interfaces: `../CONTRACTS.md` (single source of truth).** System picture:
`../WRITE-UP-v2.md`.

> Integrated. All four components build/compile clean (`docker compose config`,
> `python -m py_compile`, `go build ./...` all pass). The runbook below is a real
> from-clean-checkout sequence. Runtime verification still requires the Docker daemon up
> (see the runtime checklist at the end).

## Components

| Dir / file           | What it is                                                             |
|----------------------|-----------------------------------------------------------------------|
| `gateway/`           | Go (stdlib `net/http` only) public API: predict, A/B split, logging, admin. |
| `model_sync/`        | Python MLflow↔Triton bridge (mlflow + requests + stdlib; no tritonclient). |
| `triton/model_repository/` | Triton repo: `hotel_conversion_champion/`, `hotel_conversion_challenger/` (`config.pbtxt` + version dirs). |
| `seed_registry.py`   | `model_v0.pkl` → ONNX → parity-check → register `hotel-conversion` v0 → Production. |
| `docker-compose.yml` | Wires mlflow + triton + api-gateway + model-sync (ports/volumes/env/network). |

## Ports

mlflow `5000` · triton `8000` (HTTP) / `8002` (metrics) · gateway `8080` · model-sync
`9000` (internal). See `../CONTRACTS.md §8`.

## Run from a clean checkout

All commands are run from the **repo root** unless noted. `$` prompts omitted.

### 0. Prereqs — bring up the container runtime

```bash
# Rancher Desktop: launch the app and wait until the whale/k8s icon shows "running";
# ensure the "dockerd (moby)" container engine is selected (Preferences -> Container Engine).
# (Docker Desktop is equivalent — just start the app.)
# Verify the daemon is actually up before continuing:
docker info >/dev/null && echo "daemon up"

# Python 3.11 on the host for the one-shot seed step (§1/§3.1 import train.py).
python3 --version    # 3.11.x
```

Triton's first pull (`nvcr.io/nvidia/tritonserver:24.05-py3`, multi-GB) can take a while.

**Apple Silicon / arm64 hosts:** `docker-compose.yml` pins platforms explicitly — mlflow,
api-gateway, and model-sync run **native arm64** (the amd64 MLflow image segfaults under
QEMU; the Go toolchain crashes cross-building under emulation), while Triton runs **amd64**
under emulation (no arm64 image is published). This mixed-arch setup is fine — the services
talk over HTTP. A `volume-init` one-shot container chowns the named volumes so the non-root
app containers can write; it runs automatically before them.

### 1. Build + start the stack

```bash
docker compose -f serving/docker-compose.yml up -d --build
# Wait for the two upstreams to be healthy:
curl -sf localhost:5000/health                                   # mlflow -> "OK"
curl -sf localhost:8000/v2/health/ready                          # triton server ready (200)
# Triton starts with NO models loaded (--model-control-mode=explicit); that is expected.
```

### 2. Seed v0 into the MLflow registry (host, one-shot)

Converts `model_v0.pkl` -> ONNX, runs the parity gate (§1.4), logs `baseline_loss` +
`onnx_parity_max_abs_diff`, registers `hotel-conversion`, and transitions the new version
to **Production**. Run from the repo root so `train.py`/`helper_functions.py` import.

```bash
python3 -m venv .venv && source .venv/bin/activate      # isolate host deps
pip install -r serving/model_sync/requirements.txt      # pins mlflow<3 to match the 2.14.1 server
MLFLOW_TRACKING_URI=http://localhost:5000 python serving/seed_registry.py
# -> registers hotel-conversion version 1 (MLflow versions start at 1), aliased @champion.
# NOTE: the MLflow *client* must match the server major version (2.x here); an unpinned
# `pip install mlflow` pulls 3.x and fails with a 404 on /api/2.0/mlflow/logged-models.
```

### 3. Load the champion into Triton (model-sync reconcile)

`seed_registry.py` only writes MLflow — it does **not** touch Triton. model-sync is the
only writer of the Triton repo, and its port `9000` is intentionally not published, so
trigger the reconcile *inside* the model-sync container (it shares the `model_repository`
volume Triton reads and has `MLFLOW_TRACKING_URI=http://mlflow:5000`):

```bash
docker compose -f serving/docker-compose.yml exec model-sync python sync.py reconcile
# Projects the @champion version -> hotel_conversion_champion/<version>/model.onnx, POSTs Triton
# /v2/repository/models/hotel_conversion_champion/load, verifies READY (fail-closed).
# (@challenger is reconciled too, once a @challenger version exists — see §6.)
```

### 4. Readiness

```bash
curl -s localhost:8080/healthz                                    # {"status":"ok"}
curl -s localhost:8080/readyz                                     # {"status":"ready"} once champion READY
curl -s localhost:8000/v2/models/hotel_conversion_champion/ready  # Triton 200
```

### 5. Predict — real row from `candidate_data/production_stream/day_001.csv`

First data row (`day=1`): `P0010000,0.8003105764098412,19,4,0,mobile,ID,4`. Send only the
7 features + `search_id` (drop `day`/`converted`):

```bash
curl -s -X POST localhost:8080/predict -H 'Content-Type: application/json' -d '{
  "search_id":"P0010000",
  "price_ratio":0.8003105764098412,
  "lead_time_days":19,
  "star_rating":4,
  "promo_flag":0,
  "day_of_week":4,
  "device":"mobile",
  "market":"ID"}'
#    -> {"proba":<0..1>,"model_version":"1","variant":"champion"}
#    (DEFAULT_CHALLENGER_PCT=0 => always champion.)

# 400 path — drop a required field (never reaches Triton):
curl -s -o /dev/null -w '%{http_code}\n' -X POST localhost:8080/predict \
  -H 'Content-Type: application/json' \
  -d '{"search_id":"P0010000","price_ratio":0.8,"lead_time_days":19,"star_rating":4,"promo_flag":0,"day_of_week":4,"device":"mobile"}'
#    -> 400   (missing "market")
```

### 5b. Prediction log (shared `prediction_logs` volume, §7)

```bash
docker compose -f serving/docker-compose.yml exec api-gateway \
  tail -n1 /var/log/predictions/predictions.jsonl
```

### 6. Exercise /admin

All `/admin/*` endpoints require a bearer token — `ADMIN_TOKEN` (compose default
`local-dev-admin-token`; empty => admin disabled with 503). Without a valid token you get 401.

```bash
TOKEN=local-dev-admin-token   # matches docker-compose.yml ADMIN_TOKEN default
AUTH=(-H "Authorization: Bearer $TOKEN")
```

`/admin/split` is pure gateway state and works with only a champion loaded:

```bash
curl -s "${AUTH[@]}" -X POST localhost:8080/admin/split -d '{"challenger_pct":50}'   # -> {"challenger_pct":50}
curl -s "${AUTH[@]}" -X POST localhost:8080/admin/split -d '{"challenger_pct":150}'  # -> 400 (out of range)
curl -s               -X POST localhost:8080/admin/split -d '{"challenger_pct":50}'  # -> 401 (no token)
# With pct=50, fire ~100 predicts with varied search_id -> ~50/50 champion/challenger in the
# log; a fixed search_id always resolves to the same variant (FNV-1a determinism, §4.7).
curl -s "${AUTH[@]}" -X POST localhost:8080/admin/split -d '{"challenger_pct":0}'    # instant challenger drain (lever-1 rollback)
```

`/admin/promote` and `/admin/rollback` need a `@challenger` version to exist. Register a second
version aliased `@challenger`, load it, then promote/rollback. (The registry uses **aliases**
`@champion`/`@challenger` — MLflow Stages are deprecated; "archived" = a version with no alias.)

```bash
# Register a 2nd version aliased @challenger (setting the alias doesn't touch @champion):
MLFLOW_TRACKING_URI=http://localhost:5000 python serving/seed_registry.py --alias challenger
docker compose -f serving/docker-compose.yml exec model-sync python sync.py reconcile   # loads challenger
curl -s localhost:8000/v2/models/hotel_conversion_challenger/ready                       # Triton 200

curl -s "${AUTH[@]}" -X POST localhost:8080/admin/promote    # @champion moves to the challenger version
#    -> {"status":"promoted","champion_version":"2"}
curl -s "${AUTH[@]}" -X POST localhost:8080/admin/rollback   # @champion moves back to a prior version
#    -> {"status":"rolled_back","champion_version":"1"}
```

### 7. Tear down

```bash
docker compose -f serving/docker-compose.yml down          # keep volumes
docker compose -f serving/docker-compose.yml down -v       # also drop model_repository/prediction_logs/mlruns
```

## Runtime verification checklist (needs the Docker daemon UP)

Static checks (compose schema, `py_compile`, `go build`) all pass with the daemon down.
Everything below is unverified until the daemon is up and the stack is running:

- [ ] Images pull/build: mlflow `v2.14.1`, Triton `24.05-py3`, gateway + model-sync Dockerfiles.
- [ ] mlflow `:5000/health` and Triton `:8000/v2/health/ready` return 200.
- [ ] `seed_registry.py` runs end-to-end: skl2onnx conversion, parity `<= 1e-5` gate,
      MLflow register + alias @champion (host can reach `localhost:5000`).
- [ ] `model-sync reconcile` downloads `onnx/model.onnx`, writes the version dir, loads
      champion, and Triton reports it READY (the fail-closed load->verify->repoint path).
- [ ] `/readyz` flips to `ready`; `/predict` returns a real `proba` with `model_version:"1"`.
- [ ] Bad `/predict` body returns 400 without reaching Triton; challenger-down fallback path.
- [ ] Prediction-log JSONL line matches the §7 schema on the shared volume.
- [ ] A/B split distribution (~50/50) and determinism of a fixed `search_id`.
- [ ] `/admin/promote` and `/admin/rollback` move MLflow stages and re-point Triton.
- [ ] `/admin/promote|/rollback` round-trip completes within the gateway's HTTP client
      timeout (see note in the conformance section — model-sync readiness budget is 30s but
      the gateway's shared client times out at 5s).

## Contract cross-check (do not drift)

- ONNX inputs: `price_ratio, lead_time_days, star_rating, promo_flag, day_of_week` (FP32
  `[None,1]`), `device, market` (STRING `[None,1]`). Outputs: `label`, `probabilities`;
  served `proba = probabilities[:,1]`.
- Triton models `hotel_conversion_champion` / `hotel_conversion_challenger`,
  `platform: onnxruntime_onnx`, `--model-control-mode=explicit`.
- Gateway↔Triton: KServe v2 REST `POST /v2/models/{name}/infer`.
- model-sync↔Triton: `POST /v2/repository/models/{name}/load|unload`.

Any change to names/shapes/ports/payloads must land in `../CONTRACTS.md` first.
