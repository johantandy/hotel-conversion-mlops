# CONTRACTS.md — Frozen Interfaces for the Model-Serving Skeleton

**Status: FROZEN. This file is the single source of truth.**
Every component (`seed_registry.py`, `serving/model_sync/`, `serving/triton/`,
`serving/gateway/`, `docker-compose.yml`) MUST conform to the names, shapes, types,
paths, ports, and payloads specified here. If an interface needs to change, change it
here first, then update the components — never the other way around.

Design rationale lives in `archive/SERVING_PLAN.md`. Where the plan's prose and this file
disagree on a mechanism, **this file wins** (notably: Gateway↔Triton is **KServe v2 over
REST/JSON**, not gRPC, and the Go gateway uses **stdlib `net/http` only**).

The feature schema is fixed and taken verbatim from `train.py`:

```
NUMERIC     = ["price_ratio", "lead_time_days", "star_rating", "promo_flag", "day_of_week"]
CATEGORICAL = ["device", "market"]
TARGET      = "converted"          # label; not an input at serve time
# request-only identifier, not a model feature:
search_id
```

The trained pipeline (`model_v0.pkl`) is a sklearn `Pipeline`:
`ColumnTransformer(OneHotEncoder(handle_unknown="ignore") on [device, market],
remainder="passthrough" for the 5 numerics) -> LogisticRegression`.

---

## 1. sklearn → ONNX conversion contract (`seed_registry.py`)

Conversion uses `skl2onnx.convert_sklearn`. The converter is called with **one named
input per feature column** (NOT a single N-column tensor). This makes every column a
first-class, individually-typed ONNX input and matches how the gateway builds tensors and
how Triton declares them.

### 1.1 `initial_types` (exact, ordered)

```python
from skl2onnx.common.data_types import FloatTensorType, StringTensorType

initial_types = [
    ("price_ratio",    FloatTensorType([None, 1])),
    ("lead_time_days", FloatTensorType([None, 1])),
    ("star_rating",    FloatTensorType([None, 1])),
    ("promo_flag",     FloatTensorType([None, 1])),
    ("day_of_week",    FloatTensorType([None, 1])),
    ("device",         StringTensorType([None, 1])),
    ("market",         StringTensorType([None, 1])),
]
```

- The 5 numerics → `FloatTensorType([None, 1])` (FP32). `None` = dynamic batch.
- `device`, `market` → `StringTensorType([None, 1])`.
- **Exact input names (frozen):** `price_ratio`, `lead_time_days`, `star_rating`,
  `promo_flag`, `day_of_week`, `device`, `market`.

### 1.2 Conversion options and output names

ZipMap MUST be disabled so the probability output is a plain float tensor (Triton cannot
serve a ZipMap sequence-of-maps output). The two graph outputs MUST be renamed to the
exact names below.

```python
from skl2onnx import convert_sklearn

onx = convert_sklearn(
    model,
    initial_types=initial_types,
    options={id(model): {"zipmap": False}},   # probabilities -> [N,2] float tensor
    target_opset=17,
)
# Rename the two graph outputs to the FROZEN names:
#   onx.graph.output[0].name -> "label"
#   onx.graph.output[1].name -> "probabilities"
```

### 1.3 Exact output signature (frozen)

| Order | Output name     | ONNX type      | Shape      | Meaning                                   |
|-------|-----------------|----------------|------------|-------------------------------------------|
| 0     | `label`         | INT64 tensor   | `[N]`      | argmax class (0/1); informational         |
| 1     | `probabilities` | FLOAT tensor   | `[N, 2]`   | `[:,0]=P(converted=0)`, `[:,1]=P(1)`      |

**`proba` served to clients = `probabilities[:, 1]`** (probability of `converted=1`).

### 1.4 Parity check (registration gate)

`seed_registry.py` MUST run the ONNX model (onnxruntime) and sklearn `predict_proba` on
the same holdout rows and assert:

```
onnx_parity_max_abs_diff = max(abs(sklearn_proba[:,1] - onnx_proba[:,1]))  <=  1e-5
```

This value is logged to MLflow (§3). Conversion FAILS CLOSED if the tolerance is exceeded.

### 1.5 Artifact

The converted model is written as **`model.onnx`** and logged to MLflow as artifact path
`onnx/model.onnx` (see §3). Triton file name on disk is always `model.onnx` (§2).

---

## 2. Triton model repository (`serving/triton/model_repository/`)

Triton runs with **`--model-control-mode=explicit`** (no auto-load). Model files are
projected in by `model-sync` (§6), never committed.

### 2.1 Model names (frozen)

- `hotel_conversion_champion`  — serves the MLflow **Production** version.
- `hotel_conversion_challenger` — serves the MLflow **Staging** version.

The gateway addresses Triton **by model name only** (never by algorithm), so swapping the
underlying algorithm needs no gateway change.

### 2.2 Repository layout

```
serving/triton/model_repository/
  hotel_conversion_champion/
    config.pbtxt
    <version>/            # numbered dir, e.g. 1, 2, ...  (created by model-sync)
      model.onnx
  hotel_conversion_challenger/
    config.pbtxt
    <version>/
      model.onnx
```

- `<version>` is a monotonically increasing integer directory. The integer used is the
  **MLflow model-registry version number** for the version being projected (so Triton's
  version dir == MLflow version, making logs unambiguous).
- `platform: "onnxruntime_onnx"` for both models.

### 2.3 `config.pbtxt` (identical for both models except `name`)

```pbtxt
name: "hotel_conversion_champion"        # or "hotel_conversion_challenger"
platform: "onnxruntime_onnx"
max_batch_size: 0                        # batching disabled; shapes carry the batch dim
input [
  { name: "price_ratio",    data_type: TYPE_FP32,   dims: [ -1, 1 ] },
  { name: "lead_time_days", data_type: TYPE_FP32,   dims: [ -1, 1 ] },
  { name: "star_rating",    data_type: TYPE_FP32,   dims: [ -1, 1 ] },
  { name: "promo_flag",     data_type: TYPE_FP32,   dims: [ -1, 1 ] },
  { name: "day_of_week",    data_type: TYPE_FP32,   dims: [ -1, 1 ] },
  { name: "device",         data_type: TYPE_STRING, dims: [ -1, 1 ] },
  { name: "market",         data_type: TYPE_STRING, dims: [ -1, 1 ] }
]
output [
  { name: "label",         data_type: TYPE_INT64, dims: [ -1 ] },
  { name: "probabilities", data_type: TYPE_FP32,  dims: [ -1, 2 ] }
]
```

- Input names/types/dims MUST byte-match the ONNX signature from §1.
- `max_batch_size: 0` ⇒ `dims` include the full tensor shape (leading `-1` = dynamic
  batch), exactly matching `[None,1]` / `[None]` / `[None,2]`.
- `TYPE_STRING` accepts the KServe v2 `BYTES` datatype used on the wire (§5).

---

## 3. MLflow registry + tracking (`:5000`)

- **Registered model name (frozen):** `hotel-conversion`.
- **Stage → role mapping (frozen):**
  - `Production` → served as `hotel_conversion_champion`
  - `Staging`   → served as `hotel_conversion_challenger`
  - `Archived`  → retired; not served
- Backend: sqlite (`--backend-store-uri`) + `./mlruns` artifact volume.
- v0 is seeded from `model_v0.pkl` by `seed_registry.py` (convert → parity → register →
  transition to `Production`).

### 3.1 Per-version metadata (frozen keys)

Each registered version logs, into its backing MLflow run, these metrics/params/tags:

| Key                        | Kind   | Definition                                                                 |
|----------------------------|--------|----------------------------------------------------------------------------|
| `baseline_loss`            | metric | Holdout **log-loss** (binary cross-entropy) via `helper_functions.compute_loss` on the version's holdout slice. This is the drift monitor's reference baseline. |
| `onnx_parity_max_abs_diff` | metric | Max abs diff between sklearn and ONNX `predict_proba[:,1]` on the holdout (§1.4). Must be ≤ `1e-5`. |

Artifact: the ONNX model is logged at artifact path **`onnx/model.onnx`**. `model-sync`
downloads exactly this artifact.

---

## 4. Gateway HTTP API (`api-gateway`, Go stdlib `net/http`, `:8080`)

All request/response bodies are JSON (`Content-Type: application/json`). Field names are
frozen and case-sensitive.

### 4.1 `POST /predict`

Request (the 7 features + `search_id`; all fields required):

```json
{
  "search_id": "srch_abc123",
  "price_ratio": 0.83,
  "lead_time_days": 12,
  "star_rating": 4,
  "promo_flag": 1,
  "day_of_week": 3,
  "device": "mobile",
  "market": "SG"
}
```

- Numeric fields (`price_ratio`, `lead_time_days`, `star_rating`, `promo_flag`,
  `day_of_week`) are JSON numbers → sent to Triton as FP32.
- `device`, `market` are JSON strings.
- Any missing/extra/wrong-typed field ⇒ **HTTP 400**, request never reaches Triton.

Response (`200`):

```json
{ "proba": 0.137, "model_version": "1", "variant": "champion" }
```

| Field           | Type   | Meaning                                                        |
|-----------------|--------|---------------------------------------------------------------|
| `proba`         | number | `probabilities[:,1]` from Triton = P(converted=1)             |
| `model_version` | string | Triton `model_version` from the infer response (= MLflow ver) |
| `variant`       | string | `"champion"` or `"challenger"` (from §4.6)                    |

Errors: `400` invalid body; `503` if the routed Triton model is not READY;
`502` on Triton upstream error.

### 4.2 `GET /healthz` — liveness

`200 {"status":"ok"}` as long as the process is up. No dependency checks.

### 4.3 `GET /readyz` — readiness

`200 {"status":"ready"}` only when Triton reports `hotel_conversion_champion` READY
(via `GET /v2/models/hotel_conversion_champion/ready`); otherwise `503
{"status":"not_ready"}`.

### 4.4 `POST /admin/promote`

Body: `{}` (none required). Effect: Staging → Production (challenger becomes champion).
Delegates to model-sync `POST /promote` (§6). Returns `200 {"status":"promoted","champion_version":"<n>"}`.

### 4.5 `POST /admin/rollback`

Body: `{}`. Effect: transition the prior known-good version back to `Production`.
Delegates to model-sync `POST /rollback`. Returns
`200 {"status":"rolled_back","champion_version":"<n>"}`.

### 4.6 `POST /admin/split`

Body: `{ "challenger_pct": 50 }` — integer `0..100`. Sets the gateway-local traffic
split. Purely gateway state; no registry/Triton call. `challenger_pct:0` instantly drains
challenger traffic (lever 1 rollback). Returns `200 {"challenger_pct": 50}`.
Out-of-range ⇒ `400`.

### 4.7 `assignVariant` algorithm (frozen)

```
h = fnv32a(ASSIGN_SALT + ":" + search_id)      # 32-bit FNV-1a
variant = "challenger" if (h % 100) < challenger_pct else "champion"
```

- 32-bit **FNV-1a** over the ASCII bytes of `ASSIGN_SALT + ":" + search_id`.
- Deterministic: a given `search_id` (with fixed salt) always resolves to the same
  variant for a given `challenger_pct`.
- `challenger_pct == 0` ⇒ always champion; `== 100` ⇒ always challenger.
- Selected model name: `champion → hotel_conversion_champion`,
  `challenger → hotel_conversion_challenger`.

---

## 5. Gateway ↔ Triton protocol — KServe v2 Inference over REST/JSON

Transport: **REST/JSON only** (Go stdlib `net/http`; no `tritonclient`, no gRPC).

### 5.1 Infer request

`POST http://triton:8000/v2/models/{model_name}/infer`
where `{model_name}` ∈ {`hotel_conversion_champion`, `hotel_conversion_challenger`}.

```json
{
  "inputs": [
    { "name": "price_ratio",    "shape": [1,1], "datatype": "FP32",  "data": [0.83] },
    { "name": "lead_time_days", "shape": [1,1], "datatype": "FP32",  "data": [12] },
    { "name": "star_rating",    "shape": [1,1], "datatype": "FP32",  "data": [4] },
    { "name": "promo_flag",     "shape": [1,1], "datatype": "FP32",  "data": [1] },
    { "name": "day_of_week",    "shape": [1,1], "datatype": "FP32",  "data": [3] },
    { "name": "device",         "shape": [1,1], "datatype": "BYTES", "data": ["mobile"] },
    { "name": "market",         "shape": [1,1], "datatype": "BYTES", "data": ["SG"] }
  ],
  "outputs": [ { "name": "label" }, { "name": "probabilities" } ]
}
```

- One `inputs` entry per feature (names byte-match §1/§2). Numerics `datatype:"FP32"`;
  strings `datatype:"BYTES"` (KServe v2 wire name for Triton `TYPE_STRING`).
- `shape:[1,1]` (single request = batch of 1).

### 5.2 Infer response

```json
{
  "model_name": "hotel_conversion_champion",
  "model_version": "1",
  "outputs": [
    { "name": "label",         "shape": [1],   "datatype": "INT64", "data": [0] },
    { "name": "probabilities", "shape": [1,2], "datatype": "FP32",  "data": [0.863, 0.137] }
  ]
}
```

- Gateway reads `proba = probabilities.data[1]` and `model_version` from this response.

### 5.3 Triton readiness (used by `/readyz`)

`GET http://triton:8000/v2/models/hotel_conversion_champion/ready` → `200` when READY.

---

## 6. model-sync ↔ Triton + MLflow (`model-sync`, Python stdlib/requests + mlflow, `:9000`)

model-sync is the ONLY component that talks to the MLflow registry for stage transitions
and the ONLY writer of the Triton model repository. It uses `mlflow` + `requests`
(+ stdlib `http.server` for its own endpoints). **No `tritonclient`.**

### 6.1 model-sync HTTP endpoints (called by the gateway)

| Method + path       | Body                 | Effect                                                                 |
|---------------------|----------------------|------------------------------------------------------------------------|
| `POST /promote`     | `{}`                 | MLflow Staging→Production (old Production→Archived), then reconcile.    |
| `POST /rollback`    | `{}`                 | MLflow: prior known-good version→Production, then reconcile.            |
| `POST /reconcile`   | `{}`                 | Idempotent: make Triton match the registry (below). No stage change.   |
| `GET  /healthz`     | —                    | `200` liveness.                                                        |

### 6.2 Reconcile procedure (fail-closed, load-new → verify → repoint → unload-old)

For each role (champion←Production, challenger←Staging):
1. Read the current version for the stage from MLflow (`hotel-conversion`).
2. Download its `onnx/model.onnx` artifact.
3. Write it to `MODEL_REPOSITORY_PATH/<model_name>/<version>/model.onnx`.
4. `POST http://triton:8000/v2/repository/models/{model_name}/load`.
5. Verify `GET /v2/models/{model_name}/ready` == READY. If not, abort (fail closed) and
   leave the previously-serving version in place.
6. `POST http://triton:8000/v2/repository/models/{model_name}/unload` for the retired
   version dir if the model name previously pointed at a different version.

### 6.3 Triton model-control REST (frozen)

- `POST http://triton:8000/v2/repository/models/{model_name}/load`
- `POST http://triton:8000/v2/repository/models/{model_name}/unload`

Requires Triton `--model-control-mode=explicit`.

---

## 7. prediction_logs JSONL record schema

One JSON object per line, appended to the shared `prediction_logs` volume by the gateway
(one line per successful `/predict`). Frozen keys and order:

```json
{"ts":"2026-07-20T10:31:00Z","search_id":"srch_abc123","variant":"champion","model_version":"1","features":{"price_ratio":0.83,"lead_time_days":12,"star_rating":4,"promo_flag":1,"day_of_week":3,"device":"mobile","market":"SG"},"proba":0.137}
```

| Key             | Type    | Notes                                                            |
|-----------------|---------|------------------------------------------------------------------|
| `ts`            | string  | RFC3339 / ISO-8601 UTC timestamp of the request.                 |
| `search_id`     | string  | From the request.                                                |
| `variant`       | string  | `"champion"` or `"challenger"`.                                  |
| `model_version` | string  | Triton-reported version that produced the prediction.            |
| `features`      | object  | Exactly the 7 features (5 numerics + `device`,`market`).         |
| `proba`         | number  | Served P(converted=1).                                           |

This is the seam the drift job (deliverable #2) joins to delayed ground-truth labels on
`search_id`.

---

## 8. Ports, volumes, env vars

### 8.1 Ports (host:container, frozen)

| Service      | Port  | Purpose                                  |
|--------------|-------|------------------------------------------|
| mlflow       | 5000  | registry + tracking UI/REST              |
| triton       | 8000  | HTTP / KServe v2 inference + model-ctrl  |
| triton       | 8002  | Prometheus metrics                       |
| gateway      | 8080  | public predict + admin API               |
| model-sync   | 9000  | internal sync API (not published)        |

(Triton's gRPC `:8001` is intentionally unused — REST/JSON only per §5.)

### 8.2 Shared docker volumes (frozen names)

| Volume            | Mounted by                          | Contents                                    |
|-------------------|-------------------------------------|---------------------------------------------|
| `model_repository`| triton (ro), model-sync (rw)        | Triton model repo (§2)                       |
| `prediction_logs` | gateway (rw)                        | JSONL prediction logs (§7)                   |
| `mlruns`          | mlflow (rw), model-sync (ro)        | MLflow artifact store                        |

### 8.3 Environment variables per service (frozen names)

**gateway**
| Var                      | Example / default                     | Meaning                              |
|--------------------------|---------------------------------------|--------------------------------------|
| `GATEWAY_PORT`           | `8080`                                | listen port                          |
| `TRITON_URL`             | `http://triton:8000`                  | Triton HTTP base                     |
| `MODEL_SYNC_URL`         | `http://model-sync:9000`              | model-sync base for admin delegation |
| `CHAMPION_MODEL`         | `hotel_conversion_champion`           | Triton model name                    |
| `CHALLENGER_MODEL`       | `hotel_conversion_challenger`         | Triton model name                    |
| `ASSIGN_SALT`            | `hotel-conversion-v1`                 | FNV-1a salt (§4.7)                   |
| `DEFAULT_CHALLENGER_PCT` | `0`                                   | initial split                        |
| `PREDICTION_LOG_PATH`    | `/var/log/predictions/predictions.jsonl` | JSONL sink (§7)                   |

**model-sync**
| Var                     | Example / default            | Meaning                          |
|-------------------------|------------------------------|----------------------------------|
| `SYNC_PORT`             | `9000`                       | listen port                      |
| `MLFLOW_TRACKING_URI`   | `http://mlflow:5000`         | registry/tracking                |
| `TRITON_URL`            | `http://triton:8000`         | Triton HTTP base                 |
| `MODEL_REPOSITORY_PATH` | `/models`                    | Triton repo mount (rw)           |
| `REGISTERED_MODEL_NAME` | `hotel-conversion`           | MLflow registered model          |

**triton** (args, not env): `tritonserver --model-repository=/models
--model-control-mode=explicit`. Model repo mounted at `/models`.

**mlflow** (args): `mlflow server --host 0.0.0.0 --port 5000
--backend-store-uri sqlite:////mlruns/mlflow.db --artifacts-destination /mlruns
--serve-artifacts`.

**seed_registry.py** (run on host or one-shot container)
| Var                     | Example / default            | Meaning                          |
|-------------------------|------------------------------|----------------------------------|
| `MLFLOW_TRACKING_URI`   | `http://localhost:5000`      | registry/tracking                |
| `REGISTERED_MODEL_NAME` | `hotel-conversion`           | MLflow registered model          |
| `PARITY_TOLERANCE`      | `1e-5`                       | max abs diff gate (§1.4)         |

---

## 9. Cross-check summary (quick reference)

- **ONNX inputs (7):** `price_ratio, lead_time_days, star_rating, promo_flag, day_of_week`
  (FP32 `[None,1]`), `device, market` (STRING `[None,1]`).
- **ONNX outputs (2):** `label` (INT64 `[N]`), `probabilities` (FP32 `[N,2]`);
  served `proba = probabilities[:,1]`.
- **Triton model names:** `hotel_conversion_champion`, `hotel_conversion_challenger`
  (`platform: onnxruntime_onnx`, `--model-control-mode=explicit`).
- **MLflow:** registered model `hotel-conversion`; stages Production/Staging/Archived;
  per-version metrics `baseline_loss`, `onnx_parity_max_abs_diff`.
- **Ports:** mlflow `5000`, triton `8000`(http)/`8002`(metrics), gateway `8080`,
  model-sync `9000`.
- **Gateway API:** `POST /predict`, `GET /healthz`, `GET /readyz`,
  `POST /admin/promote|rollback|split`.
- **Gateway↔Triton:** `POST /v2/models/{name}/infer` (KServe v2 REST/JSON).
- **model-sync↔Triton:** `POST /v2/repository/models/{name}/load|unload`.
- **Volumes:** `model_repository`, `prediction_logs`, `mlruns`.

---

## Amendments (post-review, 2026-07-20)

Applied after the adversarial review of the generated skeleton. These supersede the
sections referenced.

1. **§4.1 — no champion fallback.** On a challenger inference error the gateway returns
   `503` (model not ready) / `502` (upstream error); it does NOT silently reroute to the
   champion. Rationale: a fallback that logged `variant:"challenger"` with champion outputs
   corrupts A/B + drift attribution. Fault mitigation is the split kill-switch
   (`/admin/split {challenger_pct:0}`), not per-request rerouting.

2. **§7 — prediction-log schema unchanged, `features` order enforced.** No `fallback` key.
   The `features` object is emitted by a struct with fields in the frozen order
   (`price_ratio, lead_time_days, star_rating, promo_flag, day_of_week, device, market`),
   not a map (which would serialize alphabetically).

3. **§2.3 — `version_policy` is runtime-written, pinned to the exact version.** model-sync
   rewrites `config.pbtxt` on every load with
   `version_policy: { specific: { versions: [ <mlflow_version> ] } }`, and verifies the
   VERSION-SPECIFIC readiness endpoint (`/v2/models/{name}/versions/{v}/ready`). This makes
   the fail-closed gate correct for rollback (target version < an existing higher dir).
   Committed `config.pbtxt` files are pre-seed placeholders carrying no `version_policy`.

4. **§4.4–§4.6 — admin auth.** `/admin/*` require `Authorization: Bearer <ADMIN_TOKEN>`
   (constant-time compare). New env var **`ADMIN_TOKEN`** (gateway). If unset, the admin
   surface is disabled (`503`). The gateway uses a dedicated 60s HTTP client for model-sync
   delegation (promote/rollback wait on Triton readiness ~30s), not the 5s infer client.

5. **§8 — containers run as non-root** (gateway `distroless:nonroot`; model-sync uid 10001).

6. **Security — pickle trust boundary.** `seed_registry.py` accepts `--model-sha256`
   (env `MODEL_SHA256`) and verifies the `.pkl` hash before unpickling (fail-closed);
   warns if unset. `search_id` is logged with `%q` to prevent log-line injection.

7. **Registry uses ALIASES, not Stages (2026-07-21).** MLflow Stages are deprecated (2.9+), so the
   system was migrated from stages to **registry aliases** — this supersedes every "Production /
   Staging / Archived" mention above:
   - `@champion` = the served model (was `Production`); `@challenger` = the A/B candidate (was
     `Staging`); **"archived" = a version carrying no alias** (was `Archived`).
   - model-sync resolves roles via `get_model_version_by_alias(...)`; `promote` does
     `set_registered_model_alias("champion", <challenger_version>)` and drops `@challenger`;
     `rollback` moves `@champion` to a prior version. No `transition_model_version_stage` anywhere.
   - Serving ref: `models:/hotel-conversion@champion`. Everything else (load→verify→repoint
     choreography, per-champion monitoring, A/B) is unchanged.
