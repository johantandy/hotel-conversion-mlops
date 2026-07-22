# Write-up v2 — Hotel-Conversion MLOps Pipeline

Productionizes `model_v0.pkl` (sklearn LogisticRegression) into a closed
**serve → monitor → detect drift → retrain → gate → redeploy** loop. Run it with the repo-root
`Makefile` (`make help`). This doc is the single overview; deeper design notes live in `CONTRACTS.md`
/ `DOWNSTREAM_CONTRACTS.md`.

## End-to-end system

![End-to-end system diagram](docs/img/system-diagram.png)

<details><summary>Mermaid source (renders live on GitHub / mermaid.live)</summary>

```mermaid
flowchart TB
    Client([Client / hotel-search traffic])
    PROD[("production_stream<br/>day_001..060 (labels delayed)")]
    LABELS[("delayed ground-truth labels")]

    subgraph SERVE["#1 Serving"]
        direction TB
        GW["api-gateway (Go, :8080)<br/>· schema validation<br/>· A/B split by hash(search_id)<br/>· prediction logging<br/>· admin: promote / rollback / split"]
        TR["Triton (ONNX, :8000)<br/>hotel_conversion_champion (vN)<br/>hotel_conversion_challenger (vM)"]
        SYNC["model-sync (DIY)<br/>MLflow alias → Triton load/unload<br/>load-new → verify → repoint → unload-old<br/>fail-closed"]
        LOGS[("prediction_logs<br/>(volume)")]
    end

    subgraph REG["MLflow — registry + tracking (:5000)"]
        direction TB
        REGV["Model registry<br/>versions · aliases: @champion / @challenger (else archived)<br/>ONNX artifact · baseline_loss · parity metric"]
        MET["Tracking / metrics store<br/>daily_loss · rolling7 · drift_flag (step=day)<br/>ab-experiments · agent audit log"]
    end

    subgraph AF["Airflow — scheduler (hosts the DAGs, :8081)"]
        direction TB
        MON["#2 drift_monitor DAG<br/>compute_loss + check_drift<br/>(window7, ratio1.15, consec3)<br/>edge-trigger drift_event"]
        RET["#3 retraining DAG<br/>assemble window ≤ D-2 → train (&lt;1min)<br/>ONNX + parity → register @challenger<br/>eval_gate on D-1 → auto-promote"]
        AG["#4 agentic loop (designed, parked)<br/>LLM propose spec → validate → train_and_eval<br/>select best → same gate (cannot promote directly)"]
    end

    CL["Claude (Agent SDK)<br/>tool use + structured spec schema"]

    Client -->|POST /predict| GW
    GW -->|infer champion / challenger| TR
    TR -->|proba + model_version| GW
    GW -->|response| Client
    GW -->|append JSONL| LOGS

    SYNC <-->|read alias · pull ONNX| REGV
    SYNC -->|load / unload version| TR

    LOGS -->|served predictions| MON
    LABELS -->|D-1 labels| MON
    REGV -->|champion + baseline_loss| MON
    MON -->|log series| MET
    MON ==>|drift_event| RET

    PROD -->|≤ D-2 training window| RET
    PROD -->|D-1 eval-only slice| RET
    RET -->|register candidate @challenger + ONNX| REGV
    RET ==>|gate PASS → promote| SYNC
    RET ==>|gate FAIL → escalate| AG

    AG <-->|propose / read results| CL
    AG -->|train_and_eval ≤D-2, eval D-1| PROD
    AG -->|log specs + rationale| MET
    AG ==>|best passes gate → promote| SYNC

    REGV -. new champion baseline_loss .-> MON

    classDef d1 fill:#e8f0fe,stroke:#4285f4,color:#111;
    classDef d2 fill:#e6f4ea,stroke:#34a853,color:#111;
    classDef reg fill:#fef7e0,stroke:#f9ab00,color:#111;
    classDef ext fill:#fce8e6,stroke:#ea4335,color:#111;
    class SERVE d1;
    class AF d2;
    class REG reg;
    class CL,LABELS,PROD ext;
```

</details>

Bold arrows (`==>`) = the self-improvement control flow. Dashed arrow = loop closure (the drift
reference moves to the *new* champion's `baseline_loss` after a promotion). Two invariants the tools
enforce: **data-latency** (monitor ≤ D-1, fit ≤ D-2, gate on the held-out D-1) and **LLM proposes,
deterministic gate disposes**.

## Serving stack

Go api-gateway (`:8080`) fronts NVIDIA Triton (`:8000`); MLflow (`:5000`) is the registry. At
registration the sklearn pipeline is converted to **ONNX** (skl2onnx) and **parity-checked** against
the original (max |Δproba| ≤ 1e-5, fail-closed) — so Python is train-time only and the request path is
pure ONNX. The gateway validates the fixed 7-feature schema, assigns a variant, routes to the right
Triton model, and appends one JSONL prediction record per request. A **DIY model-sync** bridges MLflow
aliases → Triton (load-new → verify-ready → repoint → unload-old); a failed load never moves the
serving pointer.

## A/B testing

Assignment is deterministic in the gateway: `hash(salt + search_id) % 100 < challenger_pct`, so a
search is stably bucketed and the split is a live lever (`/admin/split`). Champion and challenger are
**two separate Triton models**, so testing a genuinely different algorithm (e.g. HistGradientBoosting)
is a registry+sync operation — no serving-code change. Measurement (`monitoring/ab_analysis.py`) joins
the prediction log to delayed labels over a **period** and reports per-variant log-loss / AUC / Brier /
conversion plus three tests: **SRM** chi-square (assignment-health guardrail), a **two-proportion
z-test** on conversion (the business OEC), and a **Welch t-test + bootstrap CI** on per-request log-loss
(the model objective). A configurable decision metric yields a `WINS / LOSES / INCONCLUSIVE` verdict.
(On this offline replay labels are variant-independent, so log-loss — not conversion — is what separates
the models; the default decision metric reflects that.)

## Promote / demote

State lives in MLflow **aliases**: `@champion` serves, `@challenger` is the A/B candidate, no-alias =
archived. **Promote** repoints `@champion` to the challenger's version and drops `@challenger`;
model-sync loads it into Triton fail-closed. **Rollback** repoints `@champion` to a prior good version
(Triton usually still holds the files → near-instant). The fastest kill-switch is `/admin/split
challenger_pct=0`, which drains bad traffic in seconds with no registry change. All admin routes are
bearer-token gated.

## Drift detection

Daily, the monitor scores the champion on the **D-1** labeled batch with the DS `compute_loss`
(log-loss) and runs the DS `check_drift` **as-is**: drift when the **rolling 7-day** average loss
exceeds the champion's `baseline_loss × 1.15` for **3 consecutive** days. History is the champion's
`daily_loss` series in **MLflow** (no separate DB); a `False→True` transition **edge-triggers** one
`drift_event` (with a cooldown so sustained drift doesn't re-fire). Each champion is tracked against its
own baseline, so the reference resets on promotion.

## Retraining

A drift event triggers the retraining DAG: assemble the window ending at **≤ D-2**, train a candidate
(< 1 min) within the fixed feature schema, ONNX-convert + parity-check, register it as `@challenger`,
then run the **eval_gate** on the held-out **D-1** slice — promote only if the candidate's log-loss
beats the champion's by the margin. Gate **pass → auto-promote** via fail-closed sync; gate **fail →
escalate** to the agentic search (#4, designed/parked). Airflow hosts both DAGs (drift → retraining via
`TriggerDagRunOperator`); the same functions run inline in `monitoring/run_simulation.py` for a
no-Airflow local demo.
