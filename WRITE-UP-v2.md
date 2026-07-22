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
        AG["#4 agentic loops (built)<br/>model: LLM propose spec → same gate (no promote tool)<br/>code: sandboxed worktree edits → checks → PR (human merges)"]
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
escalate** to the agentic search (#4). Airflow hosts both DAGs (drift → retraining via
`TriggerDagRunOperator`); the same functions run inline in `monitoring/run_simulation.py` for a
no-Airflow local demo.

## Agentic self-improvement (#4)

Two loops, one principle: **the LLM proposes, a deterministic check (or a human) disposes.** The
model never has direct power over production — its authority is bounded by which tools exist.

**(a) Model loop** (`agentic/agent.py`). On a retrain gate-fail escalation, Claude proposes candidate
**model specs** — strictly within the DS lever set + fixed feature schema (`model_family`,
hyperparams, calibration, scaling, feature interactions), validated before anything trains. Its only
tools are `profile_window` / `train_and_eval` / `tune_family` — **there is no `promote` tool**; the
data-latency bounds (train ≤ D-2, gate on D-1) are enforced by the tools, and every candidate goes
through the same deterministic `eval_gate`. So the worst a bad proposal can do is waste a budgeted
training run (bounded: iters / tokens / wall-clock). On the **drift-escalation** path it auto-promotes
the gate-winner; on the **scheduled weekly** path (`auto_promote=False`) it only **stages** the winner
as `@challenger` for a human to `make promote`.

**(b) Code loop** (`agentic/code_loop/`). An autonomous agent that improves the **codebase** and opens
a **pull request** for review. It works in a throwaway **git worktree** (off `HEAD`, on a new branch —
never your working tree or `main`), and its file tools enforce a **scope fence** in code, not prompt:
edits are confined to an allowlist (`monitoring/`, `orchestration/`) and hard-deny secrets, `.github`,
Docker, dependency pins, data, and model binaries. Nothing finalizes until it **passes checks**
(`py_compile` on changed files + an optional command). It then commits to the branch and runs
`gh pr create` — it **never merges**. The **PR is the human-approval gate**.

Both loops run on demand (`make agentic` / `make code-agent TASK="…"`) and on a **weekly Airflow DAG**
(`hotel_conversion_agentic_weekly`, `hotel_conversion_code_agent_weekly`), both human-gated on the
scheduled path. LLM access is via the Anthropic SDK (direct key or a LiteLLM proxy — env-configured),
with every proposal + rationale audited to MLflow.

## Key decisions & trade-offs

- **Go gateway + Triton/ONNX, not a Python service around the pickle.** Keeps Python at *train* time
  only; the request path is language-agnostic and gets multi-version management for free. *Cost:* an
  ONNX conversion step that must be parity-gated (≤1e-5), plus one network hop.
- **DIY model-sync, not the `mlflow-triton-plugin`.** The plugin's deployment-name model doesn't fit
  our alias→champion/challenger mapping (we'd end up wrapping it anyway); ~100 lines we own is smaller
  and fully transparent. *Cost:* it's ours to maintain.
- **MLflow aliases (`@champion`/`@challenger`), not Stages** — Stages are deprecated (MLflow 2.9+).
- **Drift history in MLflow metrics, no separate DB.** One source of truth; read *causally*
  (steps ≤ eval_day) so a persistent store can't leak future days into the signal.
- **Data-latency encoded, not assumed:** fit ≤ **D-2**, gate on held-out **D-1**; edge-trigger +
  cooldown. Labels are delayed, and this prevents both future-leakage and retrain thrash.
- **Auto-promote on gate pass via the existing model-sync; the fail path escalates, it doesn't ship.**
  No new mechanism, and a load that isn't READY never takes traffic (fail-closed).
- **Two rollback levers:** instant gateway `split=0` (drains bad traffic in seconds) + registry
  repoint (durable, near-instant since Triton still holds the files).
- **Agentic: LLM proposes, deterministic gate disposes.** No `promote` tool (model loop) and PR-as-
  approval (code loop) — the worst a bad proposal can do is waste a training run or leave an unmerged PR.

## How AI was used to build this

Built with AI (Claude / Claude Code) as a pair-engineer — and the build discipline is *the same pattern
the product uses:* **AI proposes, deterministic checks dispose.**

- **Contract-first, parallel build.** Freeze a shared interface (`CONTRACTS.md` /
  `DOWNSTREAM_CONTRACTS.md`) → implement components in parallel against it → integrate + static-verify →
  an **adversarial review** across dimensions (correctness, the latency rule, agentic-safety,
  byte-level conformance). Those reviews surfaced **9** findings (serving) + **13** (downstream) — all
  fixed; a **14th** (a future-leak drift bug) was caught in live verification, not review.
- **Checks were the arbiters, not the model's say-so:** frozen contracts, `py_compile` / `go build`,
  ONNX **parity checks**, the **eval gate**, and **live Docker runs**. Nothing shipped that a check
  didn't pass.
- **AI got things wrong and the checks caught them** — stated honestly: clean-checkout dependency pins
  (sklearn ≥1.7 for the pickled model, `mlflow<3` to match the 2.14.1 server, `setuptools` for
  `pkg_resources` under a `uv` venv), a causal-history drift bug that mis-fired on day 1, and the
  Stages→aliases migration. Each surfaced from a *failing run*, not a hunch.
- The later work (the A/B significance layer, both agentic loops, the Makefile, these docs) was built
  the same way — interactively with AI, each piece **verified live before being called done**.

## Results (verified runs)

Screenshots from live runs — proof the pipeline works without re-running the full stack (which a
reviewer may not, and the agentic loops need an LLM key). Drop the PNGs at the paths below; each
caption says how to reproduce it. **Redact any secrets / internal URLs before committing.**

### #1 Serving + registry
![registry aliases](docs/img/results/03-registry-aliases.png)
MLflow model registry: versions with the `@champion` / `@challenger` aliases (no-alias = archived),
each carrying its ONNX artifact + `baseline_loss` + parity metric. Reproduce: `make bootstrap` →
`make challenger`.

### #2 Drift monitoring
![drift monitoring](docs/img/results/01-drift-monitoring.png)
Experiment `production-monitoring`: daily log-loss vs the rolling-7 average vs the `baseline×1.15`
band; the drift flag first fires ~day 31. Reproduce: `make drift-sim`.

### #1/A-B — A/B with significance
![ab experiments](docs/img/results/02-ab-experiments.png)
Experiment `ab-experiments`: per-variant log-loss / AUC / conversion, the SRM guardrail, and the
`WINS / LOSES / INCONCLUSIVE` verdict. Reproduce: `make ab-demo` (or `make ab FROM=43 TO=47`).

### #3 Retraining orchestration
![airflow drift -> retrain](docs/img/results/04-airflow-drift-retrain.png)
Airflow: the drift DAG triggering the retraining DAG (`assemble_window ≤D-2 → train → gate D-1 →
promote`), both green. Reproduce: `make airflow`, trigger `hotel_conversion_drift_monitor` w/
`{"eval_day": 31}`.

### #4 Agentic — scheduled loops + a run
![airflow weekly agentic DAGs](docs/img/results/05-airflow-weekly-dags.png)
Airflow DAG list showing the two `@weekly` agentic DAGs (model loop → stages `@challenger`; code loop
→ opens a PR). Reproduce: `make airflow`.

![agentic search](docs/img/results/06-agentic-search.png)
Experiment `agentic-search` (or a code-loop PR/diff): the candidate iterations + rationale the agent
produced, each through the same deterministic gate. Reproduce: `make agentic EVAL_DAY=46` /
`make code-agent TASK="…"`.
