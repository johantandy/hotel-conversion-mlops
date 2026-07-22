"""
run_simulation.py — Deliverable #2 closed-loop driver.

Loops eval_day = 1..60, calls the drift core each day, and ON a drift edge-trigger calls
orchestration.retrain INLINE — so the full monitor -> drift -> retrain -> gate -> promote
loop runs locally WITHOUT Airflow. The Airflow DAGs merely wrap the same functions.
Contract: DOWNSTREAM_CONTRACTS.md §4. Design: DRIFT_PLAN.md / ORCHESTRATION_PLAN.md.

No MLflow *server* is required: the default tracking_uri is a LOCAL mlruns file store, so the
whole simulation runs standalone (champion resolution falls back to model_v0.pkl and daily
metrics are logged/read from the local file store).
"""
from __future__ import annotations

import os
import sys

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
for _p in (_REPO_ROOT, os.path.join(_REPO_ROOT, "serving"),
           os.path.join(_REPO_ROOT, "orchestration"), os.path.join(_REPO_ROOT, "agentic")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import drift_monitor  # noqa: E402

# Default local MLflow file store (no server needed). Honor MLFLOW_TRACKING_URI if set.
_DEFAULT_TRACKING_URI = (
    os.environ.get("MLFLOW_TRACKING_URI")
    or "file:" + os.path.join(_REPO_ROOT, "mlruns")
)


def _fmt(x, nd=4):
    return "-" if x is None else f"{x:.{nd}f}"


def _print_summary_table(rows: list[dict]) -> None:
    header = (f"{'day':>3} | {'champ':>5} | {'base':>7} | {'daily':>7} | {'roll7':>7} | "
              f"{'ratio':>6} | {'drift':>5} | {'edge':>4}")
    print(header)
    print("-" * len(header))
    for r in rows:
        print(f"{r['eval_day']:>3} | {r['champion_version']:>5} | "
              f"{_fmt(r['baseline_loss'], 3):>7} | {_fmt(r['daily_loss'], 3):>7} | "
              f"{_fmt(r['rolling7_avg'], 3):>7} | {_fmt(r['ratio'], 3):>6} | "
              f"{('YES' if r['drift_flag'] else ''):>5} | "
              f"{('***' if r['edge_triggered'] else ''):>4}")


def _plot(rows: list[dict], out_path: str) -> None:
    """Best-effort plot of daily loss vs the baseline*1.15 band (optional; never fatal)."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return
    if not rows:
        return
    days = [r["eval_day"] for r in rows]
    daily = [r["daily_loss"] for r in rows]
    roll = [r["rolling7_avg"] for r in rows]
    baseline = rows[-1]["baseline_loss"]
    band = baseline * drift_monitor.DRIFT_THRESHOLD_RATIO
    edges = [r["eval_day"] for r in rows if r["edge_triggered"]]

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(days, daily, label="daily_loss", color="#4C78A8", alpha=0.7)
    ax.plot([d for d, v in zip(days, roll) if v is not None],
            [v for v in roll if v is not None],
            label="rolling7_avg", color="#F58518", linewidth=2)
    ax.axhline(baseline, color="#54A24B", linestyle="--", label=f"baseline ({baseline:.3f})")
    ax.axhline(band, color="#E45756", linestyle="--", label=f"baseline*1.15 ({band:.3f})")
    for e in edges:
        ax.axvline(e, color="#B279A2", linestyle=":", alpha=0.8)
    if edges:
        ax.axvline(edges[0], color="#B279A2", linestyle=":", label="drift edge-trigger")
    ax.set_xlabel("eval_day (labeled day D-1)")
    ax.set_ylabel("log-loss")
    ax.set_title("Production drift monitor — daily loss vs baseline*1.15 band")
    ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    try:
        fig.savefig(out_path, dpi=120)
    except Exception:
        pass
    finally:
        plt.close(fig)


def _write_history_csv(rows: list[dict], history_csv: str) -> None:
    import csv
    path = history_csv if os.path.isabs(history_csv) else os.path.join(_REPO_ROOT, history_csv)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(drift_monitor.HISTORY_FIELDS))
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if r.get(k) is None else r.get(k))
                        for k in drift_monitor.HISTORY_FIELDS})


def run_simulation(
    days: int = 60,
    *,
    W: int = 14,
    margin: float = 0.01,
    tracking_uri: str = _DEFAULT_TRACKING_URI,
    data_dir: str = "candidate_data/production_stream",
    infer_url: str | None = None,
    events_path: str = "monitoring/drift_events.jsonl",
    history_csv: str = "monitoring/drift_history.csv",
    plot_path: str = "monitoring/drift_plot.png",
    enable_retrain: bool = True,
) -> list[dict]:
    """FROZEN driver (DOWNSTREAM_CONTRACTS.md §4).

    For eval_day = 1..days:
      1. row = drift_monitor.evaluate_day(eval_day, ...)   # scores the labeled D-1 batch
      2. if row['edge_triggered'] and enable_retrain:
             call orchestration.retrain(eval_day=eval_day + 1, ...) INLINE
             # auto-promote on gate pass; on gate FAIL escalate to agentic.run_agentic_search
    Writes drift_history.csv (local export) + drift_events.jsonl; prints a per-day summary
    table and plots daily loss vs the baseline*1.15 band. Returns the list of per-day rows.

    The eval_day loop variable is the LABELED day (D-1 in day-D terms); a drift edge unlocks
    retraining for the next day (eval_day + 1 = D), whose training window ends at D-2.
    """
    print(f"[run_simulation] days=1..{days} tracking_uri={tracking_uri} "
          f"retrain={'on' if enable_retrain else 'off'}")

    # Fresh run: truncate the append-only events file (resolved the same way the monitor
    # resolves it — against the repo root). Otherwise a prior run's edge event sits within the
    # cooldown window and drift_monitor._recent_event_exists() SUPPRESSES this run's
    # edge-trigger, so the retrain->gate->promote loop would never fire on a clean checkout.
    _events_abs = events_path if os.path.isabs(events_path) else os.path.join(_REPO_ROOT, events_path)
    os.makedirs(os.path.dirname(_events_abs), exist_ok=True)
    with open(_events_abs, "w"):
        pass  # truncate the file; content written later by emit_drift_event (append mode)

    rows: list[dict] = []
    for eval_day in range(1, days + 1):
        row = drift_monitor.evaluate_day(
            eval_day,
            tracking_uri=tracking_uri,
            experiment=drift_monitor.EXPERIMENT,
            data_dir=data_dir,
            infer_url=infer_url,
            events_path=events_path,
        )
        rows.append(row)

        if row["edge_triggered"] and enable_retrain:
            _maybe_retrain(eval_day + 1, W=W, margin=margin, tracking_uri=tracking_uri,
                           data_dir=data_dir)

    _print_summary_table(rows)
    _write_history_csv(rows, history_csv)
    _plot(rows, plot_path if os.path.isabs(plot_path)
          else os.path.join(_REPO_ROOT, plot_path))

    n_edges = sum(1 for r in rows if r["edge_triggered"])
    first_drift = next((r["eval_day"] for r in rows if r["drift_flag"]), None)
    print(f"\n[run_simulation] first drift_flag=True at eval_day={first_drift}; "
          f"edge-triggers emitted={n_edges}")
    return rows


def _maybe_retrain(retrain_eval_day: int, *, W: int, margin: float, tracking_uri: str,
                   data_dir: str) -> None:
    """Contract-permitting inline retrain (§4). Calls orchestration.retrain(eval_day=D) on a
    drift edge-trigger. Deliverable #3 may still be a stub — guard so the sim stays standalone;
    on a gate FAIL, #3 itself escalates to agentic.run_agentic_search (#4)."""
    print(f"[run_simulation] drift edge-trigger -> retrain(eval_day={retrain_eval_day}) "
          f"(window<=D-2, eval slice=D-1)")
    try:
        import retrain  # orchestration/retrain.py (#3)
    except Exception as e:  # pragma: no cover
        print(f"[run_simulation]   retrain unavailable ({type(e).__name__}: {e}); "
              f"skipping (monitor signal still recorded)")
        return
    try:
        result = retrain.retrain(retrain_eval_day, W=W, margin=margin,
                                 tracking_uri=tracking_uri, data_dir=data_dir)
        print(f"[run_simulation]   retrain result: {result}")
    except NotImplementedError:
        print("[run_simulation]   orchestration.retrain not yet implemented (#3); "
              "edge-trigger recorded to drift_events.jsonl for the retrain DAG to consume")
    except Exception as e:  # pragma: no cover - keep the sim running end-to-end
        print(f"[run_simulation]   retrain raised {type(e).__name__}: {e}; continuing")


if __name__ == "__main__":
    run_simulation()
