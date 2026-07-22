"""
agent.py — Deliverable #4 agentic self-improvement loop.

LLM proposes candidate specs, the deterministic gate disposes. Invoked when #3's plain retrain
fails the eval gate: build the drift-diagnosis context, let Claude (Anthropic SDK, tool use)
iterate propose -> validate -> train_and_eval -> log, pick the best gate-passing candidate, and
hand it to #3's DETERMINISTIC promote (the agent has NO promote tool). The LLM's only power is to
emit structured specs and read results; every candidate goes through the same #3 gate, so the
worst a bad proposal can do is waste a budgeted training run.
Contract: DOWNSTREAM_CONTRACTS.md §3. Design: AGENTIC_PLAN.md.

LLM stack: Claude via the Anthropic SDK. Sonnet-class default, escalate to an Opus-class model on
hard cases (several rounds without clearing the gate). Runtime needs ANTHROPIC_API_KEY. The
`anthropic` import is guarded so this module imports/py_compiles in a plain .venv without the SDK
or a key installed; the requirement is enforced only when run_agentic_search actually runs.
"""
from __future__ import annotations

import json
import os
import sys
import time
from dataclasses import dataclass

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
for _p in (_REPO_ROOT, os.path.join(_REPO_ROOT, "serving"),
           os.path.join(_REPO_ROOT, "orchestration"), os.path.dirname(os.path.abspath(__file__))):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import tools  # noqa: E402
import optuna_tuner  # noqa: E402
import retrain  # noqa: E402  (deterministic promote path — the agent cannot call it as a tool)
from schema import (  # noqa: E402
    CANDIDATE_SPEC_JSON_SCHEMA, MODEL_FAMILIES,
    LR_HYPERPARAMS, HGB_HYPERPARAMS,
)

# Sonnet-class default; escalate to an Opus-class model on hard cases (AGENTIC_PLAN.md).
# Env-overridable so a proxy (e.g. LiteLLM) that aliases models differently needs no code edit.
DEFAULT_MODEL = os.environ.get("AGENTIC_MODEL", "claude-sonnet-5")
ESCALATION_MODEL = os.environ.get("AGENTIC_ESCALATION_MODEL", "claude-opus-4-8")
_MAX_TOKENS = 8000
_MLFLOW_EXPERIMENT = "agentic-search"


@dataclass
class Budget:
    """FROZEN budget caps (DOWNSTREAM_CONTRACTS.md §3.3). The loop halts at whichever trips
    first, plus a cooldown so it doesn't re-fire while drift is sustained. `max_iters` bounds the
    number of (expensive) candidate training runs; `token_budget` bounds LLM spend."""
    max_iters: int = 6
    token_budget: int = 200_000
    wall_clock_s: float = 600.0
    cooldown_s: float = 3600.0
    # escalate to the Opus-class model after this many candidate runs without a gate pass
    escalate_after: int = 3


# ---------------------------------------------------------------------------
# Tool definitions exposed to Claude (NO promote — §3.2). The spec schema is the input_schema of
# train_and_eval, so the model emits a *structured, validated* candidate spec.
# ---------------------------------------------------------------------------
def _tool_defs() -> list[dict]:
    return [
        {
            "name": "profile_window",
            "description": (
                "Read-only drift diagnosis over the training window (days <= D-2 ONLY): "
                "per-feature distributions, class balance, and PSI vs the training baseline "
                "with a `drifted` list. Call this first to decide which levers to pull."
            ),
            "input_schema": {"type": "object", "properties": {}, "additionalProperties": False},
        },
        {
            "name": "train_and_eval",
            "description": (
                "Train ONE candidate within the fixed feature schema on days <= D-2, register "
                "it to Staging, and score it against the champion on the D-1 held-out slice. "
                "Returns log_loss, auc, brier, ece, passed, cand_loss, champ_loss, version. "
                "The spec is validated first; an out-of-schema spec is rejected without training."
            ),
            "input_schema": CANDIDATE_SPEC_JSON_SCHEMA,
        },
        {
            "name": "tune_family",
            "description": (
                "Deterministic, seeded Optuna numeric sweep WITHIN a model family you have "
                "already chosen (fine-tuning, not strategy). Provide the non-numeric levers in "
                "`base_spec` (calibration, scaling, feature_interactions, rationale). Returns "
                "the best spec + D-1 log-loss found."
            ),
            "input_schema": {
                "type": "object",
                "additionalProperties": False,
                "required": ["model_family"],
                "properties": {
                    "model_family": {"type": "string", "enum": list(MODEL_FAMILIES)},
                    "n_trials": {"type": "integer", "minimum": 1, "maximum": 50},
                    "base_spec": {"type": "object"},
                },
            },
        },
        {
            "name": "get_history",
            "description": "Return every prior proposal + result this session (the audit trail).",
            "input_schema": {"type": "object", "properties": {}, "additionalProperties": False},
        },
    ]


def _system_prompt() -> str:
    return (
        "You are an ML engineer running bounded retraining experiments for a hotel-conversion "
        "model after a plain retrain FAILED the eval gate. You propose candidate model specs; a "
        "deterministic gate decides. You CANNOT promote, touch production, or see data outside "
        "the window (train <= D-2) / D-1 (eval) — the tools enforce that.\n\n"
        "The FIXED feature schema cannot change. Allowed levers only:\n"
        f"  - model_family: {list(MODEL_FAMILIES)}\n"
        f"  - logistic_regression hyperparams: {list(LR_HYPERPARAMS)} (penalty in l2|l1|elasticnet)\n"
        f"  - hist_gradient_boosting hyperparams: {list(HGB_HYPERPARAMS)}\n"
        "  - feature_interactions: pairs of EXISTING features only\n"
        "  - calibration: null|sigmoid|isotonic ; scaling: true|false\n\n"
        "Goal: minimize D-1 held-out log-loss and clear the gate (cand_loss <= champ_loss*(1-margin)).\n"
        "Method: 1) profile_window to diagnose. If log-loss is up while AUC is ~flat, that is a "
        "CALIBRATION break, not a ranking collapse — prioritize calibration + a recent-window "
        "refit BEFORE switching model class. 2) Propose specs via train_and_eval, each with a "
        "rationale tied to the diagnosis + history. 3) Use tune_family for numeric fine-tuning "
        "once you have picked a family. 4) Stop and say so when the gate is cleared with margin "
        "or no promising direction remains. Be economical: you are on a strict iteration and "
        "token budget."
    )


def _initial_context(eval_day: int, W: int, margin: float, profile: dict | None) -> str:
    lines = [
        f"Escalation for eval_day D={eval_day}. Training window W={W} days (<= D-2); "
        f"eval on D-1 (day {eval_day - 1}); gate margin={margin}.",
        "A plain retrain on the recent window did not beat the champion by the margin.",
        "",
        "Drift diagnosis (profile_window, days <= D-2):",
        json.dumps(profile, default=str) if profile is not None
        else "(call profile_window yourself)",
        "",
        "Propose and evaluate candidates now. Reason from the diagnosis; don't brute-force.",
    ]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# MLflow audit logging (guarded — the loop still runs if no tracking server is up)
# ---------------------------------------------------------------------------
def _log_iteration_to_mlflow(tracking_uri: str, eval_day: int, result: dict) -> None:
    try:
        import mlflow
        mlflow.set_tracking_uri(tracking_uri)
        mlflow.set_experiment(_MLFLOW_EXPERIMENT)
        run_name = f"agentic-d{eval_day}-i{result.get('iteration')}"
        with mlflow.start_run(run_name=run_name, nested=False):
            spec = result.get("spec", {})
            mlflow.set_tags({
                "source": "agentic-4", "eval_day": eval_day,
                "model_family": spec.get("model_family"),
                "rejected": result.get("rejected", False),
                "rationale": result.get("rationale", ""),
            })
            mlflow.log_dict(result, f"candidate_i{result.get('iteration')}.json")
            for key in ("log_loss", "cand_loss", "champ_loss", "auc", "brier", "ece", "margin"):
                val = result.get(key)
                if isinstance(val, (int, float)):
                    mlflow.log_metric(key, float(val))
            mlflow.log_metric("passed", 1.0 if result.get("passed") else 0.0)
    except Exception:
        # Auditing is best-effort; never let a missing/broken MLflow server break the search.
        pass


def _log_session_context(tracking_uri: str, eval_day: int, system_prompt: str,
                         initial_context: str, model: str) -> None:
    """Persist the durable session inputs once per escalation (§3.3: prompt + model id logged)."""
    try:
        import mlflow
        mlflow.set_tracking_uri(tracking_uri)
        mlflow.set_experiment(_MLFLOW_EXPERIMENT)
        with mlflow.start_run(run_name=f"agentic-d{eval_day}-session", nested=False):
            mlflow.set_tags({"source": "agentic-4", "eval_day": eval_day,
                             "kind": "session_context", "model": model})
            mlflow.log_text(system_prompt, "system_prompt.txt")
            mlflow.log_text(initial_context, "initial_context.txt")
    except Exception:
        pass  # best-effort audit; never block the search


def _best_passing(history: list[dict]) -> dict | None:
    passers = [h for h in history if h.get("passed") and not h.get("rejected")]
    if not passers:
        return None
    return min(passers, key=lambda h: h["log_loss"])


# ---------------------------------------------------------------------------
# Deterministic promotion of the winner (agent can't do this — it has no promote tool)
# ---------------------------------------------------------------------------
def _promote_best(best: dict, eval_day: int, W: int, margin: float, tracking_uri: str) -> dict:
    """Re-register the best gate-passing spec as the freshest Staging version (so the version
    #3 promotes is exactly the winner), confirm it still passes the gate, then hand off to #3's
    deterministic promote() (model-sync, fail-closed). The LLM is not in this path."""
    confirm = tools.train_and_eval(
        best["spec"], eval_day, W=W, margin=margin, tracking_uri=tracking_uri
    )
    if not confirm.get("passed"):
        return {"promoted": False, "reason": "winner failed gate on re-check",
                "recheck": confirm}
    promote_result = retrain.promote()
    return {"promoted": True, "champion_version": promote_result.get("champion_version"),
            "promoted_version": confirm.get("version"), "model_sync": promote_result}


def _stage_best_for_approval(best: dict, eval_day: int, W: int, margin: float,
                             tracking_uri: str) -> dict:
    """Human-approval path (scheduled / weekly runs, auto_promote=False): re-register the best
    gate-passing spec as the freshest @challenger and confirm it still passes — but DO NOT promote.
    A human reviews the candidate + rationale (logged to MLflow) and promotes it via the gateway
    /admin/promote (`make promote`) when satisfied. Nothing touches @champion here."""
    confirm = tools.train_and_eval(
        best["spec"], eval_day, W=W, margin=margin, tracking_uri=tracking_uri
    )
    return {"challenger_version": confirm.get("version"),
            "passed": confirm.get("passed"), "recheck": confirm}


def run_agentic_search(
    eval_day: int,
    *,
    budget: Budget | None = None,
    tracking_uri: str = os.environ.get("MLFLOW_TRACKING_URI", "http://localhost:5000"),
    model: str = DEFAULT_MODEL,
    W: int = 14,
    margin: float = 0.01,
    auto_promote: bool = True,
) -> dict:
    """FROZEN entry point (§3.3). Bounded LLM search on the #3 gate-fail branch.

    Builds context (problem + fixed schema, drift diagnosis + PSI via profile_window, window
    profile, history), then loops: propose -> validate -> train_and_eval -> log to MLflow ->
    append history. Stops on gate-cleared-with-margin, budget exhausted (iters OR tokens OR
    wall-clock), or the model reporting no promising direction. best = argmin D-1 log-loss among
    gate-passers; if best passes -> #3 promote() (deterministic); else -> report to a human,
    NO promotion.

    Returns {promoted, champion_version, best_spec, iterations, tokens_used, stop_reason,
             history, best}.
    """
    budget = budget or Budget()

    # anthropic + API key are required only at runtime (module imports without them).
    try:
        import anthropic
    except ImportError as exc:  # pragma: no cover - depends on runtime env
        raise RuntimeError(
            "the `anthropic` SDK is required to run the agentic loop; install it into the .venv"
        ) from exc
    # Accept either direct-API auth (ANTHROPIC_API_KEY -> x-api-key) OR a proxy/bearer token
    # (ANTHROPIC_AUTH_TOKEN + ANTHROPIC_BASE_URL, e.g. a LiteLLM gateway). The anthropic SDK reads
    # all three from the env, so anthropic.Anthropic() below picks up whichever is set.
    if not (os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN")):
        raise RuntimeError(
            "set ANTHROPIC_API_KEY, or ANTHROPIC_AUTH_TOKEN (+ ANTHROPIC_BASE_URL) for a "
            "LiteLLM/proxy endpoint, to run the agentic loop"
        )

    tools.reset_history()
    client = anthropic.Anthropic()
    tool_defs = _tool_defs()

    # Seed the context with the drift diagnosis (best-effort; the model can also call it).
    try:
        profile = tools.profile_window(eval_day, W)
    except Exception:
        profile = None

    initial_context = _initial_context(eval_day, W, margin, profile)
    messages = [{"role": "user", "content": initial_context}]
    _log_session_context(tracking_uri, eval_day, _system_prompt(), initial_context, model)

    start = time.monotonic()
    tokens_used = 0
    train_runs = 0           # counts candidate training runs against budget.max_iters
    rounds_without_pass = 0
    active_model = model
    stop_reason = "completed"

    # NOTE: eval_day / W / margin / tracking_uri are bound by the loop below when it dispatches
    # tool calls — the model's tool input never carries them, so it cannot reach around the
    # latency bounds by passing a different eval_day.
    while True:
        # --- budget checks (halt at whichever cap trips first) ---
        if train_runs >= budget.max_iters:
            stop_reason = "budget:max_iters"
            break
        if tokens_used >= budget.token_budget:
            stop_reason = "budget:token_budget"
            break
        if time.monotonic() - start >= budget.wall_clock_s:
            stop_reason = "budget:wall_clock"
            break

        # Escalate model class if several rounds haven't cleared the gate.
        if rounds_without_pass >= budget.escalate_after and active_model != ESCALATION_MODEL:
            active_model = ESCALATION_MODEL

        try:
            response = client.messages.create(
                model=active_model,
                max_tokens=_MAX_TOKENS,
                system=_system_prompt(),
                tools=tool_defs,
                messages=messages,
            )
        except Exception as exc:  # pragma: no cover - network/runtime
            stop_reason = f"llm_error:{type(exc).__name__}"
            break

        usage = getattr(response, "usage", None)
        if usage is not None:
            tokens_used += int(getattr(usage, "input_tokens", 0) or 0)
            tokens_used += int(getattr(usage, "output_tokens", 0) or 0)

        # Preserve full assistant content (incl. any thinking blocks) for the next turn.
        messages.append({"role": "assistant", "content": response.content})

        if response.stop_reason != "tool_use":
            # Model chose to stop — "no promising direction left" / done narrating.
            stop_reason = "model_end_turn"
            break

        tool_results = []
        for block in response.content:
            if getattr(block, "type", None) != "tool_use":
                continue
            name, tool_input, tuid = block.name, dict(block.input or {}), block.id
            try:
                if name == "profile_window":
                    out = tools.profile_window(eval_day, W)
                elif name == "get_history":
                    out = tools.get_history()
                elif name == "train_and_eval":
                    out = tools.train_and_eval(
                        tool_input, eval_day, W=W, margin=margin, tracking_uri=tracking_uri
                    )
                    train_runs += 1
                    # Audit EVERY proposal — including out-of-schema rejects (§3.3 auditability).
                    _log_iteration_to_mlflow(tracking_uri, eval_day, out)
                    if not out.get("rejected"):
                        if out.get("passed"):
                            rounds_without_pass = 0
                        else:
                            rounds_without_pass += 1
                elif name == "tune_family":
                    # Hard-clamp n_trials in CODE (the JSON-schema max is advisory, not enforced
                    # by the API) so the model can't request an unbounded sweep.
                    n_trials = max(1, min(int(tool_input.get("n_trials", 15)), 50))
                    out = optuna_tuner.tune_family(
                        tool_input["model_family"], eval_day, W=W, margin=margin,
                        n_trials=n_trials,
                        base_spec=tool_input.get("base_spec"), tracking_uri=tracking_uri,
                    )
                    # A sweep runs n_trials real train+register cycles; CHARGE all of them against
                    # the iteration budget so budget.max_iters actually bounds candidate runs.
                    train_runs += n_trials
                    _log_iteration_to_mlflow(tracking_uri, eval_day,
                                             {"iteration": f"tune_{name}", "spec": out.get("best_spec", {}),
                                              "log_loss": out.get("best_log_loss"),
                                              "passed": out.get("best_passed"), "n_trials": n_trials})
                    if out.get("best_passed"):
                        rounds_without_pass = 0
                    else:
                        rounds_without_pass += 1
                else:
                    out = {"error": f"unknown tool {name}"}
            except Exception as exc:  # tool failure -> surface to model, don't crash loop
                out = {"error": f"{type(exc).__name__}: {exc}"}
                tool_results.append({"type": "tool_result", "tool_use_id": tuid,
                                     "content": json.dumps(out, default=str), "is_error": True})
                continue

            tool_results.append({"type": "tool_result", "tool_use_id": tuid,
                                 "content": json.dumps(out, default=str)})

            # Early stop: gate cleared with margin.
            if name == "train_and_eval" and out.get("passed"):
                stop_reason = "gate_cleared"

        messages.append({"role": "user", "content": tool_results})

        if stop_reason == "gate_cleared":
            break

    # --- select best gate-passing candidate; deterministic disposition ---
    history = tools.get_history()
    best = _best_passing(history)
    summary = {
        "eval_day": eval_day,
        "iterations": train_runs,
        "tokens_used": tokens_used,
        "stop_reason": stop_reason,
        "model_used": active_model,
        "history": history,
        "best": best,
        "best_spec": best["spec"] if best else None,
        "promoted": False,
        "champion_version": None,
        "cooldown_s": budget.cooldown_s,
    }

    if best is not None:
        if auto_promote:
            # Drift-escalation path: deterministic gate promotes the winner (model-sync, fail-closed).
            promo = _promote_best(best, eval_day, W, margin, tracking_uri)
            summary.update({"promoted": promo.get("promoted", False),
                            "champion_version": promo.get("champion_version"),
                            "promotion": promo})
        else:
            # Scheduled/weekly path: stage the winner as @challenger, DO NOT promote — a human
            # approves + promotes (matches human-approval-for-everything on the cadence path).
            stage = _stage_best_for_approval(best, eval_day, W, margin, tracking_uri)
            summary.update({"promoted": False, "staged_for_approval": True,
                            "challenger_version": stage.get("challenger_version"),
                            "approval": (
                                f"best gate-passing candidate registered as @challenger "
                                f"v{stage.get('challenger_version')}; a human promotes it via the "
                                "gateway /admin/promote (`make promote`). NOT auto-promoted.")})
    else:
        # No candidate cleared the gate within budget: escalate to a human, NO promotion.
        summary["escalation"] = (
            "no candidate cleared the eval gate within budget; drift persists. "
            "Best attempt + rationales are in the history / MLflow. A human decides next."
        )
    return summary


def _print_summary(summary: dict) -> None:
    """Readable console report of an escalation run (the per-candidate audit trail + outcome)."""
    print(f"\n=== agentic search: eval_day={summary['eval_day']}  "
          f"model={summary['model_used']}  stop={summary['stop_reason']}  "
          f"iters={summary['iterations']}  tokens={summary['tokens_used']} ===")
    print(f"{'#':>2} | {'family':>22} | {'cal':>8} | {'loss':>7} | {'champ':>7} | "
          f"{'ece':>5} | {'pass':>4} | rationale")
    print("-" * 100)
    for h in summary["history"]:
        spec = h.get("spec", {})
        if h.get("rejected"):
            print(f"{h.get('iteration'):>2} | {'(rejected)':>22} | "
                  f"{'-':>8} | {'-':>7} | {'-':>7} | {'-':>5} | {'no':>4} | {h.get('error','')[:48]}")
            continue
        print(f"{h.get('iteration'):>2} | {str(spec.get('model_family'))[:22]:>22} | "
              f"{str(spec.get('calibration'))[:8]:>8} | {h.get('cand_loss',0):>7.4f} | "
              f"{h.get('champ_loss',0):>7.4f} | {h.get('ece',0):>5.3f} | "
              f"{('YES' if h.get('passed') else 'no'):>4} | {(h.get('rationale') or '')[:48]}")
    print("-" * 100)
    if summary["best"] is not None:
        loss = summary["best"].get("cand_loss", 0.0)
        if summary.get("staged_for_approval"):
            print(f"best gate-passer: @challenger v{summary.get('challenger_version')} "
                  f"loss={loss:.4f} — STAGED, awaiting human approval (`make promote`)")
        else:
            print(f"best gate-passer: v{summary['best'].get('version')} loss={loss:.4f}  "
                  f"promoted={summary['promoted']} -> champion v{summary['champion_version']}")
    else:
        print(f"NO candidate cleared the gate. {summary.get('escalation','')}")


def main(argv=None) -> int:
    import argparse
    p = argparse.ArgumentParser(
        description="Run the agentic self-improvement search for a drift escalation (#4).")
    p.add_argument("--eval-day", type=int, required=True,
                   help="escalation day D; agent trains on <=D-2, gates on D-1")
    p.add_argument("--margin", type=float, default=0.01, help="eval-gate margin (default 0.01)")
    p.add_argument("--W", type=int, default=14, help="training window in days (default 14)")
    p.add_argument("--max-iters", type=int, default=6, help="candidate-training budget (default 6)")
    p.add_argument("--model", default=DEFAULT_MODEL,
                   help=f"model name (default {DEFAULT_MODEL}; or set AGENTIC_MODEL)")
    p.add_argument("--tracking-uri",
                   default=os.environ.get("MLFLOW_TRACKING_URI", "http://localhost:5000"))
    p.add_argument("--no-promote", dest="auto_promote", action="store_false",
                   help="stage the best candidate as @challenger for human approval instead of "
                        "auto-promoting (the scheduled/weekly default)")
    p.set_defaults(auto_promote=True)
    a = p.parse_args(argv)
    summary = run_agentic_search(
        a.eval_day, budget=Budget(max_iters=a.max_iters), model=a.model,
        W=a.W, margin=a.margin, tracking_uri=a.tracking_uri, auto_promote=a.auto_promote)
    _print_summary(summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
