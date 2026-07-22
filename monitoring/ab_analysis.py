"""
ab_analysis.py — A/B outcome analysis with significance testing, logged to MLflow (Deliverable #1).

Reads the gateway's prediction log (JSONL), joins it to the true labels for a production-stream
day OR a day RANGE (an experiment "period"), and computes per-variant OUTCOME metrics — log-loss
(the model objective), AUC, Brier, conversion rate — then runs the two significance tests a real
A/B needs:

  1. SRM guardrail — chi-square on the observed champion/challenger assignment counts vs the
     intended split. This is a DATA-QUALITY alarm ("did randomization work?"), NOT the treatment
     test. p < 0.001 => the experiment is broken; discard it.
  2. Treatment tests on the primary metric:
       - conversion (the business OEC): two-proportion z-test -> p-value + 95% CI on the lift.
       - log-loss  (the model objective): Welch t-test on per-request loss + a bootstrap 95% CI
         on the mean difference (robust to the heavy right tail of per-row loss).
     A --decision-metric picks which one drives the WINS/LOSES/INCONCLUSIVE verdict at --alpha.

Honest note for this offline replay: the label `converted` is FIXED per search_id in the stream
CSV — it does NOT depend on which variant scored the row. So a conversion *difference* between
variants here reflects only random assignment noise, not a causal uplift (and SRM should confirm
the split is clean). The metric that genuinely separates the two models on this data is the
predictive-quality metric (log-loss / AUC / Brier) — hence the default --decision-metric log_loss,
matching the drift/retrain gate objective. In a live experiment where the model changes what users
see, conversion becomes the causal OEC and the same z-test applies.

Everything is logged to MLflow under `ab-experiments`, one run per champion/challenger pairing,
metrics at step=<end day>, so comparisons chart over time in the same UI as the drift metrics.
This is the "outcome layer" from the write-up; in production it runs as a scheduled Airflow job
once labels arrive. Reuse (do NOT reinvent): helper_functions.compute_loss.

CLI:
    python monitoring/ab_analysis.py --day 45
    python monitoring/ab_analysis.py --from-day 40 --to-day 50 --decision-metric conversion
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from helper_functions import compute_loss  # noqa: E402

AB_EXPERIMENT = "ab-experiments"
DEFAULT_LOG_PATH = os.path.join(_REPO_ROOT, "serving", "prediction_logs", "predictions.jsonl")
DEFAULT_DATA_DIR = os.path.join(_REPO_ROOT, "candidate_data", "production_stream")
DEFAULT_TRACKING_URI = os.environ.get("MLFLOW_TRACKING_URI", "http://localhost:5000")

_ALPHA = 0.05
_LOGLOSS_EPS = 1e-15  # match sklearn log_loss clipping so per-row mean ~= compute_loss


def _load_predictions(log_path: str):
    """Load the JSONL prediction log; dedupe by search_id (keep the LAST record) so re-running a
    replay — which appends fresh lines for the same search_ids — never double-counts a row."""
    import pandas as pd
    rows = []
    with open(log_path) as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    if not rows:
        raise SystemExit(f"[ab_analysis] no prediction records in {log_path}")
    df = pd.DataFrame(rows)
    return df.drop_duplicates(subset="search_id", keep="last")


def _load_labels(data_dir: str, days: list[int]):
    """Concatenate [search_id, converted] labels for every day in the period."""
    import pandas as pd
    frames = []
    for d in days:
        path = os.path.join(data_dir, f"day_{d:03d}.csv")
        frames.append(pd.read_csv(path)[["search_id", "converted"]])
    return pd.concat(frames, ignore_index=True)


def _per_row_logloss(y, p):
    """Per-request binary cross-entropy (clipped like sklearn), for the two-sample tests."""
    import numpy as np
    p = np.clip(np.asarray(p, dtype=float), _LOGLOSS_EPS, 1 - _LOGLOSS_EPS)
    y = np.asarray(y, dtype=float)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def _two_proportion_ztest(x1: int, n1: int, x2: int, n2: int):
    """Champion (1) vs challenger (2) conversion. Returns
    (lift = p2 - p1, z, two-sided p, (ci_lo, ci_hi)) — pooled SE for the test, unpooled for the CI."""
    from scipy.stats import norm
    if n1 == 0 or n2 == 0:
        return None
    p1, p2 = x1 / n1, x2 / n2
    lift = p2 - p1
    p_pool = (x1 + x2) / (n1 + n2)
    se_pool = math.sqrt(p_pool * (1 - p_pool) * (1 / n1 + 1 / n2))
    z = lift / se_pool if se_pool > 0 else 0.0
    pval = float(2 * (1 - norm.cdf(abs(z))))
    se_ci = math.sqrt(p1 * (1 - p1) / n1 + p2 * (1 - p2) / n2)
    return lift, float(z), pval, (lift - 1.96 * se_ci, lift + 1.96 * se_ci)


def _logloss_significance(loss_champ, loss_chal, *, n_boot: int, seed: int):
    """Two-sample comparison of per-request log-loss. Statistic = mean(chal) - mean(champ)
    (negative => challenger better). Welch t-test p-value + bootstrap 95% CI on the mean diff."""
    import numpy as np
    from scipy.stats import ttest_ind
    a, b = np.asarray(loss_champ), np.asarray(loss_chal)
    delta = float(b.mean() - a.mean())
    pval = float(ttest_ind(b, a, equal_var=False).pvalue) if len(a) and len(b) else None
    rng = np.random.default_rng(seed)
    diffs = np.empty(n_boot)
    for i in range(n_boot):
        diffs[i] = rng.choice(b, len(b), replace=True).mean() - rng.choice(a, len(a), replace=True).mean()
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return delta, pval, (float(lo), float(hi))


def _verdict(decision_metric: str, *, conv, logloss, alpha: float) -> tuple[str, str]:
    """Return (verdict, human note). conv/logloss are the test result tuples (or None)."""
    if decision_metric == "conversion":
        if conv is None:
            return "INCONCLUSIVE", "no dual-variant conversion data"
        lift, _z, pval, (lo, hi) = conv
        better = lift > 0  # challenger converts higher
        sig = pval < alpha
        crosses0 = lo <= 0 <= hi
    else:  # log_loss (default): lower is better
        if logloss is None:
            return "INCONCLUSIVE", "no dual-variant log-loss data"
        delta, pval, (lo, hi) = logloss
        better = delta < 0  # challenger lower loss
        sig = (pval is not None) and (pval < alpha)
        crosses0 = lo <= 0 <= hi
    if sig and better:
        return "CHALLENGER WINS", "significant improvement on the decision metric — promote candidate"
    if sig and not better:
        return "CHALLENGER LOSES", "significant regression on the decision metric — keep champion"
    note = "effect not distinguishable from zero at this N"
    if crosses0:
        note += " (CI includes 0 — extend the period / increase traffic to gain power)"
    return "INCONCLUSIVE", note


def _ab_run_id(client, experiment: str, champ_v: str, chal_v: str, create: bool):
    """Find (or create) the persistent run for this champion/challenger pairing."""
    exp = client.get_experiment_by_name(experiment)
    exp_id = exp.experiment_id if exp else (client.create_experiment(experiment) if create else None)
    if exp_id is None:
        return None
    tag = f"champion_v{champ_v}__challenger_v{chal_v}"
    runs = client.search_runs([exp_id], filter_string=f"tags.ab_pairing = '{tag}'", max_results=1)
    if runs:
        return runs[0].info.run_id
    if not create:
        return None
    run = client.create_run(exp_id, tags={"ab_pairing": tag, "mlflow.runName": tag})
    return run.info.run_id


def analyze_ab(from_day: int, to_day: int | None = None, *,
               tracking_uri: str = DEFAULT_TRACKING_URI, log_path: str = DEFAULT_LOG_PATH,
               data_dir: str = DEFAULT_DATA_DIR, experiment: str = AB_EXPERIMENT,
               intended_challenger_pct: float = 50.0, decision_metric: str = "log_loss",
               alpha: float = _ALPHA, n_boot: int = 2000, seed: int = 0) -> dict:
    """Join prediction log ⨝ labels over [from_day..to_day], compute per-variant metrics, run SRM +
    treatment significance tests, decide a verdict, and log to MLflow. Returns a summary dict."""
    import pandas as pd
    from sklearn.metrics import roc_auc_score, brier_score_loss
    from scipy.stats import chisquare

    to_day = to_day if to_day is not None else from_day
    days = list(range(from_day, to_day + 1))

    preds = _load_predictions(log_path)
    labels = _load_labels(data_dir, days)
    m = preds.merge(labels, on="search_id")
    if m.empty:
        raise SystemExit(f"[ab_analysis] no prediction rows join to day(s) {from_day}..{to_day} "
                         "labels (is the log from this period's traffic?)")

    per_variant, versions, rowdata = {}, {}, {}
    for variant, g in m.groupby("variant"):
        y, p = g["converted"].to_numpy(), g["proba"].to_numpy()
        per_variant[variant] = {
            "n": int(len(g)),
            "conversions": int(y.sum()),
            "log_loss": float(compute_loss(y, p)),
            "auc": float(roc_auc_score(y, p)) if len(set(y)) > 1 else None,
            "brier": float(brier_score_loss(y, p)),
            "conversion_rate": float(y.mean()),
        }
        versions[variant] = str(g["model_version"].iloc[0])
        rowdata[variant] = (y, p)

    champ, chal = per_variant.get("champion"), per_variant.get("challenger")

    # --- SRM guardrail (assignment health, NOT the treatment test) ---
    srm_p = None
    if champ and chal:
        obs = [champ["n"], chal["n"]]
        tot = sum(obs)
        exp = [tot * (100 - intended_challenger_pct) / 100.0, tot * intended_challenger_pct / 100.0]
        srm_p = float(chisquare(obs, exp).pvalue)

    # --- treatment significance tests ---
    conv = logloss = None
    if champ and chal:
        conv = _two_proportion_ztest(champ["conversions"], champ["n"],
                                     chal["conversions"], chal["n"])
        logloss = _logloss_significance(_per_row_logloss(*rowdata["champion"]),
                                        _per_row_logloss(*rowdata["challenger"]),
                                        n_boot=n_boot, seed=seed)
    verdict, note = _verdict(decision_metric, conv=conv, logloss=logloss, alpha=alpha)

    # --- log to MLflow (one run per pairing; metrics at step=to_day) ---
    from mlflow.tracking import MlflowClient
    client = MlflowClient(tracking_uri=tracking_uri)
    cv = versions.get("champion", "?"); mv = versions.get("challenger", "?")
    run_id = _ab_run_id(client, experiment, cv, mv, create=True)
    for k, v in {"champion_version": cv, "challenger_version": mv,
                 "intended_challenger_pct": str(intended_challenger_pct),
                 "period": f"{from_day}-{to_day}", "decision_metric": decision_metric,
                 "alpha": str(alpha), "verdict": verdict}.items():
        client.set_tag(run_id, k, v)
    for variant, stats in per_variant.items():
        for k, v in stats.items():
            if v is not None:
                client.log_metric(run_id, f"{variant}_{k}", float(v), step=to_day)
    if conv is not None:
        lift, z, cpv, (clo, chi) = conv
        for k, v in {"conversion_lift": lift, "conversion_z": z, "conversion_pvalue": cpv,
                     "conversion_ci_low": clo, "conversion_ci_high": chi}.items():
            client.log_metric(run_id, k, v, step=to_day)
    if logloss is not None:
        delta, lpv, (llo, lhi) = logloss
        client.log_metric(run_id, "logloss_delta", delta, step=to_day)
        if lpv is not None:
            client.log_metric(run_id, "logloss_pvalue", lpv, step=to_day)
        client.log_metric(run_id, "logloss_ci_low", llo, step=to_day)
        client.log_metric(run_id, "logloss_ci_high", lhi, step=to_day)
    if srm_p is not None:
        client.log_metric(run_id, "srm_pvalue", srm_p, step=to_day)
        client.log_metric(run_id, "challenger_wins",
                          1.0 if verdict == "CHALLENGER WINS" else 0.0, step=to_day)

    # --- readable report ---
    span = f"day {from_day}" if from_day == to_day else f"days {from_day}..{to_day} ({len(days)}d)"
    print(f"[ab_analysis] {span}  champion=v{cv}  challenger=v{mv}  "
          f"(logged to MLflow '{experiment}')")
    for variant in ("champion", "challenger"):
        s = per_variant.get(variant)
        if s:
            auc = f"{s['auc']:.3f}" if s['auc'] is not None else "n/a"
            print(f"    {variant:10s} n={s['n']:5d}  log_loss={s['log_loss']:.4f}  auc={auc}  "
                  f"brier={s['brier']:.4f}  conv={s['conversion_rate']:.3f} "
                  f"({s['conversions']}/{s['n']})")
    if srm_p is not None:
        print(f"    SRM p={srm_p:.3f} ({'valid split' if srm_p >= 0.001 else 'MISMATCH — discard'})")
    if conv is not None:
        lift, z, cpv, (clo, chi) = conv
        print(f"    conversion  lift(chal-champ)={lift:+.4f}  95%CI=[{clo:+.4f},{chi:+.4f}]  "
              f"p={cpv:.3f}")
    if logloss is not None:
        delta, lpv, (llo, lhi) = logloss
        pv = f"{lpv:.3f}" if lpv is not None else "n/a"
        print(f"    log_loss    delta(chal-champ)={delta:+.4f}  95%CI=[{llo:+.4f},{lhi:+.4f}]  "
              f"p={pv}  (lower is better)")
    print(f"    -> DECISION ({decision_metric}, α={alpha}): {verdict} — {note}")

    return {"period": (from_day, to_day), "champion_version": cv, "challenger_version": mv,
            "per_variant": per_variant, "srm_pvalue": srm_p, "conversion_test": conv,
            "logloss_test": logloss, "decision_metric": decision_metric, "verdict": verdict,
            "run_id": run_id}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="A/B outcome analysis with significance tests -> MLflow.")
    p.add_argument("--day", type=int, help="single production-stream day (shorthand for --from-day=--to-day)")
    p.add_argument("--from-day", type=int, help="first day of the experiment period")
    p.add_argument("--to-day", type=int, help="last day of the experiment period (inclusive)")
    p.add_argument("--decision-metric", choices=["log_loss", "conversion"], default="log_loss",
                   help="which metric drives the WINS/LOSES verdict (default log_loss)")
    p.add_argument("--alpha", type=float, default=_ALPHA, help="significance level (default 0.05)")
    p.add_argument("--tracking-uri", default=DEFAULT_TRACKING_URI)
    p.add_argument("--log-path", default=DEFAULT_LOG_PATH)
    p.add_argument("--intended-challenger-pct", type=float, default=50.0)
    a = p.parse_args(argv)

    if a.from_day is not None or a.to_day is not None:
        if a.from_day is None or a.to_day is None:
            p.error("use --from-day AND --to-day together (or --day for a single day)")
        from_day, to_day = a.from_day, a.to_day
    elif a.day is not None:
        from_day, to_day = a.day, a.day
    else:
        p.error("provide --day, or --from-day and --to-day")

    analyze_ab(from_day, to_day, tracking_uri=a.tracking_uri, log_path=a.log_path,
               intended_challenger_pct=a.intended_challenger_pct,
               decision_metric=a.decision_metric, alpha=a.alpha)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
