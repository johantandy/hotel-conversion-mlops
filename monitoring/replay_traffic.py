"""
replay_traffic.py — replay a production-stream day through the gateway /predict to generate
real dual-variant traffic for the A/B walkthrough.

Each row of day_{DAY}.csv is POSTed to the gateway (the SAME served path production uses), so the
gateway assigns a champion/challenger variant (deterministic hash of search_id vs the current
split) and logs one prediction record per request to serving/prediction_logs/predictions.jsonl.
`ab_analysis.py --day DAY` then joins that log to the day's labels and measures per-variant outcomes.

Prints the realized variant split so you can eyeball it against the intended --split. Usage:

    python monitoring/replay_traffic.py --day 45 [--gateway http://localhost:8080]
    python monitoring/replay_traffic.py --from-day 43 --to-day 47   # a whole A/B period
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.request
from collections import Counter

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
_DATA_DIR = os.path.join(_REPO_ROOT, "candidate_data", "production_stream")
_FEATURES = ("price_ratio", "lead_time_days", "star_rating", "promo_flag", "day_of_week")
_CATS = ("device", "market")


def _post(gateway: str, body: dict) -> dict:
    req = urllib.request.Request(
        gateway.rstrip("/") + "/predict",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"}, method="POST",
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _replay_day(gateway: str, day: int, limit: int, variants: Counter, versions: Counter) -> tuple[int, int]:
    """Replay one day's rows through /predict; fold results into the shared counters. Returns
    (sent, errors) for the day."""
    import pandas as pd
    df = pd.read_csv(os.path.join(_DATA_DIR, f"day_{day:03d}.csv"))
    if limit:
        df = df.head(limit)
    sent = errors = 0
    for _, r in df.iterrows():
        body = {"search_id": str(r["search_id"])}
        body.update({f: float(r[f]) for f in _FEATURES})
        body.update({c: str(r[c]) for c in _CATS})
        try:
            resp = _post(gateway, body)
            variants[resp.get("variant", "?")] += 1
            versions[str(resp.get("model_version", "?"))] += 1
            sent += 1
        except Exception as e:  # keep going; report at the end
            errors += 1
            if errors <= 3:
                print(f"[replay]   day {day} request failed: {type(e).__name__}: {e}")
    print(f"[replay] day={day}  sent={sent}  errors={errors}")
    return sent, errors


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Replay stream day(s) through the gateway /predict.")
    p.add_argument("--day", type=int, help="single day (shorthand for --from-day=--to-day)")
    p.add_argument("--from-day", type=int, help="first day of the period")
    p.add_argument("--to-day", type=int, help="last day of the period (inclusive)")
    p.add_argument("--gateway", default=os.environ.get("GATEWAY_URL", "http://localhost:8080"))
    p.add_argument("--limit", type=int, default=0, help="cap rows PER DAY (0 = all)")
    a = p.parse_args(argv)

    if a.from_day is not None or a.to_day is not None:
        if a.from_day is None or a.to_day is None:
            p.error("use --from-day AND --to-day together (or --day for a single day)")
        days = list(range(a.from_day, a.to_day + 1))
    elif a.day is not None:
        days = [a.day]
    else:
        p.error("provide --day, or --from-day and --to-day")

    variants, versions, sent, errors = Counter(), Counter(), 0, 0
    for d in days:
        s, e = _replay_day(a.gateway, d, a.limit, variants, versions)
        sent += s
        errors += e

    span = f"day {days[0]}" if len(days) == 1 else f"days {days[0]}..{days[-1]} ({len(days)}d)"
    print(f"[replay] TOTAL {span}  sent={sent}  errors={errors}")
    tot = sum(variants.values()) or 1
    top = variants.most_common()
    for i, (v, n) in enumerate(top):
        tail = f"  versions={dict(versions)}" if i == 0 else ""
        print(f"    variant={v:10s} n={n:5d} ({100*n/tot:5.1f}%){tail}")
    if "challenger" not in variants:
        print("[replay] NOTE: no challenger traffic — is @challenger loaded (make reconcile) and "
              "the split > 0 (make split PCT=50)?")
    measure = f"make ab DAY={days[0]}" if len(days) == 1 else f"make ab FROM={days[0]} TO={days[-1]}"
    print(f"[replay] now measure:  {measure}")
    return 0 if errors == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
