# Quickstart driver for the hotel-conversion pipeline. Run `make` (or `make help`) to list targets.
# Phase 1 = `make venv`, Phase 2 = `make up`. `make quickstart` chains venv→up→seed→reconcile→predict.

COMPOSE := docker compose -f serving/docker-compose.yml
PY      := .venv/bin/python
MLFLOW  := MLFLOW_TRACKING_URI=http://localhost:5000
TOKEN   ?= local-dev-admin-token
DAY     ?= 45
PCT     ?= 50
METRIC  ?= log_loss
EVAL_DAY ?= 46
MARGIN  ?= 0.01
ITERS   ?= 6
# Optional A/B period: `make ab FROM=43 TO=47` pools days 43..47; unset => single-day DAY.

.DEFAULT_GOAL := help
.PHONY: help venv up down down-clean seed reconcile predict bootstrap drift-sim challenger split ab-traffic ab ab-demo promote rollback airflow ps logs agentic code-agent quickstart

help:  ## show available targets
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | \
		awk 'BEGIN{FS=":.*?## "}{printf "  \033[36m%-12s\033[0m %s\n", $$1, $$2}'

venv:  ## Phase 1 — create .venv + install host deps (uv if available, else pip)
	@if command -v uv >/dev/null 2>&1; then \
		echo "⚡ using uv"; \
		uv venv .venv --python 3.11; \
		uv pip install --python .venv/bin/python -r requirements-dev.txt; \
	else \
		echo "uv not found — falling back to python venv + pip"; \
		python3 -m venv .venv; \
		.venv/bin/pip install -q --upgrade pip; \
		.venv/bin/pip install -r requirements-dev.txt; \
	fi
	@echo "✅ venv ready — activate with: source .venv/bin/activate"

up:  ## Phase 2 — build + start the stack, wait until MLflow + Triton are healthy
	$(COMPOSE) up -d --build
	@echo "⏳ waiting for mlflow + triton ..."
	@for i in $$(seq 1 60); do \
		ml=$$(curl -s -o /dev/null -w '%{http_code}' http://localhost:5000/health); \
		tr=$$(curl -s -o /dev/null -w '%{http_code}' http://localhost:8000/v2/health/ready); \
		if [ "$$ml" = "200" ] && [ "$$tr" = "200" ]; then echo "✅ READY (mlflow + triton = 200)"; break; fi; \
		sleep 3; \
	done
	@echo "ℹ️  Airflow is also starting (Postgres + scheduler + webserver, ~1 min) — run 'make airflow' when you need the DAGs."

down:  ## stop the stack (keep data volumes)
	$(COMPOSE) down

down-clean:  ## stop the stack + WIPE volumes (fresh MLflow/registry)
	$(COMPOSE) down -v

seed:  ## register model_v0 -> ONNX (parity-checked) -> version 1, alias @champion
	$(MLFLOW) $(PY) serving/seed_registry.py

reconcile:  ## load @champion (and @challenger, if set) into Triton
	$(COMPOSE) exec -T model-sync python sync.py reconcile

predict:  ## fire a sample /predict against the gateway
	@curl -s -X POST localhost:8080/predict -H 'Content-Type: application/json' \
		-d '{"search_id":"P0010000","price_ratio":0.80,"lead_time_days":19,"star_rating":4,"promo_flag":0,"day_of_week":4,"device":"mobile","market":"ID"}'; echo

bootstrap: seed reconcile predict  ## Phase 3 — seed @champion, load into Triton, verify /predict
	@echo "✅ bootstrap complete — champion is serving on :8080"

drift-sim:  ## run the 60-day drift simulation (logs to MLflow, drift flags ~day 31)
	$(MLFLOW) $(PY) monitoring/run_simulation.py

challenger:  ## A/B setup 1/3 — train a different-algo (HistGB) challenger -> @challenger + load into Triton
	$(MLFLOW) $(PY) orchestration/register_challenger.py
	$(COMPOSE) exec -T model-sync python sync.py reconcile
	@echo "✅ @challenger registered + loaded — next: make split PCT=50"

split:  ## A/B setup 2/3 — set the gateway traffic split (usage: make split PCT=50)
	@curl -s -H "Authorization: Bearer $(TOKEN)" -X POST localhost:8080/admin/split \
		-H 'Content-Type: application/json' -d '{"challenger_pct":$(PCT)}'; echo

ab-traffic:  ## A/B setup 3/3 — replay stream day(s) through /predict -> dual-variant logs (usage: make ab-traffic DAY=45 | FROM=43 TO=47)
	$(PY) monitoring/replay_traffic.py $(if $(FROM),--from-day $(FROM) --to-day $(TO),--day $(DAY))

ab:  ## A/B analysis + significance -> MLflow (usage: make ab DAY=45 | make ab FROM=43 TO=47 METRIC=conversion [LOG=...])
	$(MLFLOW) $(PY) monitoring/ab_analysis.py \
		$(if $(FROM),--from-day $(FROM) --to-day $(TO),--day $(DAY)) \
		--decision-metric $(METRIC) --intended-challenger-pct $(PCT) \
		$(if $(LOG),--log-path "$(LOG)",)

ab-demo: challenger split ab-traffic ab  ## one-shot A/B: challenger -> split -> traffic -> measure
	@echo "✅ A/B demo complete — see MLflow 'ab-experiments' at :5000 (per-variant log-loss + SRM)"

agentic:  ## #4 run the agentic search for a drift escalation (needs ANTHROPIC_AUTH_TOKEN + ANTHROPIC_BASE_URL; usage: make agentic EVAL_DAY=46)
	$(MLFLOW) $(PY) agentic/agent.py --eval-day $(EVAL_DAY) --margin $(MARGIN) --max-iters $(ITERS)

code-agent:  ## #4 code loop — sandboxed PR-proposing agent (needs ANTHROPIC_* env; usage: make code-agent TASK="...")
	@test -n "$(TASK)" || { echo 'usage: make code-agent TASK="what to improve"'; exit 1; }
	$(PY) agentic/code_loop/agent.py "$(TASK)"

promote:  ## promote @challenger -> @champion (needs a @challenger loaded)
	@curl -s -H "Authorization: Bearer $(TOKEN)" -X POST localhost:8080/admin/promote; echo

rollback:  ## roll @champion back to a prior version
	@curl -s -H "Authorization: Bearer $(TOKEN)" -X POST localhost:8080/admin/rollback; echo

airflow:  ## wait for the Airflow UI, unpause both DAGs, print URL + creds
	@echo "⏳ waiting for airflow webserver (:8081) ..."
	@for i in $$(seq 1 60); do \
		code=$$(curl -s -o /dev/null -w '%{http_code}' http://localhost:8081/health); \
		if [ "$$code" = "200" ]; then echo "✅ airflow UI ready"; break; fi; \
		sleep 4; \
	done
	-@docker exec hotel-conversion-serving-airflow-scheduler-1 airflow dags unpause hotel_conversion_drift_monitor >/dev/null 2>&1
	-@docker exec hotel-conversion-serving-airflow-scheduler-1 airflow dags unpause hotel_conversion_retraining >/dev/null 2>&1
	-@docker exec hotel-conversion-serving-airflow-scheduler-1 airflow dags unpause hotel_conversion_agentic >/dev/null 2>&1
	-@docker exec hotel-conversion-serving-airflow-scheduler-1 airflow dags unpause hotel_conversion_agentic_weekly >/dev/null 2>&1
	-@docker exec hotel-conversion-serving-airflow-scheduler-1 airflow dags unpause hotel_conversion_code_agent_weekly >/dev/null 2>&1
	@echo "🌐 Airflow UI: http://localhost:8081   (admin / admin)"
	@echo "   DAGs: hotel_conversion_drift_monitor, hotel_conversion_retraining,"
	@echo "         hotel_conversion_agentic_weekly (@weekly model loop -> stages @challenger),"
	@echo "         hotel_conversion_code_agent_weekly (@weekly code loop -> opens a PR)"
	@echo "   Trigger w/ config, e.g.  {\"eval_day\": 32}   (both weekly loops need ANTHROPIC_* env at 'make up')"

ps:  ## show stack status
	$(COMPOSE) ps

logs:  ## tail stack logs
	$(COMPOSE) logs -f --tail 50

quickstart: venv up seed reconcile predict  ## one-shot: venv -> up -> seed -> reconcile -> predict
	@echo "✅ quickstart complete — champion serving on :8080, MLflow UI on :5000"
