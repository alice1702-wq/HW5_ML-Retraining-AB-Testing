#!/usr/bin/env bash
# Запуск в новом чистом checkout; локальный токен задаётся через .env.
set -euo pipefail
mkdir -p reports
# Каталог в свежем checkout доступен контейнерам.
docker compose config -q
docker compose up --build -d --wait mlflow airflow
docker compose run --rm job python -m src.cli prepare
docker compose run --rm job python -m src.cli baseline
docker compose exec -T airflow /opt/airflow/bin/airflow dags test titanic_retraining 2026-01-01 --conf '{"scenario":"control"}' 2>&1 | tee reports/airflow_control.log
docker compose exec -T airflow /opt/airflow/bin/airflow dags test titanic_retraining 2026-01-02 --conf '{"scenario":"drift"}' 2>&1 | tee reports/airflow_drift.log
docker compose --profile ab up -d --wait flask
docker compose run --rm job python -m scripts.ab_test 2>&1 | tee reports/ab_run.log
docker compose run --rm job pytest -q 2>&1 | tee reports/pytest.log
docker compose --profile ab ps | tee reports/docker_ps.log
