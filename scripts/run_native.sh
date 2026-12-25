#!/usr/bin/env bash
# Локальная проверка теми же двумя Python-окружениями без Docker.
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT="$PWD"
export PYTHONPATH=$ROOT HW5_ROOT=$ROOT HW5_DATA_DIR=$ROOT/data HW5_REPORT_DIR=$ROOT/reports
export ML_PYTHON=$ROOT/.venv/bin/python OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
export AIRFLOW_HOME="$ROOT/.runtime/airflow" AIRFLOW__CORE__DAGS_FOLDER="$ROOT/dags" AIRFLOW__CORE__LOAD_EXAMPLES=False AIRFLOW__CORE__EXECUTOR=SequentialExecutor
export MLFLOW_TRACKING_URI=http://127.0.0.1:5000 MLFLOW_HTTP_REQUEST_MAX_RETRIES=1
export TRAFFIC_TOKEN="${TRAFFIC_TOKEN:?Set a local traffic token}"
mkdir -p .runtime reports data
.venv/bin/mlflow server --host 127.0.0.1 --port 5000 --workers 2 --backend-store-uri "sqlite:///$ROOT/.runtime/mlflow.db" --serve-artifacts --artifacts-destination "$ROOT/.runtime/artifacts" > .runtime/mlflow-native.log 2>&1 &
mlflow_pid=$!
flask_pid=""
airflow_pid=""
trap 'kill "$mlflow_pid" ${flask_pid:-} ${airflow_pid:-} 2>/dev/null || true' EXIT
for i in {1..60}; do if curl -fsS http://127.0.0.1:5000/health >/dev/null 2>&1; then break; fi; sleep 1; done
curl -fsS http://127.0.0.1:5000/health
.venv/bin/python -m src.cli prepare
if [ ! -f reports/model_a.json ]; then .venv/bin/python -m src.cli baseline 2>&1 | tee reports/baseline.log; fi
.airflow-venv/bin/airflow db migrate > reports/airflow_db.log 2>&1
.airflow-venv/bin/airflow dags test titanic_retraining 2026-01-03 --conf '{"scenario":"control"}' 2>&1 | tee reports/airflow_control.log
.airflow-venv/bin/airflow dags test titanic_retraining 2026-01-04 --conf '{"scenario":"drift"}' 2>&1 | tee reports/airflow_drift.log
.venv/bin/python -m api.app > .runtime/flask.log 2>&1 &
flask_pid=$!
for i in {1..60}; do if curl -fsS http://127.0.0.1:8000/health >/dev/null 2>&1; then break; fi; sleep 1; done
curl -fsS http://127.0.0.1:8000/health
.venv/bin/python -m scripts.ab_test 2>&1 | tee reports/ab_run.log
.venv/bin/python -m pytest -q 2>&1 | tee reports/pytest.log
# Capture native screenshots only when local capture script is available.
if [ -f .runtime/capture.py ]; then
  .airflow-venv/bin/airflow dags reserialize > .runtime/serialize.log 2>&1
  .airflow-venv/bin/airflow users create --username viewer --firstname Viewer --lastname Demo --role Admin --email viewer@example.invalid --password screenshot-only > .runtime/web-user.log 2>&1 || true
  .airflow-venv/bin/airflow webserver --port 8080 > .runtime/web.log 2>&1 &
  airflow_pid=$!
  for i in {1..50}; do if curl -fsS http://127.0.0.1:8080/health >/dev/null 2>&1; then break; fi; sleep 1; done
  python .runtime/capture.py
fi
