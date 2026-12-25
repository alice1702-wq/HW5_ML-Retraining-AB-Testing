# GitHub Actions — проверка Docker

[Запуск №1](https://github.com/alice1702-wq/HW5_ML-Retraining-AB-Testing/actions/runs/51803788546) завершился успешно. Сквозная команда `bash scripts/run_compose.sh` выполнена в чистом окружении GitHub. Все три контейнера были healthy, 5 автоматических тестов прошли за 2,51 с. Метрики A/B и решение KEEP совпали с нативным прогоном (время ответа изменилось).

Фактический фрагмент лога `docker compose ps`:

```text
2026-12-25T15:06:25.1684972Z NAME                                     IMAGE                COMMAND                  SERVICE   CREATED              STATUS                        PORTS
2026-12-25T15:06:25.1687075Z hw5_ml-retraining-ab-testing-airflow-1   hw5-pipeline:local   "/opt/airflow/bin/ai…"   airflow   About a minute ago   Up About a minute (healthy)   127.0.0.1:8080->8080/tcp
2026-12-25T15:06:25.1688062Z hw5_ml-retraining-ab-testing-flask-1     hw5-pipeline:local   "python -m api.app"      flask     32 seconds ago       Up 31 seconds (healthy)       127.0.0.1:8000->8000/tcp
2026-12-25T15:06:25.1689081Z hw5_ml-retraining-ab-testing-mlflow-1    hw5-pipeline:local   "mlflow server --hos…"   mlflow    About a minute ago   Up About a minute (healthy)   127.0.0.1:5000->5000/tcp
```

Дополнительная попытка сделать скриншоты из CI не удалась из-за неподдерживаемой версии Ubuntu в Playwright; она не влияет на результат запуска. Снимки интерфейсов сделаны отдельно на работающем нативном пайплайне.
