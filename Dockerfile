FROM python:3.11.11-slim-bookworm
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
    HW5_ROOT=/app ML_PYTHON=/opt/ml/bin/python \
    HW5_DATA_DIR=/app/data HW5_REPORT_DIR=/app/reports
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 git curl gcc g++ \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY pyproject.toml poetry.lock ./
RUN python -m venv /opt/ml && /opt/ml/bin/pip install --no-cache-dir poetry==2.2.1 \
    && VIRTUAL_ENV=/opt/ml PATH=/opt/ml/bin:$PATH POETRY_VIRTUALENVS_CREATE=false /opt/ml/bin/poetry install --no-interaction
RUN python -m venv /opt/airflow \
    && /opt/airflow/bin/pip install --no-cache-dir apache-airflow==2.10.5 \
      --constraint https://raw.githubusercontent.com/apache/airflow/constraints-2.10.5/constraints-3.11.txt
COPY src src
COPY api api
COPY scripts scripts
COPY dags dags
COPY tests tests
ENV PATH=/opt/ml/bin:/opt/airflow/bin:$PATH
