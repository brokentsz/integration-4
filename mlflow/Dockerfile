# Pinned MLflow server image + the PostgreSQL driver for the backend store
# (the official image ships without a PostgreSQL driver; psycopg2 is the
# driver MLflow is tested with - psycopg3 breaks its experiment_id queries). Same MLflow version as uv.lock.
FROM ghcr.io/mlflow/mlflow:v3.1.0
RUN pip install --no-cache-dir "psycopg2-binary==2.9.10"
COPY start.sh /start.sh
