#!/bin/sh
# The MLflow image does not implement the *_FILE convention, so the backend
# store URI is assembled at runtime from the Docker secret. The password is
# URL-encoded: base64 passwords may contain '/', '+', '=' which would break
# the URI. Nothing secret appears in docker-compose.yaml or the environment.
set -eu
PW=$(python -c "import urllib.parse; print(urllib.parse.quote(open('/run/secrets/db_password').read().strip(), safe=''))")
exec mlflow server --host 0.0.0.0 --port 5000 \
  --backend-store-uri "postgresql://${POSTGRES_USER}:${PW}@postgres:5432/mlflow" \
  --serve-artifacts --artifacts-destination /mlartifacts
