"""Forecast API: serving only (Practice 4).

The model is resolved from the MLflow registry at startup
(models:/<MODEL_NAME>@<MODEL_ALIAS>), loaded into memory and used for all
predictions. /health reports the registered version actually loaded.
A model replacement needs no image rebuild: retrain/register, reassign the
alias, restart this service.
"""

import json
import logging
import os
import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path

import mlflow
import pandas as pd
from fastapi import FastAPI
from mlflow import MlflowClient

from .schemas import PredictRequest, PredictResponse

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger("forecast-api")

MODEL_NAME = os.getenv("MODEL_NAME", "house-price")
MODEL_ALIAS = os.getenv("MODEL_ALIAS", "prod")

# API field -> model feature (exact Ames column names, see the signature).
FEATURE_MAP = {
    "gr_liv_area": "GrLivArea",
    "total_bsmt_sf": "TotalBsmtSF",
    "garage_area": "GarageArea",
    "year_built": "YearBuilt",
    "overall_qual": "OverallQual",
    "ms_zoning": "MSZoning",
}
NUMERIC = ["GrLivArea", "TotalBsmtSF", "GarageArea", "YearBuilt", "OverallQual"]


@asynccontextmanager
async def lifespan(app: FastAPI):
    client = MlflowClient()
    try:
        mv = client.get_model_version_by_alias(MODEL_NAME, MODEL_ALIAS)
    except Exception as exc:  # alias / model missing, registry unreachable
        # Fail fast: never serve without a resolvable model (R1.9).
        logger.critical(
            "FATAL: cannot resolve models:/%s@%s in the MLflow registry (%s): %s",
            MODEL_NAME, MODEL_ALIAS, mlflow.get_tracking_uri(), exc,
        )
        sys.exit(1)

    app.state.model = mlflow.pyfunc.load_model(f"models:/{MODEL_NAME}@{MODEL_ALIAS}")
    app.state.model_version = mv.version
    app.state.run_id = mv.run_id
    stats_path = mlflow.artifacts.download_artifacts(
        run_id=mv.run_id, artifact_path="data_stats.json"
    )
    app.state.data_stats = json.loads(Path(stats_path).read_text())
    logger.info(
        "model loaded: models:/%s@%s -> version %s (run %s)",
        MODEL_NAME, MODEL_ALIAS, mv.version, mv.run_id,
    )
    yield
    app.state.model = None


app = FastAPI(title="Forecast API", version="0.4.0", lifespan=lifespan)


@app.get("/health")
def health():
    """Reports the version resolved from the registry, not a literal."""
    return {
        "status": "ok",
        "model_name": MODEL_NAME,
        "model_alias": MODEL_ALIAS,
        "model_version": app.state.model_version,
    }


@app.get("/model/data-stats")
def data_stats():
    """Descriptive statistics of the training data of the SERVED version
    (artifact data_stats.json of the run behind the @alias)."""
    return app.state.data_stats


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    """Synchronous endpoint: FastAPI runs it in the thread pool, so CPU-bound
    inference does not block the event loop."""
    t0 = time.perf_counter()
    row = {FEATURE_MAP[k]: v for k, v in req.model_dump().items()}
    df = pd.DataFrame([row])
    df[NUMERIC] = df[NUMERIC].astype("float64")

    # The log1p/expm1 target transformation is inside the artifact: the
    # prediction is already in dollars (R2.3).
    price = float(app.state.model.predict(df)[0])
    latency_ms = round((time.perf_counter() - t0) * 1000, 2)
    logger.info("predict: %.2f USD (%.2f ms) model_version=%s", price, latency_ms, app.state.model_version)

    return PredictResponse(
        predicted_price=price,
        model_version=app.state.model_version,
        latency_ms=latency_ms,
    )
