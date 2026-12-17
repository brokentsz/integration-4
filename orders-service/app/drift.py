"""Bonus (Practice 4, R4): periodic data drift monitoring.

Scheduled as an ARQ cron job in the existing Practice 3 task queue.
Reference: reference_data.parquet of the run behind models:/<name>@<alias>.
Current:   feature columns of orders created within the last 24 hours.
Result:    Evidently report (HTML + JSON) and drift metrics logged to the
           "monitoring" experiment; exceeding the threshold -> run tag
           drift_detected=true and a WARNING in the logs.
"""

import logging
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

import mlflow
import pandas as pd
from evidently import Report
from evidently.presets import DataDriftPreset
from mlflow import MlflowClient
from sqlalchemy import select

from . import config
from .database import SessionLocal
from .models import Order

logger = logging.getLogger("drift-monitor")

COLUMNS = {
    "gr_liv_area": "GrLivArea",
    "total_bsmt_sf": "TotalBsmtSF",
    "garage_area": "GarageArea",
    "year_built": "YearBuilt",
    "overall_qual": "OverallQual",
    "ms_zoning": "MSZoning",
}
NUMERIC = ["GrLivArea", "TotalBsmtSF", "GarageArea", "YearBuilt", "OverallQual"]


def _current_orders() -> pd.DataFrame:
    since = datetime.now(timezone.utc) - timedelta(hours=config.DRIFT_WINDOW_HOURS)
    with SessionLocal() as db:
        rows = db.execute(
            select(*[getattr(Order, c) for c in COLUMNS]).where(Order.created_at >= since)
        ).all()
    df = pd.DataFrame(rows, columns=list(COLUMNS)).rename(columns=COLUMNS)
    df[NUMERIC] = df[NUMERIC].astype("float64")
    return df


def _drift_summary(snapshot) -> dict:
    """Extract the share/count of drifted columns from the Evidently snapshot."""
    summary = {"share": None, "count": None, "columns": {}}
    for metric in snapshot.dict().get("metrics", []):
        name = metric.get("metric_name") or metric.get("metric_id", "")
        value = metric.get("value")
        if name.startswith("DriftedColumnsCount") and isinstance(value, dict):
            summary["share"] = float(value.get("share"))
            summary["count"] = float(value.get("count"))
        elif name.startswith("ValueDrift") and not isinstance(value, dict):
            column = metric.get("config", {}).get("column") or name
            summary["columns"][str(column)] = float(value)
    return summary


def run_drift_check() -> dict:
    client = MlflowClient()
    mv = client.get_model_version_by_alias(config.MODEL_NAME, config.MODEL_ALIAS)
    ref_path = mlflow.artifacts.download_artifacts(
        run_id=mv.run_id, artifact_path="reference_data.parquet"
    )
    reference = pd.read_parquet(ref_path)
    current = _current_orders()

    mlflow.set_experiment(config.DRIFT_EXPERIMENT)
    with mlflow.start_run(run_name=f"drift-{datetime.now(timezone.utc):%Y%m%d-%H%M}") as run:
        mlflow.set_tags({
            "model_name": config.MODEL_NAME,
            "model_alias": config.MODEL_ALIAS,
            "model_version": mv.version,
            "reference_run_id": mv.run_id,
        })
        mlflow.log_params({
            "window_hours": config.DRIFT_WINDOW_HOURS,
            "threshold_share": config.DRIFT_SHARE_THRESHOLD,
        })
        mlflow.log_metrics({"reference_rows": len(reference), "current_rows": len(current)})

        if len(current) < config.DRIFT_MIN_ROWS:
            mlflow.set_tag("status", "skipped_not_enough_data")
            logger.info("drift check skipped: %s orders in window (< %s)", len(current), config.DRIFT_MIN_ROWS)
            return {"status": "skipped", "current_rows": len(current)}

        snapshot = Report([DataDriftPreset()]).run(
            current_data=current[reference.columns], reference_data=reference
        )
        with tempfile.TemporaryDirectory() as tmp:
            html, js = Path(tmp) / "drift_report.html", Path(tmp) / "drift_report.json"
            snapshot.save_html(str(html))
            snapshot.save_json(str(js))
            mlflow.log_artifact(str(html))
            mlflow.log_artifact(str(js))

        summary = _drift_summary(snapshot)
        share = summary["share"] if summary["share"] is not None else 0.0
        mlflow.log_metrics({
            "share_of_drifted_features": share,
            "n_drifted_features": summary["count"] or 0.0,
            **{f"drift_score_{c}": v for c, v in summary["columns"].items()},
        })
        detected = share > config.DRIFT_SHARE_THRESHOLD
        mlflow.set_tags({"status": "ok", "drift_detected": str(detected).lower()})

    if detected:
        logger.warning(
            "DATA DRIFT DETECTED: share_of_drifted_features=%.2f > threshold=%.2f "
            "(model v%s, %s current orders, run %s)",
            share, config.DRIFT_SHARE_THRESHOLD, mv.version, len(current), run.info.run_id,
        )
    else:
        logger.info(
            "drift check ok: share_of_drifted_features=%.2f <= %.2f (model v%s, %s orders)",
            share, config.DRIFT_SHARE_THRESHOLD, mv.version, len(current),
        )
    return {"status": "ok", "share": share, "drift_detected": detected, "run_id": run.info.run_id}
