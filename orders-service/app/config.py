"""Configuration and secrets of the Orders API.

Non-sensitive settings come from environment variables (.env).
Secrets come ONLY from files mounted by Docker Compose at /run/secrets/.
"""

import os
from pathlib import Path

SECRETS_DIR = Path(os.getenv("SECRETS_DIR", "/run/secrets"))


def read_secret(name: str) -> str:
    """Read a Docker secret; fail fast with an explicit message if absent."""
    path = SECRETS_DIR / name
    try:
        value = path.read_text().strip()
    except OSError as exc:
        raise RuntimeError(
            f"Secret '{name}' is not mounted at {path} - refusing to start."
        ) from exc
    if not value:
        raise RuntimeError(f"Secret '{name}' at {path} is empty - refusing to start.")
    return value


# --- non-sensitive configuration ------------------------------------------
POSTGRES_USER = os.getenv("POSTGRES_USER", "orders")
POSTGRES_DB = os.getenv("POSTGRES_DB", "orders")
POSTGRES_HOST = os.getenv("POSTGRES_HOST", "postgres")
POSTGRES_PORT = int(os.getenv("POSTGRES_PORT", "5432"))

FORECAST_URL = os.getenv("FORECAST_URL", "http://forecast-api:8001")
FORECAST_TIMEOUT = float(os.getenv("FORECAST_TIMEOUT", "3.0"))

ACCESS_TOKEN_EXPIRE_MINUTES = int(os.getenv("ACCESS_TOKEN_EXPIRE_MINUTES", "30"))
JWT_ALGORITHM = "HS256"

# --- Practice 3: task queue and batch processing --------------------------
REDIS_HOST = os.getenv("REDIS_HOST", "redis")
REDIS_PORT = int(os.getenv("REDIS_PORT", "6379"))
BATCH_MAX_ITEMS = int(os.getenv("BATCH_MAX_ITEMS", "50"))
PRICING_MAX_TRIES = int(os.getenv("PRICING_MAX_TRIES", "4"))      # 1 attempt + 3 retries
PRICING_RETRY_DELAY = float(os.getenv("PRICING_RETRY_DELAY", "2"))  # seconds, x try number
PRICING_JOB_TIMEOUT = int(os.getenv("PRICING_JOB_TIMEOUT", "30"))  # seconds per job

# Property parameters that are model features (a change triggers re-pricing).
FORECAST_FIELDS = (
    "gr_liv_area",
    "total_bsmt_sf",
    "garage_area",
    "year_built",
    "overall_qual",
    "ms_zoning",
)

# --- Practice 4 (bonus): data drift monitoring ------------------------------
MODEL_NAME = os.getenv("MODEL_NAME", "house-price")
MODEL_ALIAS = os.getenv("MODEL_ALIAS", "prod")
DRIFT_EVERY_MINUTES = int(os.getenv("DRIFT_EVERY_MINUTES", "60"))
DRIFT_SHARE_THRESHOLD = float(os.getenv("DRIFT_SHARE_THRESHOLD", "0.5"))
DRIFT_WINDOW_HOURS = int(os.getenv("DRIFT_WINDOW_HOURS", "24"))
DRIFT_MIN_ROWS = int(os.getenv("DRIFT_MIN_ROWS", "10"))
DRIFT_EXPERIMENT = os.getenv("DRIFT_EXPERIMENT", "monitoring")
