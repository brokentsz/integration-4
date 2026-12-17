"""ARQ worker: deferred pricing of orders (Practice 3, variant B).

Run as a separate Compose service:  arq app.worker.WorkerSettings

Reliability properties
* the job receives only ``order_id`` and always reads the CURRENT order from
  the database, then UPDATEs it in place: re-running a job never creates a
  duplicate and always converges to the correct state (idempotency);
* transient errors (connection refused, timeout, 5xx) are retried with a
  linear backoff up to PRICING_MAX_TRIES attempts; then the order is "failed";
* a job for a deleted order finishes successfully without doing anything;
* the job lives in Redis, so it survives a restart of the worker.
"""

import asyncio
import logging
import time

from arq import Retry, cron
from arq.connections import RedisSettings

from . import config
from .database import SessionLocal
from .forecast import (
    ForecastRejected,
    ForecastUnavailable,
    new_client,
    request_prediction,
)
from .migrations import run_migrations
from .models import Order

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger("orders-worker")


def _load_payload(order_id: int) -> dict | None:
    with SessionLocal() as db:
        order = db.get(Order, order_id)
        if order is None:
            return None
        return {f: getattr(order, f) for f in config.FORECAST_FIELDS}


def _save_result(
    order_id: int, payload: dict, status: str, price: float | None, version: str | None = None
) -> bool:
    """UPDATE the order in place. Skip if it was deleted or its parameters
    changed meanwhile (a newer job, enqueued by PATCH, owns the result)."""
    with SessionLocal() as db:
        order = db.get(Order, order_id, with_for_update=True)
        if order is None:
            return False
        current = {f: getattr(order, f) for f in config.FORECAST_FIELDS}
        if current != payload:
            return False
        order.status = status
        order.predicted_price = price
        order.model_version = version
        db.commit()
        return True


async def price_order(ctx: dict, order_id: int) -> str:
    attempt = ctx["job_try"]
    t0 = time.perf_counter()

    payload = await asyncio.to_thread(_load_payload, order_id)
    if payload is None:
        logger.info("order_id=%s result=skipped reason=deleted attempt=%s", order_id, attempt)
        return "skipped"

    try:
        price, version = await request_prediction(ctx["http"], payload)
    except ForecastUnavailable as exc:
        if attempt < config.PRICING_MAX_TRIES:
            delay = config.PRICING_RETRY_DELAY * attempt
            logger.warning(
                "order_id=%s result=retry attempt=%s/%s in=%.0fs error=%s",
                order_id, attempt, config.PRICING_MAX_TRIES, delay, exc,
            )
            raise Retry(defer=delay) from exc
        await asyncio.to_thread(_save_result, order_id, payload, "failed", None)
        logger.error("order_id=%s result=failed attempts=%s error=%s", order_id, attempt, exc)
        return "failed"
    except ForecastRejected as exc:
        await asyncio.to_thread(_save_result, order_id, payload, "failed", None)
        logger.error("order_id=%s result=failed (rejected) error=%s", order_id, exc)
        return "failed"

    saved = await asyncio.to_thread(_save_result, order_id, payload, "priced", price, version)
    logger.info(
        "order_id=%s result=%s price=%.2f model_version=%s attempt=%s duration_ms=%.1f",
        order_id, "priced" if saved else "stale", price, version, attempt,
        (time.perf_counter() - t0) * 1000,
    )
    return "priced" if saved else "stale"


async def drift_check(ctx: dict) -> dict:
    """Bonus R4: periodic Evidently data drift report (ARQ cron job)."""
    from .drift import run_drift_check   # heavy imports only when needed

    try:
        return await asyncio.to_thread(run_drift_check)
    except Exception:
        logger.exception("drift check failed")
        raise


def _drift_minutes() -> set[int]:
    every = max(1, min(config.DRIFT_EVERY_MINUTES, 60))
    return {0} if every == 60 else set(range(0, 60, every))


async def startup(ctx: dict) -> None:
    await asyncio.to_thread(run_migrations)
    ctx["http"] = new_client()
    logger.info("worker started, forecast=%s", config.FORECAST_URL)


async def shutdown(ctx: dict) -> None:
    await ctx["http"].aclose()


class WorkerSettings:
    functions = [price_order, drift_check]   # drift_check can also be enqueued manually
    # Frequency is configurable: DRIFT_EVERY_MINUTES (60 -> once per hour).
    cron_jobs = [cron(drift_check, minute=_drift_minutes(), run_at_startup=False, timeout=300)]
    on_startup = startup
    on_shutdown = shutdown
    redis_settings = RedisSettings(host=config.REDIS_HOST, port=config.REDIS_PORT)
    max_tries = config.PRICING_MAX_TRIES
    job_timeout = config.PRICING_JOB_TIMEOUT
    max_jobs = 20
    keep_result = 3600
