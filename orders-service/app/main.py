import asyncio
import logging
import time
from contextlib import asynccontextmanager
from typing import Annotated

from arq import create_pool
from arq.connections import RedisSettings
from fastapi import Body, Depends, FastAPI, HTTPException, Request, Response
from fastapi.concurrency import run_in_threadpool
from pydantic import Field
from sqlalchemy.orm import Session

from . import config, crud, models, schemas
from .auth import get_current_user
from .auth import router as auth_router
from .database import SessionLocal, get_db
from .forecast import ForecastRejected, ForecastUnavailable, new_client, request_prediction
from .migrations import run_migrations

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)

logger = logging.getLogger("orders-api")


@asynccontextmanager
async def lifespan(app: FastAPI):
    await run_in_threadpool(run_migrations)
    # One shared AsyncClient for the whole process (connection pool) and one
    # ARQ (Redis) pool for enqueuing deferred pricing jobs.
    app.state.http = new_client()
    app.state.queue = await create_pool(
        RedisSettings(host=config.REDIS_HOST, port=config.REDIS_PORT)
    )
    yield
    await app.state.http.aclose()
    await app.state.queue.aclose()


app = FastAPI(
    title="Orders API",
    version="0.4.0",
    lifespan=lifespan,
)
app.include_router(auth_router)


async def enqueue_pricing(request: Request, order_id: int) -> None:
    job = await request.app.state.queue.enqueue_job("price_order", order_id)
    logger.info("order_id=%s result=enqueued job_id=%s", order_id, job.job_id if job else None)


@app.get("/health")
def health() -> dict[str, str]:
    """Return the health status of the Orders API."""
    return {"status": "ok"}


@app.post(
    "/orders",
    response_model=schemas.OrderRead,
    status_code=202,
)
async def create_order(
    data: schemas.OrderCreate,
    request: Request,
    response: Response,
    db: Session = Depends(get_db),
    current_user: models.User = Depends(get_current_user),
):
    """Persist the order as ``pending`` and defer pricing to the worker.

    Returns 202 Accepted with a ``Location`` header; the client polls
    ``GET /orders/{id}`` until ``status`` becomes ``priced`` or ``failed``.
    """
    order = await run_in_threadpool(crud.create_order, db, data, None)
    await enqueue_pricing(request, order.id)
    response.headers["Location"] = f"/orders/{order.id}"
    return order


@app.post(
    "/orders/batch",
    response_model=schemas.BatchResult,
)
async def create_orders_batch(
    items: Annotated[
        list[schemas.OrderCreate],
        Body(min_length=1, max_length=config.BATCH_MAX_ITEMS),
    ],
    request: Request,
    current_user: models.User = Depends(get_current_user),
):
    """Synchronous batch import: forecasts are requested CONCURRENTLY.

    * all requests to the Forecast API run in parallel (``asyncio.gather``)
      through the shared ``httpx.AsyncClient``, each with its own timeout;
    * a failed forecast never aborts the batch: every valid order is saved,
      with ``status`` ``priced`` or ``failed``;
    * invalid structure / more than BATCH_MAX_ITEMS items -> 422.
    """
    t0 = time.perf_counter()
    http = request.app.state.http

    async def one(item: schemas.OrderCreate) -> tuple[float | None, str | None, str | None]:
        try:
            price, version = await request_prediction(http, item.model_dump(exclude={"client_name"}))
            return price, version, None
        except ForecastUnavailable:
            return None, None, "ForecastUnavailable"
        except ForecastRejected:
            return None, None, "ForecastRejected"

    outcomes = await asyncio.gather(*(one(item) for item in items))

    def persist() -> list[schemas.BatchItemResult]:
        results = []
        with SessionLocal() as db:
            for index, (item, (price, version, error)) in enumerate(zip(items, outcomes)):
                status = "priced" if error is None else "failed"
                order = models.Order(
                    **item.model_dump(), predicted_price=price, model_version=version, status=status
                )
                db.add(order)
                db.flush()
                results.append(
                    schemas.BatchItemResult(
                        index=index,
                        order_id=order.id,
                        status=status,
                        predicted_price=price,
                        model_version=version,
                        error=error,
                    )
                )
            db.commit()
        return results

    results = await run_in_threadpool(persist)
    priced = sum(r.status == "priced" for r in results)
    logger.info(
        "batch total=%s priced=%s failed=%s duration_ms=%.1f",
        len(results), priced, len(results) - priced, (time.perf_counter() - t0) * 1000,
    )
    return schemas.BatchResult(
        total=len(results),
        priced=priced,
        failed=len(results) - priced,
        results=results,
    )


@app.get(
    "/orders",
    response_model=list[schemas.OrderRead],
)
def list_orders(
    limit: int = 20,
    offset: int = 0,
    db: Session = Depends(get_db),
    current_user: models.User = Depends(get_current_user),
):
    """Return a paginated list of orders."""
    if limit < 1 or limit > 100:
        raise HTTPException(
            status_code=400,
            detail="Limit must be between 1 and 100.",
        )

    if offset < 0:
        raise HTTPException(
            status_code=400,
            detail="Offset must be non-negative.",
        )

    return crud.list_orders(
        db,
        limit,
        offset,
    )


@app.get(
    "/orders/{oid}",
    response_model=schemas.OrderRead,
)
def get_order(
    oid: int,
    db: Session = Depends(get_db),
    current_user: models.User = Depends(get_current_user),
):
    """Return a single order by ID."""
    order = crud.get_order(db, oid)

    if order is None:
        raise HTTPException(
            status_code=404,
            detail="Order not found.",
        )

    return order


@app.patch(
    "/orders/{oid}",
    response_model=schemas.OrderRead,
)
async def update_order(
    oid: int,
    data: schemas.OrderUpdate,
    request: Request,
    db: Session = Depends(get_db),
    current_user: models.User = Depends(get_current_user),
):
    """Update an order.

    If a property parameter (model feature) actually changes: the parameters
    are updated, ``status`` becomes ``pending``, ``predicted_price`` is
    cleared and a new deferred pricing job is enqueued. A change of client
    data only does not trigger re-pricing.
    """
    order = await run_in_threadpool(crud.get_order, db, oid)

    if order is None:
        raise HTTPException(
            status_code=404,
            detail="Order not found.",
        )

    changes = data.model_dump(exclude_unset=True)
    features_changed = any(
        field in changes and changes[field] != getattr(order, field)
        for field in config.FORECAST_FIELDS
    )

    if not features_changed:
        return await run_in_threadpool(crud.update_order, db, order, data)

    order = await run_in_threadpool(
        crud.update_order, db, order, data, None, "pending"
    )
    await enqueue_pricing(request, order.id)
    return order


@app.delete(
    "/orders/{oid}",
    status_code=204,
)
def delete_order(
    oid: int,
    db: Session = Depends(get_db),
    current_user: models.User = Depends(get_current_user),
) -> None:
    """Delete an existing order."""
    order = crud.get_order(db, oid)

    if order is None:
        raise HTTPException(
            status_code=404,
            detail="Order not found.",
        )

    crud.delete_order(db, order)
