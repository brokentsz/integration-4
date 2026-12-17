"""Async client for the Forecast API (shared by the batch endpoint and the worker)."""

import httpx

from .config import FORECAST_TIMEOUT, FORECAST_URL


class ForecastUnavailable(Exception):
    """Transient failure: connection error, timeout or 5xx. Worth retrying."""


class ForecastRejected(Exception):
    """Permanent failure: the Forecast API rejected the payload (4xx)."""


def new_client() -> httpx.AsyncClient:
    """One client per process, created at startup (connection pooling)."""
    return httpx.AsyncClient(
        base_url=FORECAST_URL,
        timeout=httpx.Timeout(FORECAST_TIMEOUT),
    )


async def request_prediction(client: httpx.AsyncClient, payload: dict) -> tuple[float, str]:
    """Return (predicted_price, model_version reported by the Forecast API)."""
    try:
        response = await client.post("/predict", json=payload)
    except (httpx.ConnectError, httpx.TimeoutException, httpx.NetworkError) as exc:
        raise ForecastUnavailable(f"{type(exc).__name__}: {exc}") from exc

    if response.status_code >= 500:
        raise ForecastUnavailable(f"HTTP {response.status_code}")
    if response.status_code >= 400:
        raise ForecastRejected(f"HTTP {response.status_code}: {response.text[:200]}")

    body = response.json()
    return float(body["predicted_price"]), str(body["model_version"])
